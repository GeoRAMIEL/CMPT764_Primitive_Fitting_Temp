"""Part-wise ResFit: fit SuperFit's ResFit separately to each part of a cut of PartField's tree,
then evaluate the union of all part assemblies against the whole shape.

Our code (CMPT464 project). Uses SuperFit (MIT, github.com/BardOfCodes/superfit) unmodified
except for the "[partwise-dontcare]" hook (superfit/algos/care_mask.py + marked lines in
optim/fast_opt.py and algos/eval_tools.py), and the part regions from our PartField pipeline
(outputs/partfield_sdf/<shape>/, see PartField/partfield_sdf/README.md).

Modes
  dontcare : a part's target is its part SDF; points inside the rest of the shape (the other
             parts' interiors, which includes the part's cut faces) are excluded from every loss
             and from the reconstruction measure, so primitives may overhang into neighbours.
  plain    : same part targets, no don't-care region (cut faces are treated as real surface).

Frames: everything is fitted in SuperFit's frame of the WHOLE shape (v_sf = s * (v_obj + t),
fitting [-0.9, 0.9]^3), so all parts share one frame and the union needs no transform.
The part target SDF at SuperFit's 256^3 grid is max(T, R): T = SuperFit's own whole-shape target
(the same one the whole-shape baseline fits), R = our region SDF (128^3 grid, npz frame),
trilinearly resampled.

Run from superfit/ (like the baseline):
  python ../tools/partwise_resfit.py --shape dog --K 8 --mode dontcare
"""
import argparse
import json
import os
import sys
import time

import _pickle as cPickle
import numpy as np
import torch as th
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "PartField"))

import cubvh  # noqa: E402
import geolipi.symbolic as gls  # noqa: E402
from geolipi.torch_compute import Sketcher, recursive_evaluate  # noqa: E402

from superfit.utils import config as config_options  # noqa: E402
from superfit.utils.config import AlgorithmConfig as AlgConf, initialize_seeds  # noqa: E402
from superfit.utils.constants import AOT_ARTIFACT_DIR  # noqa: E402
from superfit.utils.stats import Stats  # noqa: E402
from superfit.utils.logger import logger  # noqa: E402
from superfit.utils.io import to_cpu_recursive  # noqa: E402
from superfit.utils.mesh_sdf import sdf_to_mesh, get_target_cubvh, renorm_target_sdf  # noqa: E402
from superfit.utils.mesh_preprocess import (cd_based_process_mesh_to_sdf, extract_mesh,  # noqa: E402
                                            normalize_to_unit_cube_with_transform)
from superfit.algos.resfit import resfit  # noqa: E402
from superfit.algos.eval_tools import MeasurePack, eval_shape, get_recon_measure  # noqa: E402
from superfit.algos.prune import sampling_based_pruning  # noqa: E402
from superfit.algos import care_mask  # noqa: E402
from superfit.symbolic.utils import gather_primitives, fetch_singular_expr_eval  # noqa: E402

from partfield_sdf import volume as vol  # noqa: E402

th.set_float32_matmul_precision("medium")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", required=True)
    p.add_argument("--shapes_root", default=os.path.join(ROOT, "reference_models_processed"))
    p.add_argument("--pf_root", default=os.path.join(ROOT, "outputs", "partfield_sdf"))
    p.add_argument("--K", type=int, default=8, help="cut of the PartField tree with K parts")
    p.add_argument("--nodes", type=int, nargs="*", default=None, help="explicit node ids (overrides --K)")
    p.add_argument("--mode", choices=["dontcare", "plain"], default="dontcare")
    p.add_argument("--tau_vox", type=float, default=1.0,
                   help="don't-care margin, in voxels of the PartField 128^3 grid")
    p.add_argument("--min_part_frac", type=float, default=0.0,
                   help="skip parts below this fraction of the shape's volume (0 = fit all)")
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ablation", type=int, default=0)
    p.add_argument("--no_fastmode", action="store_true")
    p.add_argument("--no_prim_meshes", action="store_true")
    return p.parse_args()


class PartRegions:
    """Region SDFs of PartField tree nodes, evaluated at points in SuperFit's frame."""

    def __init__(self, pf_dir, t_sf, s_sf, device="cuda"):
        frame = json.load(open(f"{pf_dir}/frame.json"))
        self.tree = json.load(open(f"{pf_dir}/tree.json"))
        self.c = th.tensor(frame["world_from_obj"]["centroid"], device=device, dtype=th.float32)
        self.sc = float(frame["world_from_obj"]["scale"])
        g = frame["grid"]
        assert g["lo"] == -1.0 and g["hi"] == 1.0 and g["indexing"] == "ij"
        self.h = float(g["voxel_size"])
        self.t = th.tensor(t_sf, device=device, dtype=th.float32)
        self.s = float(s_sf)
        lab = np.load(f"{pf_dir}/leaf_voxel_labels.npz")["final"]
        self.full_lab = vol.extend_labels(lab)  # same labels the part SDFs were built from
        self.device = device

    @property
    def voxel_sf(self):
        """One PartField grid voxel, in SuperFit units."""
        return self.h / self.sc * self.s

    def region_fn(self, leaf_ids, blur=1.0):
        s_reg = vol.region_sdf(np.isin(self.full_lab, leaf_ids), self.h, blur)  # npz-frame units
        s_reg = np.where(np.isfinite(s_reg), s_reg, -1e3).astype(np.float32)
        volume = th.from_numpy(s_reg).to(self.device)[None, None]  # (1,1,D=i/x,H=j/y,W=k/z)
        to_sf = self.s / self.sc

        def R(p, chunk=4_000_000):
            out = []
            for a in range(0, p.shape[0], chunk):
                q = ((p[a:a + chunk].float() / self.s - self.t) - self.c) * self.sc  # npz frame
                grid = q[:, [2, 1, 0]].reshape(1, 1, 1, -1, 3)  # grid_sample wants (W, H, D) order
                v = F.grid_sample(volume, grid, mode="bilinear", padding_mode="border", align_corners=True)
                out.append(v.reshape(-1))
            return th.cat(out) * to_sf

        return R


def union_program(programs):
    """Hard union (smooth-union with k=0) of the parts' singular programs."""
    expr = programs[0].sympy()
    for p in programs[1:]:
        expr = gls.SmoothUnion(expr, p.sympy(), (0.0,))
    return expr


def export_program_mesh(program, sketcher, path):
    sdf = recursive_evaluate(program.tensor(dtype=sketcher.dtype), sketcher)
    mesh = sdf_to_mesh(sdf, sketcher)
    mesh.export(path)
    return mesh


def main():
    a = parse_args()
    shape = a.shape
    obj = os.path.join(a.shapes_root, shape, f"{shape}.obj")
    pf_dir = os.path.join(a.pf_root, shape)
    out = a.out or os.path.join(ROOT, "outputs", "partwise_resfit",
                                f"{shape}_K{a.K if a.nodes is None else 'custom'}_{a.mode}")
    os.makedirs(f"{out}/parts", exist_ok=True)

    config_options.main_setting()
    config_options.set_config_ablation(a.ablation, fastmode=not a.no_fastmode)
    AlgConf.AOT_ARTIFACT_FILE = os.path.join(AOT_ARTIFACT_DIR, f"aot_artifact_aott_{a.ablation}.pt")
    AlgConf.save_to_file(f"{out}/config.json")
    assert AlgConf.PRUNE_METRIC == "surface_iou_wt_curvature", "don't-care hook covers this metric only"
    initialize_seeds(seed=a.seed)
    th.backends.cudnn.benchmark = True
    t_start = time.time()

    # --- whole-shape target, exactly as scripts/mesh_to_assembly.py builds it
    sk = Sketcher(resolution=AlgConf.DATA_RESOLUTION, n_dims=3)
    mesh_sf, T_grid, _ = cd_based_process_mesh_to_sdf(obj, sk)
    _, t_sf, s_sf = normalize_to_unit_cube_with_transform(extract_mesh(obj))
    bvh_src = cubvh.cuBVH(mesh_sf.vertices, mesh_sf.faces)

    def T_at(p):
        d, _, _ = bvh_src.signed_distance(p.float(), return_uvw=False, mode="watertight")
        return d

    regions = PartRegions(pf_dir, t_sf, s_sf)
    tau = a.tau_vox * regions.voxel_sf
    tree = regions.tree
    node_ids = a.nodes if a.nodes is not None else tree["cuts"][str(a.K)]
    nodes = {n["id"]: n for n in tree["nodes"]}
    whole_vol = float((T_grid <= 0).sum())
    base = sk.get_base_coords()
    logger.info(f"[partwise] {shape}: nodes {node_ids}, mode {a.mode}, tau {tau:.4f} (SF units)")

    summary = dict(shape=shape, mode=a.mode, K=len(node_ids), nodes=node_ids, tau_sf=tau,
                   frame=dict(t=t_sf.tolist(), s=s_sf, formula="v_sf = s * (v_obj + t)"), parts=[])
    part_programs, part_of_program = [], []
    for nid in node_ids:
        node = nodes[nid]
        t0 = time.time()
        R = regions.region_fn(node["leaf_ids"])
        P = th.maximum(T_grid, R(base))
        P = renorm_target_sdf(P, sk)
        frac = float((P <= 0).sum()) / whole_vol
        rec = dict(node=nid, leaf_ids=node["leaf_ids"], volume_frac=frac)
        if frac < max(a.min_part_frac, 1e-6):
            rec["skipped"] = "too small"
            summary["parts"].append(rec)
            logger.info(f"[partwise] node {nid}: skipped (volume fraction {frac:.2e})")
            continue
        part_mesh = sdf_to_mesh(P, sk)
        part_mesh.export(f"{out}/parts/target_node_{nid:02d}.obj")
        rec["target_watertight"] = bool(part_mesh.is_watertight)

        if a.mode == "dontcare":
            def care(p, kind="occ", R=R):
                # occupancy: free only beyond the cut (outside the part's region), so the part's
                # own volume is filled right up to the cut and neighbours leave no gap;
                # surface samples: those on cut faces (inside the whole shape) are free.
                inside_shape = T_at(p) < -tau
                if kind == "surf":
                    return ~inside_shape
                return ~(inside_shape & (R(p) > 0))
            care_mask.set_care_fn(care)
            rec["dontcare_frac_of_dilated_grid"] = float((~care(base[P <= AlgConf.TARGET_MODE_DILATION])).float().mean())
        else:
            care_mask.set_care_fn(None)

        Stats.reset()
        initialize_seeds(seed=a.seed)
        best_program, _ = resfit(part_mesh, save_file=None, perform_eval=False)
        if best_program is None:
            rec["failed"] = True
            summary["parts"].append(rec)
            logger.info(f"[partwise] node {nid}: ResFit failed")
            continue
        # singular program, chosen with the same (masked) measure
        prune_sk = Sketcher(resolution=AlgConf.PRUNE_RESOLUTION, n_dims=3)
        part_prune = renorm_target_sdf(get_target_cubvh(part_mesh, prune_sk, mode="watertight"), prune_sk)
        mp = MeasurePack(measure=AlgConf.PRUNE_METRIC, target_mesh=part_mesh, original_mesh=part_mesh,
                         target_sdf=part_prune, len_weight=AlgConf.MPS_LEN_WEIGHT)
        singular, recon, n_prim, obj_val = sampling_based_pruning(best_program, prune_sk, mp)
        # sampling can drop a primitive the fit needs (seen once: measure 0.91 -> 0.43), so also try
        # the deterministic program (existence logits thresholded) and keep the better objective
        det = fetch_singular_expr_eval(best_program.tensor(), relaxed_eval=False, remove_marker=False).sympy()
        det_recon = float(get_recon_measure(det, prune_sk, mp))
        det_n = len(gather_primitives(det))
        det_obj = det_recon + AlgConf.MPS_LEN_WEIGHT * det_n
        rec["singular_choice"] = "sampled"
        if det_obj > float(obj_val):
            singular, recon, n_prim, obj_val = det, det_recon, det_n, det_obj
            rec["singular_choice"] = "deterministic"
        care_mask.set_care_fn(None)
        rec.update(n_prims=int(n_prim), recon_measure=float(recon), obj=float(obj_val),
                   resfit_rounds=int(Stats.get("n_iters") or 0) + 1, time_s=time.time() - t0)
        cPickle.dump(to_cpu_recursive(singular.sympy().state()), open(f"{out}/parts/program_node_{nid:02d}.pkl", "wb"))
        export_program_mesh(singular, sk, f"{out}/parts/fit_node_{nid:02d}.obj")
        part_programs.append(singular)
        part_of_program.append(nid)
        summary["parts"].append(rec)
        logger.info(f"[partwise] node {nid}: {n_prim} prims, measure {recon:.4f}, {rec['time_s']:.0f}s")
        json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)

    # --- evaluate the union on the whole shape (no don't-care), with SuperFit's own eval
    care_mask.set_care_fn(None)
    union = union_program(part_programs).tensor()
    prune_sk = Sketcher(resolution=AlgConf.PRUNE_RESOLUTION, n_dims=3)
    whole_prune = renorm_target_sdf(get_target_cubvh(mesh_sf, prune_sk, mode="watertight"), prune_sk)
    mp = MeasurePack(measure=AlgConf.PRUNE_METRIC, target_mesh=mesh_sf, original_mesh=mesh_sf,
                     target_sdf=whole_prune, len_weight=AlgConf.MPS_LEN_WEIGHT)
    Stats.reset()
    with Stats.scope("evaluation"):
        eval_shape(union, mp, None)
    ev = {k.split(".")[-1]: v for k, v in Stats.get_dict().items() if k.startswith("evaluation.")}
    summary["evaluation"] = {k: float(v) for k, v in ev.items() if np.ndim(v) == 0}
    summary["total_time_s"] = time.time() - t_start
    cPickle.dump(to_cpu_recursive(union.sympy().state()), open(f"{out}/union_program.pkl", "wb"))
    export_program_mesh(union, sk, f"{out}/full_mesh.obj")
    if not a.no_prim_meshes:
        prim_part = []
        for prog, nid in zip(part_programs, part_of_program):
            for prim in gather_primitives(prog):
                i = len(prim_part)
                export_program_mesh(prim, sk, f"{out}/primitive_{i}.obj")
                prim_part.append(nid)
        summary["primitive_part"] = prim_part
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    e = summary["evaluation"]
    logger.info(f"[partwise] {shape} {a.mode}: IoU@128 {e['iou@128']:.4f}, BiSurfIoU "
                f"{e['bi_directional_surface_iou']:.4f}, CD {e['CD_AVG@2048']:.4f}, prims {e['n_prims']:.0f}, "
                f"time {summary['total_time_s']:.0f}s")


if __name__ == "__main__":
    main()
