"""Stage 1: PartField feature field, split into encode() and query().

[PartField] The network construction and the forward pass follow
`partfield/model_trainer_pvcnn_only_demo.py::Model.__init__/predict_step` and
SuperFit's `semantic_loss.py::CustomModel.custom_predict`.
Changes:
  * only the two sub-networks used at inference (pvcnn, triplane_transformer)
    are built, so Lightning and the demo dataloader (boto3, tetgen, vtk, ...)
    are not imported;
  * encoding and querying are separate, so the triplane can be saved and
    queried later at arbitrary points (e.g. inside the shape);
  * the normalisation (center, scale) is returned/stored explicitly.
"""
import numpy as np
import torch

from partfield.config.defaults import _C as _DEFAULT_CFG
from partfield.model.PVCNN.encoder_pc import TriPlanePC2Encoder, sample_triplane_feat
from partfield.model.triplane import TriplaneTransformer

SDF_CHANNELS = 64  # first 64 triplane channels are the SDF branch; the rest are part features


def partfield_normalization(vertices):
    """[PartField] dataloader.py: bbox center and scale 2*0.9/max_extent (shape in ~[-0.9, 0.9])."""
    bbmin, bbmax = vertices.min(0), vertices.max(0)
    center = (bbmin + bbmax) * 0.5
    scale = 2.0 * 0.9 / (bbmax - bbmin).max()
    return center.astype(np.float64), float(scale)


class PartFieldEncoder(torch.nn.Module):
    def __init__(self, ckpt_path, device="cuda"):
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # trusted NVIDIA checkpoint
        # The checkpoint stores its training config (a superset of defaults.py); use it as-is.
        cfg = ckpt.get("hyper_parameters", {}).get("cfg") or _DEFAULT_CFG.clone()
        self.cfg = cfg
        self.pvcnn = TriPlanePC2Encoder(cfg.pvcnn, device=device, shape_min=-1, shape_length=2,
                                        use_2d_feat=False)
        self.triplane_transformer = TriplaneTransformer(
            input_dim=cfg.triplane_channels_low * 2, transformer_dim=1024, transformer_layers=6,
            transformer_heads=8, triplane_low_res=32, triplane_high_res=128,
            triplane_dim=cfg.triplane_channels_high)
        sd = {k: v for k, v in ckpt["state_dict"].items()
              if k.startswith("pvcnn.") or k.startswith("triplane_transformer.")}
        self.load_state_dict(sd, strict=True)
        self.device_ = device
        self.eval().to(device)

    @torch.no_grad()
    def encode(self, surface_points_norm):
        """surface_points_norm: (N,3) numpy/tensor already in PartField's normalised frame.
        Returns part_planes (1, 3, 448, 128, 128) as float16 (as in the fp16-mixed demo)."""
        pc = torch.as_tensor(surface_points_norm, dtype=torch.float32, device=self.device_)[None]
        with torch.autocast("cuda", dtype=torch.float16):
            planes = self.triplane_transformer(self.pvcnn(pc, pc))
        part_planes = planes[:, :, SDF_CHANNELS:]
        return part_planes.to(torch.float16).contiguous()

    @staticmethod
    @torch.no_grad()
    def query(part_planes, xyz_world, center, scale, chunk=200_000):
        """Sample part features at world points. xyz_world: (M,3) in the frame `center/scale` refer to.
        Returns (M, 448) float32 torch tensor on the planes' device."""
        dev = part_planes.device
        c = torch.as_tensor(np.asarray(center), dtype=torch.float32, device=dev)
        out = []
        xyz = torch.as_tensor(np.asarray(xyz_world), dtype=torch.float32)
        for i in range(0, xyz.shape[0], chunk):
            p = ((xyz[i:i + chunk].to(dev) - c) * scale)[None]
            with torch.autocast("cuda", dtype=torch.float16):
                f = sample_triplane_feat(part_planes, p.to(part_planes.dtype))
            out.append(f[0].float())
        return torch.cat(out, 0)

    @staticmethod
    @torch.no_grad()
    def face_features(part_planes, V_norm, F, n_point_per_face, seed=0, chunk_faces=None):
        """[PartField] mean feature over random samples per face (predict_step, CUDA version).
        Changed: chunked over faces instead of over points; fixed RNG seed."""
        dev = part_planes.device
        g = torch.Generator(device=dev).manual_seed(seed)
        Vt = torch.as_tensor(V_norm, dtype=torch.float32, device=dev)
        Ft = torch.as_tensor(F, dtype=torch.long, device=dev)
        if chunk_faces is None:
            chunk_faces = max(1, 500_000 // n_point_per_face)
        feats = []
        for i in range(0, Ft.shape[0], chunk_faces):
            f = Ft[i:i + chunk_faces]
            u = torch.sqrt(torch.rand((f.shape[0], n_point_per_face, 1), device=dev, generator=g))
            v = torch.rand((f.shape[0], n_point_per_face, 1), device=dev, generator=g)
            p = ((1 - u) * Vt[f[:, 0]][:, None] + u * (1 - v) * Vt[f[:, 1]][:, None]
                 + u * v * Vt[f[:, 2]][:, None])
            with torch.autocast("cuda", dtype=torch.float16):
                s = sample_triplane_feat(part_planes, p.reshape(1, -1, 3).to(part_planes.dtype))
            feats.append(s[0].float().reshape(f.shape[0], n_point_per_face, -1).mean(1))
        return torch.cat(feats, 0)
