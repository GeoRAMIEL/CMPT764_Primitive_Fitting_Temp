"""SHPrimitives invariants (run: python tests/test_primitive.py)."""
import os
import sys

import torch as th

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sh_prim.sh_primitive import SHPrimitives, rot6d_to_matrix, EXPORT_SPHERE_VERTICES  # noqa: E402

dev = "cuda" if th.cuda.is_available() else "cpu"


def random_prims(K=4, L=4, coeff_scale=0.3, seed=0):
    g = th.Generator().manual_seed(seed)
    t = th.randn(K, 3, generator=g) * 0.3
    R = rot6d_to_matrix(th.randn(K, 6, generator=g))
    s = 0.1 + th.rand(K, 3, generator=g) * 0.4
    c = th.randn(K, (L + 1) ** 2 - 4, generator=g) * coeff_scale
    return SHPrimitives(t.to(dev), R.to(dev), s.to(dev), max_degree=L, sh_coeffs=c.to(dev))


def test_ellipsoid_when_c_zero():
    p = random_prims(coeff_scale=0.0)
    x = th.rand(100_000, 3, device=dev) * 2 - 1
    f = p.ray_sdf(x)
    xl = p.to_local(x)
    inside_ell = (xl ** 2).sum(-1) <= 1
    assert ((f <= 0) == inside_ell).float().mean() > 0.9999


def test_explicit_mesh_on_zero_set():
    p = random_prims()
    v, faces = p.explicit_vertices(EXPORT_SPHERE_VERTICES)
    for k in range(p.n_prims):
        f = p.ray_sdf(v[k])[k]
        assert f.abs().max() < 1e-4, f.abs().max()
    for m in p.explicit_meshes():
        assert m.is_watertight and m.is_winding_consistent and m.volume > 0


def test_gradients_finite_at_center():
    p = random_prims()
    x = th.cat([p.center.detach(), p.center.detach() + 1e-7, p.center.detach() + 1e-3]).requires_grad_(True)
    f = p.ray_sdf(x)
    occ = SHPrimitives.occupancy_from_sdf(f, 15.0)
    (f.sum() + occ.sum()).backward()
    for n, q in p.named_parameters():
        assert th.isfinite(q.grad).all(), n
    assert th.isfinite(x.grad).all()
    K = p.n_prims
    assert (f[:, :K].diagonal() <= 0).all()       # exactly at the center d = 0, so f = 0 (boundary)
    assert (f[:, 2 * K:].diagonal() < 0).all()    # just off the center: inside


def test_sign_matches_radius():
    """f < 0 exactly when rho < r(d), on random points."""
    p = random_prims()
    x = th.rand(50_000, 3, device=dev) * 2 - 1
    xl = p.to_local(x)
    rho = xl.norm(dim=-1)
    r = p.radius(xl / rho[..., None])
    assert ((p.ray_sdf(x) < 0) == (rho < r)).float().mean() > 0.9999


def test_degree_mask():
    p = random_prims(L=4)
    p.active_degree = 2
    c = p.active_sh_coeffs()
    assert (c[:, 5:] == 0).all() and (c[:, :5] != 0).any()
    assert p.n_params_per_prim(3) == 21 and p.n_params_per_prim(4) == 30


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("OK")
