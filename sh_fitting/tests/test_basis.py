"""SH basis tests (run: python tests/test_basis.py, or with pytest if installed)."""
import math
import os
import sys

import torch as th

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sh_prim.sh_basis import sh_basis, sh_basis_table, fibonacci_sphere, n_coeffs  # noqa: E402


def test_orthonormal():
    d = fibonacci_sphere(200_000)
    for L in (3, 4, 6):
        Y = sh_basis(d, L)
        G = Y.T @ Y * (4 * math.pi / d.shape[0])
        err = (G - th.eye(n_coeffs(L), dtype=G.dtype)).abs().max().item()
        assert err < 1e-5, (L, err)
        print(f"  L={L}: max|Gram - I| = {err:.2e}")


def test_matches_table_up_to_sign():
    d = fibonacci_sphere(50_000)
    A, B = sh_basis(d, 3), sh_basis_table(d)
    G = A.T @ B * (4 * math.pi / d.shape[0])
    err = (G.abs() - th.eye(16, dtype=G.dtype)).abs().max().item()
    assert err < 1e-5, err
    print(f"  vs 3DGS table: max||G| - I| = {err:.2e}")


def test_poles_finite():
    d = th.tensor([[0., 0., 1.], [0., 0., -1.], [1., 0., 0.]], dtype=th.float64, requires_grad=True)
    Y = sh_basis(d, 6)
    Y.sum().backward()
    assert th.isfinite(Y).all() and th.isfinite(d.grad).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("OK")
