"""Real spherical harmonics evaluated directly from unit vectors (no theta/phi, no atan2).

Our code. General degree L via the Cartesian form of the associated Legendre recurrence:
    Y_l^0      = K_l^0 Q_l^0(z)
    Y_l^{+m}   = sqrt(2) K_l^m Q_l^m(z) Re((x + i y)^m)
    Y_l^{-m}   = sqrt(2) K_l^m Q_l^m(z) Im((x + i y)^m)
with Q_l^m = P_l^m / sin^m(theta) (a polynomial in z, no Condon-Shortley phase) and
K_l^m = sqrt((2l+1)/(4 pi) * (l-m)!/(l+m)!). Every term is a polynomial in (x, y, z), so the basis
is smooth everywhere on the sphere, poles included.

Ordering: degree-major, m = -l..l inside a degree, so index(l, m) = l*l + l + m. This matches
3D Gaussian Splatting's `eval_sh` table up to the sign of individual functions; `sh_basis_table`
reproduces that table (l <= 3) for cross-checking in the tests.
"""
import math

import numpy as np
import torch as th


def n_coeffs(L):
    return (L + 1) ** 2


def degree_of_index(L):
    """[ (L+1)^2 ] degree l of every basis index."""
    return np.concatenate([np.full(2 * l + 1, l) for l in range(L + 1)])


def sh_basis(d, L):
    """d: [..., 3] unit vectors -> [..., (L+1)^2] orthonormal real SH (integral normalization)."""
    x, y, z = d.unbind(-1)
    # Re/Im of (x + i y)^m, m = 0..L
    A = [th.ones_like(x)]
    B = [th.zeros_like(x)]
    for m in range(1, L + 1):
        A.append(A[-1] * x - B[-1] * y)
        B.append(A[-2] * y + B[-1] * x)
    out = [None] * n_coeffs(L)
    for m in range(L + 1):
        # Q_m^m = (2m-1)!!, then the 3-term recurrence in l
        q_prev2 = None
        q_prev = th.full_like(z, float(np.prod(np.arange(1, 2 * m, 2))) if m > 0 else 1.0)
        for l in range(m, L + 1):
            if l == m:
                q = q_prev
            elif l == m + 1:
                q = (2 * m + 1) * z * q_prev
            else:
                q = ((2 * l - 1) * z * q_prev - (l + m - 1) * q_prev2) / (l - m)
            if l > m:
                q_prev2, q_prev = q_prev, q
            K = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - m) / math.factorial(l + m))
            if m == 0:
                out[l * l + l] = K * q
            else:
                out[l * l + l + m] = math.sqrt(2.0) * K * q * A[m]
                out[l * l + l - m] = math.sqrt(2.0) * K * q * B[m]
    return th.stack(out, -1)


# --- reference table (3DGS utils/sh_utils.py, l <= 3), used only by the tests -------------
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
      -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
      0.3731763325901154, -0.4570457994644658, 1.445305721320277,
      -0.5900435899266435]


def sh_basis_table(d):
    """[N,3] unit vectors -> [N,16], the handoff / 3DGS table."""
    x, y, z = d.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    return th.stack([
        C0 * th.ones_like(x),
        -C1 * y, C1 * z, -C1 * x,
        C2[0] * x * y, C2[1] * y * z, C2[2] * (2 * zz - xx - yy),
        C2[3] * x * z, C2[4] * (xx - yy),
        C3[0] * y * (3 * xx - yy), C3[1] * x * y * z,
        C3[2] * y * (4 * zz - xx - yy), C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
        C3[4] * x * (4 * zz - xx - yy), C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy),
    ], -1)


def fibonacci_sphere(n, device="cpu", dtype=th.float64):
    """n near-uniform unit vectors (golden-angle spiral); equal quadrature weights 4 pi / n."""
    i = th.arange(n, device=device, dtype=dtype) + 0.5
    z = 1.0 - 2.0 * i / n
    r = th.sqrt(th.clamp(1.0 - z * z, min=0.0))
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    return th.stack([r * th.cos(phi), r * th.sin(phi), z], -1)
