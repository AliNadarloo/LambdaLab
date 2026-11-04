"""Matrix-ball geometry for multiport tuners (Paper eqs. (2), (5)–(10); SI Notes S4, S5, S15)."""

from __future__ import annotations

import numpy as np


def _herm_sqrt(h, inverse=False):
    """Hermitian PSD square root (or inverse root) via eigendecomposition [numerics]."""
    h = 0.5 * (h + h.conj().T)
    w, v = np.linalg.eigh(h)
    if inverse:
        if np.any(w <= 0):
            raise ValueError("matrix is not strictly passive (defect not invertible)")
        w = 1.0 / np.sqrt(w)
    else:
        w = np.sqrt(np.clip(w, 0, None))
    return (v * w) @ v.conj().T


def as_matrix(x):
    x = np.asarray(x, dtype=complex)
    return x.reshape(1, 1) if x.ndim == 0 else x


def spectral_norm(x):
    """‖X‖₂ = largest singular value.  Paper (5)."""
    return float(np.linalg.norm(as_matrix(x), 2))


def is_passive(s, tol=1e-9):
    """Passive ⇔ ‖S‖₂ ≤ 1.  SI S1."""
    return spectral_norm(s) <= 1 + tol


def defect(x):
    """D_X = (I − X†X)^{1/2}.  SI eq. (S1.3)."""
    x = as_matrix(x)
    return _herm_sqrt(np.eye(x.shape[1]) - x.conj().T @ x)


def defect_adj(x):
    """D_{X†} = (I − XX†)^{1/2}.  SI eq. (S1.3)."""
    x = as_matrix(x)
    return _herm_sqrt(np.eye(x.shape[0]) - x @ x.conj().T)


def normalized_motion(x, dx):
    """𝒱_X = D_{X†}^{-1} dX D_X^{-1}.  Paper Theorem 1."""
    x = as_matrix(x)
    dx = as_matrix(dx)
    li = _herm_sqrt(np.eye(x.shape[0]) - x @ x.conj().T, inverse=True)
    ri = _herm_sqrt(np.eye(x.shape[1]) - x.conj().T @ x, inverse=True)
    return li @ dx @ ri


def matrix_line_element(x, dx):
    """dΛ_X = 2‖D_{X†}^{-1} dX D_X^{-1}‖₂.  Paper eq. (5)."""
    return 2.0 * spectral_norm(normalized_motion(x, dx))


def matrix_line_element_z(z, dz):
    """dΛ = ‖R^{-1/2} dZ R^{-1/2}‖₂, R = ½(Z + Z†) ≻ 0.  Paper eq. (5), SI eq. (S5.3)."""
    z = as_matrix(z)
    r = 0.5 * (z + z.conj().T)
    ri = _herm_sqrt(r, inverse=True)
    return spectral_norm(ri @ as_matrix(dz) @ ri)


def matrix_distance(x, y):
    """d(X, Y) = 2 atanh‖D_{X†}^{-1}(Y − X)(I − X†Y)^{-1} D_X‖₂.  SI eq. (S4.11)."""
    x = as_matrix(x)
    y = as_matrix(y)
    li = _herm_sqrt(np.eye(x.shape[0]) - x @ x.conj().T, inverse=True)
    dxr = defect(x)
    m = li @ (y - x) @ np.linalg.inv(np.eye(x.shape[1]) - x.conj().T @ y) @ dxr
    n = spectral_norm(m)
    if n >= 1:
        raise ValueError("a state lies on or outside the matrix ball (not strictly passive)")
    return 2.0 * np.arctanh(n)


def is_strict(x, tol=1e-9):
    """Strictly passive: ‖X‖₂ < 1 (defects invertible).  SI S1."""
    return spectral_norm(x) < 1 - tol


def matrix_distance_limit(x, y, ks=range(3, 8), rtol=1e-6):
    """Distance for states with a lossless direction (non-strict), by the limit of SI S20.

    SI S20 ('Boundary responses'): scale by s < 1, apply the theorem, let s → 1; a finite
    limit is valid, a divergent one gives no constraint.  Scaling by s is a passive
    (attenuating) embedding, so d(sX, sY) increases toward d(X, Y) as s ↑ 1 (Theorem 1).
    Returns (d, converged).  For strict states this equals :func:`matrix_distance`.
    """
    x = as_matrix(x)
    y = as_matrix(y)
    if is_strict(x) and is_strict(y):
        return matrix_distance(x, y), True
    vals = []
    for k in ks:
        s = 1 - 10.0 ** (-k)
        try:
            vals.append(matrix_distance(s * x, s * y))
        except (ValueError, np.linalg.LinAlgError):
            break
    if len(vals) < 4:
        return float("inf"), False
    # d(s) approaches its limit linearly in (1 − s) [numerics]: Richardson with step ratio 10.
    # Steps k > 7 are avoided because rounding (≈1e-16/(1−s)) then dominates.
    rich = [b + (b - a) / 9.0 for a, b in zip(vals[:-1], vals[1:])]
    conv = abs(rich[-1] - rich[-2]) <= rtol * max(1.0, abs(rich[-1]))
    return (rich[-1] if conv else float("inf")), conv


def vector_distance(x, y):
    """sech²(d/2) = (1 − ‖x‖²)(1 − ‖y‖²)/|1 − ⟨x, y⟩|².  SI eq. (S4.13)."""
    x = np.asarray(x, dtype=complex).ravel()
    y = np.asarray(y, dtype=complex).ravel()
    s2 = (1 - np.vdot(x, x).real) * (1 - np.vdot(y, y).real) / abs(1 - np.vdot(x, y)) ** 2
    return 2.0 * np.arccosh(1.0 / np.sqrt(s2))


def matrix_path_length(xs):
    """Length of a densely sampled matrix trajectory by eq. (5), midpoint rule [numerics]."""
    xs = [as_matrix(x) for x in xs]
    tot = 0.0
    for a, b in zip(xs[:-1], xs[1:]):
        tot += matrix_line_element(0.5 * (a + b), b - a)
    return tot


def matrix_path_length_z(zs):
    """Length of a densely sampled impedance-matrix trajectory, ‖R^{-1/2}dZR^{-1/2}‖₂ [numerics]."""
    zs = [as_matrix(z) for z in zs]
    return sum(matrix_line_element_z(0.5 * (a + b), b - a) for a, b in zip(zs[:-1], zs[1:]))


def geodesic_polygon_length_matrix(xs):
    """Σ d(X_i, X_{i+1}) — LOWER estimate of a sampled matrix path length.  SI S6.7 item 2."""
    xs = [as_matrix(x) for x in xs]
    return sum(matrix_distance(a, b) for a, b in zip(xs[:-1], xs[1:]))


# ---------------------------------------------------------------- terminated network
def split_blocks(s, ext, tun):
    s = as_matrix(s)
    ext = list(ext)
    tun = list(tun)
    return (s[np.ix_(ext, ext)], s[np.ix_(ext, tun)], s[np.ix_(tun, ext)], s[np.ix_(tun, tun)])


def terminated_response(s, gamma, ext, tun):
    """F(Γ) = S_ee + S_et Γ (I − S_tt Γ)^{-1} S_te.  Paper eq. (2), SI S4.1.

    ``ext``: indices of external (kept) ports; ``tun``: indices of tuner (terminated) ports;
    ``gamma``: tuner reflection matrix (len(tun) × len(tun)) or scalar for one port.
    """
    see, set_, ste, stt = split_blocks(s, ext, tun)
    g = as_matrix(gamma)
    if g.shape == (1, 1) and len(tun) > 1:
        g = g[0, 0] * np.eye(len(tun))
    return see + set_ @ g @ np.linalg.solve(np.eye(len(tun)) - stt @ g, ste)


def factorization(s, gamma, dgamma, ext, tun):
    """Access/return factors of Theorem 1: 𝒱_F = P_Γ 𝒱_Γ Q_Γ.  Paper eq. (6), SI eqs. (S4.8)–(S4.9).

    Returns dict with Q, P, V_gamma, V_F and their norms.  S passive, Γ and F strict.
    """
    see, set_, ste, stt = split_blocks(s, ext, tun)
    g = as_matrix(gamma)
    dg = as_matrix(dgamma)
    nt = len(tun)
    rg = np.linalg.inv(np.eye(nt) - stt @ g)
    lg = np.linalg.inv(np.eye(nt) - g @ stt)
    f = see + set_ @ g @ rg @ ste
    df = set_ @ lg @ dg @ rg @ ste                                  # SI eq. (S4.3)
    q = defect(g) @ rg @ ste @ _herm_sqrt(np.eye(f.shape[1]) - f.conj().T @ f, inverse=True)
    p = _herm_sqrt(np.eye(f.shape[0]) - f @ f.conj().T, inverse=True) @ set_ @ lg @ defect_adj(g)
    vg = normalized_motion(g, dg)
    vf = normalized_motion(f, df)
    return {"Q": q, "P": p, "V_gamma": vg, "V_F": vf, "F": f, "dF": df,
            "normQ": spectral_norm(q), "normP": spectral_norm(p)}


# ---------------------------------------------------------------- uniformly attenuated blocks
def uniform_attenuated_line_element(ell, dell, u, du):
    """dΛ_S = √(dℓ² + ‖U†dU‖₂²)/sinh ℓ for S = e^{−ℓ}U.  SI eq. (S15.1)."""
    w = as_matrix(u).conj().T @ as_matrix(du)
    return np.sqrt(dell ** 2 + spectral_norm(w) ** 2) / np.sinh(ell)


def principal_eigenphase_max(u0, u1):
    """Θ = max_i |Arg λ_i(U0†U1)| ∈ [0, π].  Paper Rule 9a, SI S15.2."""
    lam = np.linalg.eigvals(as_matrix(u0).conj().T @ as_matrix(u1))
    return float(np.max(np.abs(np.angle(lam))))


def endpoint_distance_unitary(u0, u1, ell):
    """d(e^{−ℓ}U0, e^{−ℓ}U1) = 2 asinh[sin(Θ/2)/sinh ℓ].  Paper Rule 9a, SI S15.2."""
    th = principal_eigenphase_max(u0, u1)
    return 2.0 * np.arcsinh(np.sin(th / 2) / np.sinh(ell))


def numerical_rank(a, rtol=1e-9):
    """Numerical rank (singular values above rtol·σ_max) [numerics] for Paper eq. (9)."""
    sv = np.linalg.svd(as_matrix(a), compute_uv=False)
    if sv.size == 0 or sv[0] == 0:
        return 0
    return int(np.sum(sv > rtol * sv[0]))


def block_diag(*blocks):
    """Independent elements Γ = ⊕_k Γ_k.  Paper §IV, SI S6.5."""
    blocks = [as_matrix(b) for b in blocks]
    n = sum(b.shape[0] for b in blocks)
    mcols = sum(b.shape[1] for b in blocks)
    out = np.zeros((n, mcols), dtype=complex)
    i = j = 0
    for b in blocks:
        out[i:i + b.shape[0], j:j + b.shape[1]] = b
        i += b.shape[0]
        j += b.shape[1]
    return out
