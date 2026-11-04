"""Two-state quantities: contrast, CQF, switching ratio, mismatch (Paper Prop. 1, SI Note S3)."""

from __future__ import annotations

import numpy as np

from .geometry import NEPER_TO_DB, pseudo_distance


def contrast_z(z1, z2):
    """Kawakami's invariant r_c = |(Z1 − Z2)/(Z1 + Z2*)|.  Paper Prop. 1.3, SI eq. (S3.6)."""
    z1 = np.asarray(z1, dtype=complex)
    z2 = np.asarray(z2, dtype=complex)
    return np.abs((z1 - z2) / (z1 + np.conj(z2)))


def contrast_gamma(g1, g2):
    """r_c = |(γ2 − γ1)/(1 − γ1*γ2)|.  Paper eq. (3)."""
    return pseudo_distance(g1, g2)


def kappa_z(z1, z2):
    """Switching ratio κ = |Z1 − Z2|/√(R1R2).  Paper eq. (12), SI eq. (S3.5).  Requires R1, R2 > 0."""
    z1 = np.asarray(z1, dtype=complex)
    z2 = np.asarray(z2, dtype=complex)
    if np.any(z1.real <= 0) or np.any(z2.real <= 0):
        raise ValueError("both states need positive resistance (a lossless state has infinite budget)")
    return np.abs(z1 - z2) / np.sqrt(z1.real * z2.real)


def d_from_kappa(kappa):
    """d = 2 asinh(κ/2).  Paper §VI, SI S17.2."""
    return 2.0 * np.arcsinh(np.asarray(kappa, dtype=float) / 2.0)


def kappa_from_d(d):
    """κ = 2 sinh(d/2).  Paper eq. (12), Table S1."""
    return 2.0 * np.sinh(np.asarray(d, dtype=float) / 2.0)


def K_from_d(d):
    """Vendik CQF K = e^d.  Paper eq. (12), SI eq. (S3.7)."""
    return np.exp(np.asarray(d, dtype=float))


def d_from_K(K):
    """d = ln K.  SI S3.4."""
    return np.log(np.asarray(K, dtype=float))


def K_from_rc(rc):
    """K = (1 + r_c)/(1 − r_c).  Paper eq. (12), Table S1."""
    rc = np.asarray(rc, dtype=float)
    return (1 + rc) / (1 - rc)


def rc_from_d(d):
    """r_c = tanh(d/2).  Paper §II-C."""
    return np.tanh(np.asarray(d, dtype=float) / 2.0)


def d_from_rc(rc):
    """d = 2 atanh r_c.  Table S1."""
    return 2.0 * np.arctanh(np.asarray(rc, dtype=float))


def kappa2_from_K(K):
    """κ² = K + 1/K − 2 (NOT the CQF).  Paper eq. (12)."""
    K = np.asarray(K, dtype=float)
    return K + 1.0 / K - 2.0


def kappa_from_K(K):
    """κ = √K − 1/√K.  Paper eq. (12), SI eq. (S3.7)."""
    K = np.asarray(K, dtype=float)
    return np.sqrt(K) - 1.0 / np.sqrt(K)


def K_from_kappa(kappa):
    """K = e^{2 asinh(κ/2)} (inverse of κ = √K − 1/√K, K ≥ 1).  Paper eq. (12)."""
    return K_from_d(d_from_kappa(kappa))


def cosh_half_d_from_K(K):
    """cosh(d/2) = √(1 + κ²/4) = (K + 1)/(2√K).  SI S3.4."""
    K = np.asarray(K, dtype=float)
    return (K + 1.0) / (2.0 * np.sqrt(K))


def mismatch_efficiency(gs, gl):
    """η_m = (1−|Γs|²)(1−|ΓL|²)/|1 − ΓsΓL|².  Paper eq. (11), SI eq. (S3.3)."""
    gs = np.asarray(gs, dtype=complex)
    gl = np.asarray(gl, dtype=complex)
    return (1 - np.abs(gs) ** 2) * (1 - np.abs(gl) ** 2) / np.abs(1 - gs * gl) ** 2


def mismatch_efficiency_from_d(d):
    """η_m = sech²(d/2) with d = d(Γs*, ΓL).  Paper eq. (11)."""
    return 1.0 / np.cosh(np.asarray(d, dtype=float) / 2.0) ** 2


def mutual_mismatch_loss_db(d):
    """Mismatch loss 20 log10 cosh(d/2) dB.  Paper §III, Table S1."""
    return 20.0 * np.log10(np.cosh(np.asarray(d, dtype=float) / 2.0))


def d_from_mismatch_loss_db(ml_db):
    """Inverse: d = 2 arcosh 10^{ML/20}.  SI S17.4 D(2)."""
    return 2.0 * np.arccosh(10.0 ** (np.asarray(ml_db, dtype=float) / 20.0))


def two_output_distance(t1, t2):
    """d(t1, t2) from sinh²(d/2) = |t1−t2|²/[(1−|t1|²)(1−|t2|²)].  Paper eq. (13), SI eq. (S3.2)."""
    t1 = np.asarray(t1, dtype=complex)
    t2 = np.asarray(t2, dtype=complex)
    s2 = np.abs(t1 - t2) ** 2 / ((1 - np.abs(t1) ** 2) * (1 - np.abs(t2) ** 2))
    return 2.0 * np.arcsinh(np.sqrt(s2))


# ---------------------------------------------------------------- radius readings (Table S1)
def vswr_from_r(r):
    """VSWR = (1 + r)/(1 − r).  Table S1."""
    r = np.asarray(r, dtype=float)
    return (1 + r) / (1 - r)


def r_from_vswr(s):
    """r = (S − 1)/(S + 1).  Table S1, SI S17.4 D(1)."""
    s = np.asarray(s, dtype=float)
    return (s - 1) / (s + 1)


def db_from_r(r):
    """Return loss or insertion loss −20 log10 r.  Table S1."""
    return -20.0 * np.log10(np.asarray(r, dtype=float))


def r_from_db(db):
    """r = 10^{−dB/20}.  Table S1."""
    return 10.0 ** (-np.asarray(db, dtype=float) / 20.0)


def neper_from_db(db):
    """ℓ = IL/8.686.  Paper §V."""
    return np.asarray(db, dtype=float) / NEPER_TO_DB


def db_from_neper(ell):
    """IL = 8.686 ℓ.  Paper §V."""
    return np.asarray(ell, dtype=float) * NEPER_TO_DB


def lambda360(rho):
    """Full-turn price Λ360 = 4πρ/(1 − ρ²) = 2π/sinh(−ln ρ).  Paper §VI, SI S7.2."""
    rho = np.asarray(rho, dtype=float)
    return 4 * np.pi * rho / (1 - rho ** 2)


def rho_from_lambda360(L360):
    """Inverse of Λ360(ρ): positive root of Λ360ρ² + 4πρ − Λ360 = 0 (equivalently ρ = e^{−asinh(2π/Λ360)}).  SI S7.2."""
    L360 = np.asarray(L360, dtype=float)
    return np.exp(-np.arcsinh(2 * np.pi / L360))
