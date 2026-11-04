"""Tuning elements and their budgets (Paper §IV, Table I; SI Note S6).

Every budget carries a *kind*:

* ``exact``    closed form or integral of an exact model trajectory;
* ``upper``    rigorous upper bound (may be used to exclude a specification);
* ``lower``    sampled estimate Σ d(γ_i, γ_i+1) — can never exclude (SI S6.7);
* ``estimate`` interpolated trajectory — neither bound (SI S18 E3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.integrate import quad

from . import geometry as geo
from . import metrics as m
from . import matrix as mx

EXACT, UPPER, LOWER, ESTIMATE = "exact", "upper", "lower", "estimate"
CAN_EXCLUDE = {EXACT, UPPER}


@dataclass
class Budget:
    value: float
    kind: str = EXACT
    source: str = ""
    note: str = ""

    @property
    def can_exclude(self) -> bool:
        """Only exact or upper-bound budgets can exclude a design.  Paper §IV, SI S6.7."""
        return self.kind in CAN_EXCLUDE


@dataclass
class TwoStateSummary:
    """Distance between two states and its readings (Paper eq. (12), Table S1)."""

    kappa2: float
    source: str = "Paper eq. (12)"

    @property
    def kappa(self):
        return float(np.sqrt(self.kappa2))

    @property
    def d(self):
        return float(m.d_from_kappa(self.kappa))

    @property
    def K(self):
        return float(m.K_from_d(self.d))

    @property
    def rc(self):
        return float(m.rc_from_d(self.d))

    @property
    def mismatch_loss_db(self):
        return float(m.mutual_mismatch_loss_db(self.d))


def omega(f):
    return 2 * np.pi * np.asarray(f, dtype=float)


def _check_n(cmin, cmax):
    if not (cmin > 0 and cmax > 0):
        raise ValueError("capacitances must be positive")
    if cmax <= cmin:
        raise ValueError("n = C_max/C_min must be > 1 (C_max must exceed C_min)")


# ---------------------------------------------------------------- varactor (constant R_s)
@dataclass
class Varactor:
    """Constant-R_s capacitor Z = R_s − j/(ωC).  Paper Table I, SI S6.1."""

    rs: float
    cmin: float
    cmax: float
    f: float
    rp: float = 0.0  # fixed series loss absorbed into the tuner (SI S6.4)

    def __post_init__(self):
        _check_n(self.cmin, self.cmax)
        if self.rs <= 0:
            raise ValueError("R_s must be > 0 (a lossless varactor has infinite budget)")
        if self.f <= 0:
            raise ValueError("frequency must be > 0")

    @property
    def n(self):
        return self.cmax / self.cmin

    @property
    def r_total(self):
        return self.rs + self.rp

    def qmax(self, f=None):
        """Q_max = 1/(ωR_sC_min).  Paper Table I."""
        f = self.f if f is None else f
        return 1.0 / (omega(f) * self.r_total * self.cmin)

    @property
    def fcv(self):
        """f_cv = 1/(2πR_sC_min).  Paper eq. (17)."""
        return 1.0 / (2 * np.pi * self.r_total * self.cmin)

    def budget(self, f=None) -> Budget:
        """Λ = Q_max(1 − 1/n) = Q_max − Q_min (with R_p absorbed: ×R_s/(R_s+R_p)).  SI (S6.1), S6.4."""
        f = self.f if f is None else f
        lam = self.qmax(f) * (1 - 1 / self.n)
        src = "Table I, SI eq. (S6.1)" + (", SI S6.4 (R_p absorbed)" if self.rp else "")
        return Budget(float(lam), EXACT, src)

    def budget_vs_f(self, f):
        """Λ_var = (1 − 1/n) f_cv/f.  SI S6.8."""
        return (1 - 1 / self.n) * self.fcv / np.asarray(f, dtype=float)

    def two_state(self, f=None) -> TwoStateSummary:
        """End states: κ = ΔX/R_s = Λ.  Table I, SI S6.1."""
        lam = self.budget(f).value
        return TwoStateSummary(lam ** 2, "Table I (κ² = Λ²), SI S6.1")

    def z(self, c, f=None):
        f = self.f if f is None else f
        return self.r_total - 1j / (omega(f) * np.asarray(c, dtype=float))

    def sweep_c(self, npts=2001):
        """Capacitances from the sweep start C_min to C_max (geometric spacing) [numerics]."""
        return np.geomspace(self.cmin, self.cmax, npts)

    def tick_capacitances(self, dlam, f=None):
        """Tick every ΔΛ from C_min: Δx = R_sΔΛ/Z0 ⇒ ΔX = R_sΔΛ.  SI S17.2 item 5.

        Returns capacitances at cumulative Λ = 0, ΔΛ, 2ΔΛ, … ≤ Λ.
        """
        f = self.f if f is None else f
        w = omega(f)
        x0 = -1 / (w * self.cmin)
        lam = self.budget(f).value
        k = np.arange(0, int(np.floor(lam / dlam + 1e-12)) + 1)
        x = x0 + k * self.r_total * dlam
        return -1 / (w * x), k * dlam


# ---------------------------------------------------------------- constant-Q capacitor / inductor
@dataclass
class ConstantQ:
    """Constant loss tangent 1/Q: Z = 1/[jωC(1 − j tanδ)] (capacitor) or jωL(1 − j/Q); budget depends on Q, n.

    Paper Table I, SI eq. (S6.2).  For an inductor pass ``kind='inductor'`` with values in H.
    """

    q: float
    vmin: float
    vmax: float
    f: float = 1e9
    kind: str = "capacitor"

    def __post_init__(self):
        _check_n(self.vmin, self.vmax)
        if self.q <= 0:
            raise ValueError("Q must be > 0")

    @property
    def n(self):
        return self.vmax / self.vmin

    def budget(self, f=None) -> Budget:
        """Λ = √(1 + Q²) ln n.  SI eq. (S6.2)."""
        return Budget(float(np.sqrt(1 + self.q ** 2) * np.log(self.n)), EXACT, "Table I, SI eq. (S6.2)")

    def two_state(self) -> TwoStateSummary:
        """κ² = (1 + Q²)(n − 1)²/n.  SI eq. (S6.2)."""
        return TwoStateSummary((1 + self.q ** 2) * (self.n - 1) ** 2 / self.n, "Table I, SI eq. (S6.2)")

    def z(self, v, f=None):
        f = self.f if f is None else f
        v = np.asarray(v, dtype=float)
        tand = 1.0 / self.q
        if self.kind == "capacitor":
            return 1.0 / (1j * omega(f) * v * (1 - 1j * tand))
        return 1j * omega(f) * v * (1 - 1j * tand)

    def sweep(self, npts=2001):
        return np.geomspace(self.vmin, self.vmax, npts)

    def tick_values(self, dlam):
        """Tick every ΔΛ: value ratio e^{ΔΛ/√(1+Q²)}.  SI S17.2 item 5."""
        lam = self.budget().value
        k = np.arange(0, int(np.floor(lam / dlam + 1e-12)) + 1)
        return self.vmin * np.exp(k * dlam / np.sqrt(1 + self.q ** 2)), k * dlam


# ---------------------------------------------------------------- bias-dependent loss tangent
def budget_bias_dependent_tand(tand: Callable[[float], float], cmin, cmax, dtand: Optional[Callable] = None) -> Budget:
    """Λ = ∫ (dC/C) √(Q² + (1 + d ln t/d ln C)²), Q = 1/t.  SI eq. (S6.3).

    ``tand(C)`` gives t; its derivative ``dtand`` is taken numerically if not given [numerics].
    """
    _check_n(cmin, cmax)

    def dt(c):
        if dtand is not None:
            return dtand(c)
        h = 1e-6 * c
        return (tand(c + h) - tand(c - h)) / (2 * h)

    def integrand(c):
        t = tand(c)
        dlnt_dlnc = c * dt(c) / t
        return np.sqrt((1 / t) ** 2 + (1 + dlnt_dlnc) ** 2) / c

    val, _ = quad(integrand, cmin, cmax, limit=500, epsabs=0, epsrel=1e-12)
    return Budget(float(val), EXACT, "SI eq. (S6.3)")


@dataclass
class TunableDielectric:
    """Tunable dielectric ε_r,min…ε_r,max with tanδ(ε_r).  Paper eq. (14), SI eq. (S6.5).

    Valid while the material acts through its local capacitance along a fixed field
    direction; a rotating anisotropic medium needs the matrix budget (SI S6.6).
    """

    eps_min: float
    eps_max: float
    tand: object  # float (constant) or callable ε_r → tanδ

    def __post_init__(self):
        _check_n(self.eps_min, self.eps_max)

    @property
    def tau(self):
        """Tunability τ = 1 − ε_r,min/ε_r,max.  Paper eq. (14)."""
        return 1 - self.eps_min / self.eps_max

    def budget(self) -> Budget:
        if callable(self.tand):
            b = budget_bias_dependent_tand(self.tand, self.eps_min, self.eps_max)
            return Budget(b.value, EXACT, "Paper eq. (14), SI eq. (S6.5)")
        q = 1 / float(self.tand)
        return Budget(float(np.sqrt(1 + q * q) * np.log(1 / (1 - self.tau))), EXACT, "Paper eq. (14) (constant tanδ)")

    def material_fom(self):
        """τ/tanδ — small-τ, large-Q approximation of Λ.  Paper eq. (14) (approximation only)."""
        if callable(self.tand):
            raise ValueError("material FoM approximation needs a constant loss tangent")
        return self.tau / float(self.tand)


# ---------------------------------------------------------------- switch
@dataclass
class Switch:
    """Z_on = R_on, Z_off = R_off − j/(ωC_off).  Paper Table I, SI eq. (S6.4)."""

    ron: float
    roff: float
    coff: float
    f: float

    def __post_init__(self):
        if self.ron <= 0 or self.roff <= 0:
            raise ValueError("R_on and R_off must be > 0 (an off state with no resistance needs a measured value, SI S6.3)")
        if self.coff <= 0 or self.f <= 0:
            raise ValueError("C_off and f must be > 0")

    @property
    def fc(self):
        """f_c = 1/(2πC_off√(R_on R_off)).  Table I."""
        return 1 / (2 * np.pi * self.coff * np.sqrt(self.ron * self.roff))

    def kappa2(self, f=None):
        """κ² = (f_c/f)² + (R_off − R_on)²/(R_on R_off).  SI eq. (S6.4)."""
        f = self.f if f is None else np.asarray(f, dtype=float)
        return (self.fc / f) ** 2 + (self.roff - self.ron) ** 2 / (self.ron * self.roff)

    def two_state(self, f=None) -> TwoStateSummary:
        return TwoStateSummary(float(self.kappa2(f)), "Table I, SI eq. (S6.4)")

    def reactive_dominated(self, f=None, factor=10.0):
        """True when 1/(ωC_off) ≫ |R_off − R_on| (κ ≈ f_c/f applies).  SI S6.3."""
        f = self.f if f is None else f
        return 1 / (omega(f) * self.coff) >= factor * abs(self.roff - self.ron)

    def states_z(self, f=None):
        f = self.f if f is None else f
        return complex(self.ron), self.roff - 1j / (omega(f) * self.coff)


@dataclass
class TwoStateElement:
    """General two-state element from two impedances.  Table I: κ² = |Z1 − Z2|²/(R1R2)."""

    z1: complex
    z2: complex

    def two_state(self) -> TwoStateSummary:
        k = float(m.kappa_z(self.z1, self.z2))
        return TwoStateSummary(k * k, "Table I, Paper eq. (12)")


# ---------------------------------------------------------------- custom trajectories
@dataclass
class TableTrajectory:
    """Impedance samples Z(q_i) of a one-port element (datasheet or measurement).  SI S6.7, S18 E3."""

    q: np.ndarray
    z: np.ndarray
    monotone: bool = False   # user asserts R(q) and X(q) monotone between samples (E3)

    def __post_init__(self):
        q = np.asarray(self.q, dtype=float)
        z = np.asarray(self.z, dtype=complex)
        if q.shape != z.shape or q.size < 2:
            raise ValueError("need at least two (q, Z) samples of equal length")
        if q.ndim != 1 or not np.all(np.isfinite(q)) or not np.all(np.isfinite(z)) or len(np.unique(q)) != len(q):
            raise ValueError("control values must be distinct and all trajectory samples must be finite")
        o = np.argsort(q)
        self.q, self.z = q[o], z[o]
        if np.any(self.z.real <= 0):
            raise ValueError("all states need Re Z > 0 (|Γ| < 1); a lossless or active state has no finite budget")

    def lower(self) -> Budget:
        """Σ d between consecutive samples — lower estimate.  SI S6.7 item 2."""
        g = geo.z_to_gamma(self.z, 1.0)
        return Budget(geo.geodesic_polygon_length(g), LOWER, "SI S6.7 (sampled sum)",
                      "lower estimate: cannot exclude a design")

    def interpolated(self) -> Budget:
        """Linear interpolation in the impedance plane — an estimate.  SI S18 E3."""
        return Budget(geo.z_polyline_length(self.z), ESTIMATE, "Paper eq. (4) on linear interpolant (SI S18 E3)",
                      "estimate, not a bound")

    def upper(self) -> Budget:
        """Λ ≤ Σ |ΔX|/min R + |ln(R_a/R_b)| if R, X monotone between samples.  SI S18 E3."""
        if not self.monotone:
            raise ValueError("an upper bound needs the assumption that R(q) and X(q) are monotone between samples")
        return Budget(geo.monotone_upper_bound_z(self.z), UPPER, "SI S18 E3 (monotone between samples)")

    def best_for_exclusion(self) -> Budget:
        return self.upper() if self.monotone else self.lower()

    def end_states(self) -> TwoStateSummary:
        k = float(m.kappa_z(self.z[0], self.z[-1]))
        return TwoStateSummary(k * k)


def budget_model(zfun: Callable[[np.ndarray], np.ndarray], q0, q1, npts=20001) -> Budget:
    """Λ = ∫|Z'(q)|/Re Z dq for a modeled Z(q).  Table I, SI S6.7 item 3 [numerics: dense midpoint rule].

    Sampled on a uniform grid; refine ``npts`` for convergence (checked by halving).
    """
    def L(n):
        q = np.linspace(q0, q1, n)
        z = np.asarray(zfun(q), dtype=complex)
        if np.any(z.real <= 0):
            raise ValueError("Re Z must stay positive along the trajectory")
        zm = 0.5 * (z[1:] + z[:-1])
        return float(np.sum(np.abs(np.diff(z)) / zm.real))

    a, b = L(npts // 2 + 1), L(npts)
    return Budget(b, EXACT, "Table I, Paper eq. (4)", f"quadrature change {abs(b - a):.2e}")


def budget_gamma_samples(g) -> Budget:
    """Λ of a densely sampled smooth reflection trajectory.  Paper eq. (4) [numerics]."""
    return Budget(geo.path_length_gamma(g), EXACT, "Paper eq. (4)")


def budget_matrix_model(zfun: Callable[[float], np.ndarray], q0, q1, npts=4001) -> Budget:
    """Λ = ∫‖R^{-1/2}Z'R^{-1/2}‖₂ dq for a multiport impedance model.  Table I, Paper eq. (5)."""
    qs = np.linspace(q0, q1, npts)
    return Budget(mx.matrix_path_length_z([zfun(q) for q in qs]), EXACT, "Table I, Paper eq. (5)")


def budget_matrix_samples(gs) -> Budget:
    """Σ d(Γ_i, Γ_i+1) with the matrix distance (S4.11) — lower estimate.  SI S6.7."""
    return Budget(mx.geodesic_polygon_length_matrix(gs), LOWER, "SI eq. (S4.11), S6.7", "lower estimate")


# ---------------------------------------------------------------- combinations
def combine_independent_line_elements(dls):
    """Independent elements: dΛ = max_k dΛ_k.  Paper §IV, SI S6.5."""
    return float(np.max(dls))


def joint_path_length_bounds(lengths):
    """Simultaneous sweep of independent elements: max_k Λ_k ≤ Λ ≤ Σ_k Λ_k.  Paper §IV, SI S15.4."""
    lengths = np.asarray(lengths, dtype=float)
    return float(lengths.max()), float(lengths.sum())
