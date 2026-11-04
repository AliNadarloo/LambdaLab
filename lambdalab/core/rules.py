"""Design rules (Paper §V, Table II; SI Notes S7–S16).

Every rule is a NECESSARY condition for a fixed, linear, time-invariant, small-signal
passive network (Paper §V, §X).  Losses are in nepers internally (ℓ = −ln|t|).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from . import metrics as m
from .elements import Budget, EXACT
from .geometry import NEPER_TO_DB

NOT_EXCLUDED = "Not excluded"
EXCLUDED = "Excluded for this element model in any passive topology"
INCONCLUSIVE = "Not decided: only a lower estimate of the budget is available"

FOM_CONST = (180.0 / math.pi) / NEPER_TO_DB  # 6.596 °/dB per rad/Np, SI S7.3


@dataclass
class Result:
    """Outcome of one rule.

    ``required`` and ``available`` are in the same unit (``unit``); ``larger_is_better``
    says which way the comparison goes (available ≥ required passes when True).
    For loss floors, ``required`` is the floor and ``available`` the specified loss
    (passes when the specified loss is at least the floor).  For an upper bound such as
    the FoM bound, ``larger_is_better`` is False and ``available`` is the claimed value.
    """

    rule: str
    required: float
    available: Optional[float]
    unit: str
    equation: str
    larger_is_better: bool = True
    budget_kind: str = EXACT
    attained_by: Optional[str] = None
    notes: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def passed(self) -> Optional[bool]:
        if self.available is None:
            return None
        if self.larger_is_better:
            return self.available >= self.required * (1 - 1e-12)
        return self.available <= self.required * (1 + 1e-12)

    @property
    def verdict(self) -> str:
        if self.passed is None:
            return "Requirement only (no element given)"
        if self.passed:
            return NOT_EXCLUDED
        if self.budget_kind in ("lower", "estimate"):
            return INCONCLUSIVE
        return EXCLUDED

    @property
    def margin(self) -> Optional[float]:
        if self.available is None:
            return None
        return (self.available - self.required) if self.larger_is_better else (self.required - self.available)

    @property
    def utilization(self) -> Optional[float]:
        """u = Λ_req/Λ (Paper §IX step 5)."""
        if (self.available is None or not self.larger_is_better or self.available == 0
                or self.unit not in ("Λ", "Λ1Λ2", "d", "κ²")):
            return None
        return self.required / self.available


def _avail(budget):
    if budget is None:
        return None, EXACT
    if isinstance(budget, Budget):
        return budget.value, budget.kind
    return float(budget), EXACT


def _check_loss(ell, name="ℓ_max"):
    if not ell > 0:
        raise ValueError(f"{name} must be > 0 (a lossless response needs infinite budget)")


# ================================================================ Rule 1: phase
def phase_rule(phi_rad, ell_max, budget=None) -> Result:
    """Λ ≥ Φ/sinh ℓ_max.  Paper eq. (15) (peak), SI S7.2.

    Equality for a constant-loss circle transferred without loss (e.g. behind a circulator);
    a particular element trajectory may not reach it (Rule 3).
    """
    _check_loss(ell_max)
    if phi_rad <= 0:
        raise ValueError("phase travel Φ must be > 0")
    lam, kind = _avail(budget)
    r = Result("Rule 1 (phase range vs loss)", phi_rad / math.sinh(ell_max), lam, "Λ",
               "Λ ≥ Φ / sinh ℓ_max   [Paper eq. (15)]", budget_kind=kind,
               attained_by="constant-loss circular trajectory transferred without loss (SI S7.2); not a generic element")
    if lam is not None:
        floor = min_peak_loss(phi_rad, lam)
        r.extra["min_peak_loss_db"] = NEPER_TO_DB * floor
        r.extra["min_mean_loss_db"] = NEPER_TO_DB * floor
        r.extra["ceiling_amplitude"] = math.exp(-floor)
    return r


def min_peak_loss(phi_rad, lam):
    """ℓ_max ≥ asinh(Φ/Λ) (nepers).  Paper eq. (15)."""
    if phi_rad == 0:
        return 0.0
    return float("inf") if lam == 0 else math.asinh(phi_rad / lam)


def mean_loss_floor(phi_rad, lam):
    """Phase-weighted mean loss ℓ̄_φ ≥ asinh(Φ/Λ).  Paper eq. (15), SI S7.2 (Jensen)."""
    return min_peak_loss(phi_rad, lam)


def occupancy_bound(lam, ell0):
    """Φ_{ℓ≤ℓ0} ≤ Λ sinh ℓ0.  Paper eq. (15)."""
    return lam * math.sinh(ell0)


def ceiling_amplitude(phi_rad, lam):
    """Constant-amplitude ceiling e^{−asinh(Φ/Λ)}.  SI S9.2."""
    return math.exp(-min_peak_loss(phi_rad, lam))


def ceiling_ring_price(phi_rad, lam):
    """Price ring of the ceiling: Λ360 = 2πΛ/Φ.  SI S17.4 C(2)."""
    return 2 * math.pi * lam / phi_rad


def winding_loss_floor(w, lam):
    """ℓ̄_φ, ℓ_max ≥ asinh(2π|w|/Λ).  SI S7.6."""
    return math.asinh(2 * math.pi * abs(w) / lam)


def fom(phi_r_rad, ell_max):
    """FoM = Φ_r°/IL_max = 6.596 Φ_r/ℓ_max (°/dB).  Paper §V-A, SI S7.3."""
    return FOM_CONST * phi_r_rad / ell_max


def fom_bound(lam, ell_max, reported_fom=None, budget_kind=EXACT) -> Result:
    """FoM ≤ 6.596 Λ sinh ℓ_max/ℓ_max (°/dB).  Paper eq. (16), SI S7.3; budget kind as SI S6.7."""
    _check_loss(ell_max)
    b = FOM_CONST * lam * math.sinh(ell_max) / ell_max
    return Result("FoM bound", b, reported_fom, "°/dB",
                  "FoM ≤ 6.596 Λ sinh ℓ_max / ℓ_max   [Paper eq. (16)]", larger_is_better=False,
                  budget_kind=budget_kind)


def varactor_loss_floor_db(phi_rad, qmax, n):
    """IL_max ≥ 8.686 asinh[Φ/(Q_max(1 − 1/n))] dB.  Paper eq. (17)."""
    return NEPER_TO_DB * math.asinh(phi_rad / (qmax * (1 - 1 / n)))


def varactor_frequency_ceiling(fcv, n, ell_max, phi_rad):
    """f ≤ f_cv(1 − 1/n) sinh ℓ_max/Φ.  Paper eq. (17), SI S7.4."""
    return fcv * (1 - 1 / n) * math.sinh(ell_max) / phi_rad


def ttd_max_delay(fcv, n, ell_max, f_high):
    """Δτ ≤ f_cv(1 − 1/n) sinh ℓ_max/(2π f_H²).  Paper eq. (18), SI eq. (S7.3)."""
    return fcv * (1 - 1 / n) * math.sinh(ell_max) / (2 * math.pi * f_high ** 2)


def ttd_rule(delay, f_high, ell_max, fcv, n) -> Result:
    """Δτ f_H² ≤ f_cv(1 − 1/n) sinh ℓ_max/(2π).  Paper eq. (18)."""
    _check_loss(ell_max)
    return Result("True-time delay (varactor)", delay, ttd_max_delay(fcv, n, ell_max, f_high), "s",
                  "Δτ f_H² ≤ f_cv(1−1/n) sinh ℓ_max / 2π   [Paper eq. (18)]")


def rs_tolerance(rs, lam, lam_req):
    """Λ ∝ 1/R_s ⇒ R_s ≤ R_s Λ/Λ_req.  SI S18 E1."""
    return rs * lam / lam_req


# ================================================================ Rule 2: element count
def element_count_rule(phi_rad, n_elements=None, monotone=True, linear_fractional=True) -> Result:
    """Φ < N·360°, i.e. N > Φ/2π.  Paper eq. (19), SI S8.

    Valid for linear-fractional elements in one common control swept monotonically, with
    the selected response nonzero.
    """
    if not (monotone and linear_fractional):
        raise ValueError("Rule 2 needs linear-fractional elements and one common monotone control")
    nmin = math.floor(phi_rad / (2 * math.pi)) + 1
    r = Result("Rule 2 (element count)", nmin, n_elements, "elements",
               "Φ < N · 360°   [Paper eq. (19)]")
    r.notes.append("valid for identical linear-fractional elements, one common monotone control, nonzero response")
    return r


# ================================================================ Rule 3: horocycle
@dataclass
class Horocycle:
    s: float
    theta1: float     # ϑ1 (rad)
    lam: float
    phi: float        # phase travel (rad)

    @property
    def t_min(self):
        """|t|_min = 2s − 1.  Paper eq. (20)."""
        return 2 * self.s - 1

    @property
    def t_end(self):
        return abs(1 - self.s + self.s * np.exp(1j * self.theta1))

    def points(self, npts=2001):
        """Segment 1 − s + s e^{jϑ}, ϑ ∈ [ϑ1, 2π − ϑ1], tangent at γ = 1.  Paper eq. (20)."""
        th = np.linspace(self.theta1, 2 * math.pi - self.theta1, npts)
        return 1 - self.s + self.s * np.exp(1j * th)


def horocycle_symmetric(s, theta1) -> Horocycle:
    """Λ = 2cot(ϑ1/2)/(1−s), Φ = 2π − 2arg(1 − s + s e^{jϑ1}).  Paper eq. (20), SI S9.1 Step 4."""
    lam = 2 / math.tan(theta1 / 2) / (1 - s)
    phi = 2 * math.pi - 2 * np.angle(1 - s + s * np.exp(1j * theta1))
    return Horocycle(s, theta1, lam, phi)


def theta1_for(lam, s):
    """Invert Λ = 2cot(ϑ1/2)/(1−s): ϑ1 = 2 atan[2/(Λ(1−s))].  Paper eq. (20)."""
    return 2 * math.atan(2 / (lam * (1 - s)))


def solve_symmetric_horocycle(lam, phi_rad) -> Horocycle:
    """Symmetric segment of length Λ and phase travel Φ enclosing the origin (½ < s < 1).

    Solves eq. (20) for s by root finding [numerics].  SI S9.2.
    """
    if lam <= 0:
        raise ValueError("Λ must be > 0")
    phi_max = 2 * math.pi - theta1_for(lam, 0.5)  # s → ½⁺
    if not (math.pi < phi_rad < phi_max):
        raise ValueError(
            f"a symmetric horocycle with ½<s<1 and Λ={lam:.4g} covers phase travel in "
            f"(180°, {math.degrees(phi_max):.2f}°); requested {math.degrees(phi_rad):.2f}°")

    def f(s):
        return horocycle_symmetric(s, theta1_for(lam, s)).phi - phi_rad

    s = brentq(f, 0.5 + 1e-12, 1 - 1e-12, xtol=1e-15, rtol=1e-15, maxiter=500)
    return horocycle_symmetric(s, theta1_for(lam, s))


def horocycle_rule(lam, phi_rad, required_min_amplitude=None) -> Result:
    """Single-element lossless cell: best symmetric worst amplitude 2s − 1.  Paper Rule 3, eq. (20).

    The symmetric segment is realized by an explicit lossless cell (SI S9 Step 5, S18 E2).
    Rule 1's ceiling e^{−asinh(Φ/Λ)} bounds every passive cell.
    """
    h = solve_symmetric_horocycle(lam, phi_rad)
    r = Result("Rule 3 (horocycle law): best symmetric |t|min",
               h.t_min, None, "|t|",
               "Λ = 2cot(ϑ1/2)/(1−s), |t|_min = 2s−1   [Paper eq. (20)]",
               attained_by="line–transformer–line lossless cell (SI S9 Step 5, S18 E2)")
    r.extra.update(s=h.s, theta1_deg=math.degrees(h.theta1), t_min=h.t_min, t_end=h.t_end,
                   ceiling=ceiling_amplitude(phi_rad, lam))
    r.notes.append("scope: one propagating channel, lossless fixed structure, constant-R_s element (SI S9.1)")
    if required_min_amplitude is not None:
        r.notes.append("this symmetric construction " + ("meets" if h.t_min >= required_min_amplitude else "does not meet")
                       + " the requested amplitude; Rule 1 supplies the general passive-cell exclusion test")
    return r


# ================================================================ Rule 4: two-state
def master_inequality_holds(t1, t2, kappa2):
    """|t1 − t2|² ≤ (κ²/4)(1 − |t1|²)(1 − |t2|²).  Paper eq. (21), SI eq. (S10.1)."""
    return abs(t1 - t2) ** 2 <= kappa2 / 4 * (1 - abs(t1) ** 2) * (1 - abs(t2) ** 2) * (1 + 1e-12)


def spst_kappa2_required(L1, L2):
    """κ² ≥ 4(√L2 − √L1)²/[(L1 − 1)(L2 − 1)], L = |t|^{-2}.  Paper Rule 4.1, SI eq. (S10.2)."""
    if L1 <= 1 or L2 <= 1:
        raise ValueError("power loss ratios must exceed 1 (a lossless state needs infinite contrast)")
    return 4 * (math.sqrt(L2) - math.sqrt(L1)) ** 2 / ((L1 - 1) * (L2 - 1))


def spst_rule(il1_db, il2_db, kappa2=None) -> Result:
    """SPST / attenuator step (phase free).  Paper Rule 4.1.  Attained by a 90° hybrid (SI S10.4)."""
    L1, L2 = 10 ** (il1_db / 10), 10 ** (il2_db / 10)
    return Result("Rule 4.1 (SPST / step)", spst_kappa2_required(L1, L2), kappa2, "κ²",
                  "κ² ≥ 4(√L2−√L1)² / [(L1−1)(L2−1)]   [Paper Rule 4.1]",
                  attained_by="ideal 90° hybrid with two identical lossless arms (SI S10.4)")


def spst_ideal_isolation_floor_db(K):
    """IL_on ≥ 20 log10[(K + 1)/(K − 1)] = 10 log10(1 + 4/κ²) dB; |t_on| ≤ r_c.  Paper Rule 4.1, SI S10.2."""
    return 0.0 if math.isinf(K) else (float("inf") if K == 1 else 20 * math.log10((K + 1) / (K - 1)))


def phase_bit_loss_floor(kappa, dphi_rad):
    """Equal loss: sinh ℓ ≥ 2 sin(Δφ/2)/κ → ℓ (nepers).  Paper Rule 4.2, SI eq. (S10.3)."""
    contrast = 2 * abs(math.sin(dphi_rad / 2))
    return (float("inf") if contrast > 0 else 0.0) if kappa == 0 else math.asinh(contrast / kappa)


def phase_bit_rule(dphi_rad, il_db=None, kappa=None) -> Result:
    """Balanced phase bit: IL ≥ 8.686 asinh(2 sin(Δφ/2)/κ) dB.  Paper Rule 4.2.  Attained (SI S10.4)."""
    if kappa is None:
        raise ValueError("phase-bit rule needs the element κ")
    floor = NEPER_TO_DB * phase_bit_loss_floor(kappa, dphi_rad)
    r = Result(f"Rule 4.2 ({math.degrees(dphi_rad):.4g}° bit, equal loss)", floor, il_db, "dB",
               "sinh ℓ ≥ 2 sin(Δφ/2) / κ   [Paper Rule 4.2]",
               attained_by="ideal 90° hybrid with two identical lossless arms (SI S10.4)")
    r.extra["floor_db"] = floor
    return r


def bit180_amplitude_max(K):
    """180° bit: |t| ≤ (√K − 1)/(√K + 1) = tanh(d/4).  Paper Rule 4.2, SI S10.3 (Vendik eq. (9))."""
    return (math.sqrt(K) - 1) / (math.sqrt(K) + 1)


def phase_bit_small_loss(K, dphi_rad, fc_over_f=None):
    """Small-loss forms: |t| ≈ 1 − 2 sin(Δφ/2)/√K; dissipated ≈ 4(f/f_c) sin(Δφ/2).  SI S10.3 (κ ≫ 1)."""
    out = {"t_approx": 1 - 2 * math.sin(dphi_rad / 2) / math.sqrt(K)}
    if fc_over_f:
        out["dissipated_fraction_approx"] = 4 / fc_over_f * math.sin(dphi_rad / 2)
    return out


def filter_rule(passband_db, stopband_db, kappa2=None) -> Result:
    """Tunable/switched filter at f0: Rule 4.1 with (L_p, L_s).  Paper Rule 4.3, SI S13."""
    r = spst_rule(passband_db, stopband_db, kappa2)
    r.rule = "Rule 4.3 (filter, two-state at f0)"
    r.notes.append("must hold at every f0 of the tuning range; the highest frequency is usually decisive (SI S13)")
    r.extra["kappa_required"] = math.sqrt(r.required)
    r.extra["K_required"] = float(m.K_from_kappa(math.sqrt(r.required)))
    return r


# ================================================================ Rule 5: routing
def routing_separation(eta, c=0.0):
    """δ_{η,c} = 2 arcosh[(1 − ηc)/(1 − η)].  Paper eq. (22), SI eq. (S11.2)."""
    if not (0 < eta < 1):
        raise ValueError("efficiency η must be in (0, 1)")
    if not (0 <= c < 1):
        raise ValueError("overlap c must be in [0, 1)")
    return 2 * math.acosh((1 - eta * c) / (1 - eta))


def routing_eta_max(D, c=0.0):
    """η ≤ [1 − sech(D/2)]/[1 − c sech(D/2)] for settings D apart.  SI eq. (S11.2)."""
    sh = 1 / math.cosh(D / 2)
    return (1 - sh) / (1 - c * sh)


def routing_rule(eta, c, d_available=None) -> Result:
    """Settings must be ≥ δ_{η,c} apart.  Paper Rule 5 / Rule 8a."""
    return Result("Rule 5 (routing)", routing_separation(eta, c), d_available, "d",
                  "δ = 2 arcosh[(1−ηc)/(1−η)]   [Paper eq. (22)]")


def spdt_loss_floor(K):
    """1 − η ≥ 2√K/(K + 1) = √(1 − r_c²).  Paper eq. (23), SI eq. (S11.3).  Returns (1−η, dB)."""
    x = 0.0 if math.isinf(K) else 2 * math.sqrt(K) / (K + 1)
    return x, float("inf") if x == 1 else -10 * math.log10(1 - x)


def spdt_rule(K, il_db=None) -> Result:
    loss, db = spdt_loss_floor(K)
    r = Result("Rule 5 (SPDT/SPnT/T-R, ideal isolation)", db, il_db, "dB",
               "1 − η ≥ 2√K/(K+1)   [Paper eq. (23)]")
    r.extra["loss_fraction"] = loss
    r.notes.append("identical switches toggled singly or in complementary sets (Paper Rule 5)")
    return r


def quarter_wave_spdt_loss(ron, roff, coff, f, z):
    """1 − η ≈ R_on/Z + ω²C_off²R_off Z (minimum 2f/f_c at Z = √(R_on/R_off)/(ωC_off)).  SI eq. (S11.4)."""
    w = 2 * math.pi * f
    return ron / z + w * w * coff * coff * roff * z


# ================================================================ Rule 6: amplitude
def attenuator_required(ell1, ell2):
    """Λ ≥ ln[tanh(ℓ2/2)/tanh(ℓ1/2)].  Paper eq. (24), SI S12.1."""
    if not (0 < ell1 < ell2):
        raise ValueError("need 0 < ℓ1 < ℓ2 (requirement diverges as ℓ1 → 0)")
    return math.log(math.tanh(ell2 / 2) / math.tanh(ell1 / 2))


def attenuator_rule(il1_db, il2_db, budget=None) -> Result:
    lam, kind = _avail(budget)
    return Result("Rule 6 (attenuator)", attenuator_required(il1_db / NEPER_TO_DB, il2_db / NEPER_TO_DB), lam, "Λ",
                  "Λ ≥ ln[tanh(ℓ2/2)/tanh(ℓ1/2)]   [Paper eq. (24)]", budget_kind=kind,
                  attained_by="radial (geodesic) element trajectory transferred without loss (SI S12.1)")


def vector_modulator_required(rho):
    """Λ1Λ2 ≥ 16ρ²/(1 − ρ²), two continuous controls.  Paper Rule 6, SI S12.2."""
    return 16 * rho * rho / (1 - rho * rho)


def vector_modulator_rule(rho, lam1=None, lam2=None) -> Result:
    prod = None if (lam1 is None or lam2 is None) else lam1 * lam2
    r = Result("Rule 6 (vector modulator, exact coverage)", vector_modulator_required(rho), prod, "Λ1Λ2",
               "Λ1Λ2 ≥ 16ρ²/(1−ρ²)   [Paper Rule 6]")
    r.notes.append("needs two continuous controls; one control cannot cover an area (SI S12.2)")
    return r


# ================================================================ Rule 7: tuners
def reach_disk_z(za, lam):
    """Presented impedances satisfy (R − R_A cosh Λ)² + (X − X_A)² ≤ R_A² sinh²Λ.  Paper eq. (25), SI S12.3.

    Returns (center, radius) in the impedance plane.
    """
    za = complex(za)
    if za.real <= 0:
        raise ValueError("R_A must be > 0")
    return complex(za.real * math.cosh(lam), za.imag), za.real * math.sinh(lam)


def z_distance(z1, z2):
    """d between impedances: 2 atanh|(Z1 − Z2)/(Z1 + Z2*)|.  Paper Prop. 1.3."""
    return float(2 * np.arctanh(m.contrast_z(z1, z2)))


def matchable(zl, za, lam):
    """A load is matchable only if its conjugate Z_L* lies in the reach disk: d(Z_L*, Z_A) ≤ Λ.  Paper Rule 7, SI S17.4 G."""
    return z_distance(np.conj(zl), za) <= lam * (1 + 1e-12)


def mismatch_cost_db(eps):
    """A presented reflection at distance ε from Z_L* costs 20 log10 cosh(ε/2) dB.  Paper Rule 7b."""
    return 20 * math.log10(math.cosh(eps / 2))


def switched_states_required(vswr, ml_db):
    """M ≥ (S − 1)²/[4S(10^{ML/10} − 1)].  Paper eq. (26), SI S12.2."""
    if vswr <= 1:
        raise ValueError("VSWR must be > 1")
    if ml_db <= 0:
        raise ValueError("mismatch loss allowance must be > 0 dB")
    return (vswr - 1) ** 2 / (4 * vswr * (10 ** (ml_db / 10) - 1))


def switched_tuner_rule(vswr, ml_db, n_states=None) -> Result:
    req = switched_states_required(vswr, ml_db)
    r = Result("Rule 7c (switched tuner states)", math.ceil(req - 1e-12), n_states, "states",
               "M ≥ (S−1)² / [4S(10^{ML/10}−1)]   [Paper eq. (26)]")
    r.extra["bound_real"] = req
    return r


def exact_coverage_required(vswr):
    """Two continuous elements: Λ1Λ2 ≥ 4(S − 1)²/S.  Paper Rule 7c, SI S12.2."""
    return 4 * (vswr - 1) ** 2 / vswr


def tolerance_vanishes(vswr, ml_db):
    """One fixed match meets the allowance over the whole VSWR-S disk: ε0 ≥ D = ln S.  SI S12."""
    return 2 * math.acosh(10 ** (ml_db / 20)) >= math.log(vswr)


def finite_tolerance_check(lam1, lam2, vswr, ml_db, n_eps=4000):
    """N1N2 ≥ sinh²(D/2)/sinh²[(ε0+ε)/2] for every ε > 0, N_k = max(1, ⌈Λ_k/2ε⌉).  SI eq. (S12.1).

    D = ln S; ε0 = 2 arcosh 10^{ML/20} (SI S17.4 D).  The left side is piecewise constant and
    smallest just above the breakpoints ε = Λ_k/(2j); those points and a log grid are checked
    [numerics].  Returns (passes, worst_ratio LHS/RHS, eps_at_worst).
    """
    D = math.log(vswr)
    e0 = 2 * math.acosh(10 ** (ml_db / 20))
    target = math.sinh(D / 2) ** 2
    eps = list(np.geomspace(1e-6, 50, n_eps))
    for lam in (lam1, lam2):
        for j in range(1, 2000):
            e = lam / (2 * j)
            if e < 1e-6:
                break
            eps.append(e * (1 + 1e-9))
    worst, at = float("inf"), None
    for e in eps:
        n1 = max(1, math.ceil(lam1 / (2 * e)))
        n2 = max(1, math.ceil(lam2 / (2 * e)))
        ratio = n1 * n2 / (target / math.sinh((e0 + e) / 2) ** 2)
        if ratio < worst:
            worst, at = ratio, e
    return worst >= 1 - 1e-12, worst, at


def fixed_match_worst_efficiency(vswr):
    """A fixed match over loads within VSWR S has worst mismatch efficiency 4S/(S+1)².  SI S12.2."""
    return 4 * vswr / (vswr + 1) ** 2


def covering_count(D, eps):
    """At least sinh²(D/2)/sinh²(ε/2) balls of radius ε cover a disk of radius D.  SI S12.2."""
    return math.sinh(D / 2) ** 2 / math.sinh(eps / 2) ** 2


# ================================================================ Rule 8: antennas
def steering_required(eta, l_fs=None, c=None):
    """Λ ≥ 2√(η/(1−η)) L_FS ≥ 2√(η/(1−η)) arccos c.  Paper eq. (27), SI S14.3."""
    if not (0 < eta < 1):
        raise ValueError("η must be in (0, 1)")
    if l_fs is None:
        if c is None:
            raise ValueError("give the Fubini–Study length L_FS or the end-pattern correlation c")
        l_fs = math.acos(c)
    return 2 * math.sqrt(eta / (1 - eta)) * l_fs


def steering_rule(eta, c=None, l_fs=None, budget=None) -> Result:
    lam, kind = _avail(budget)
    return Result("Rule 8b (continuous steering)", steering_required(eta, l_fs, c), lam, "Λ",
                  "Λ ≥ 2√(η/(1−η)) L_FS   [Paper eq. (27)]", budget_kind=kind)


def efficient_endpoints_lengths(eta):
    """Orthogonal patterns: chord L_g = 2 arcosh[1/(1−η)] vs constant power π√(η/(1−η)).  SI S14.4."""
    return 2 * math.acosh(1 / (1 - eta)), math.pi * math.sqrt(eta / (1 - eta))


# ================================================================ Rule 9: multiport
def unitary_path_required(l_u, ell_max):
    """Λ ≥ L_U/sinh ℓ_max, L_U = ∫‖U†dU‖₂.  Paper Rule 9a, SI S15.1."""
    _check_loss(ell_max)
    return l_u / math.sinh(ell_max)


def rank_rule(s0, s1, tuner_ports=None) -> Result:
    """Tuner ports ≥ rank(S1 − S0).  Paper Rule 9b, eq. (9), SI S15.3."""
    from .matrix import numerical_rank
    return Result("Rule 9b (rank test)", numerical_rank(np.asarray(s1) - np.asarray(s0)), tuner_ports, "ports",
                  "tuner ports ≥ rank(S1 − S0)   [Paper eq. (9), Rule 9b]")


# ================================================================ Rule 10: states, cascades
def max_states_one_path(lam, delta):
    """At most 1 + ⌊Λ/δ⌋ responses pairwise δ apart.  Paper Rule 10a, SI S16.1."""
    return 1 + math.floor(lam / delta + 1e-12)


def max_states_independent(lams, delta):
    """∏_k (1 + ⌊Λ_k/δ⌋).  Paper Rule 10a, SI S16.1."""
    return int(np.prod([1 + math.floor(l / delta + 1e-12) for l in lams]))


def cascade_factor(radii):
    """Delivered length ≤ ∏ r_j × input length.  Paper Rule 10b, SI S16.2."""
    return float(np.prod(radii))


def separation_mismatch_efficiency(delta):
    """For reflections, separation δ ⇒ mismatch efficiency sech²(δ/2).  Paper §V-I, SI S16.1."""
    return 1 / math.cosh(delta / 2) ** 2


# ================================================================ frequency ceilings
def frequency_ceiling(freqs, resource, requirement):
    """Highest frequency where resource(f) ≥ requirement(f), by linear interpolation of the
    margin between samples; never extrapolated beyond the band.  Paper §IV, Fig. 4, SI S17.4 E.

    Returns dict(f_ceiling or None, status) where status is one of
    'ceiling-in-band', 'passes-whole-band' (no ceiling up to f_max; nothing claimed above),
    'fails-whole-band'.
    """
    f = np.asarray(freqs, dtype=float)
    o = np.argsort(f)
    f = f[o]
    res = np.broadcast_to(np.asarray(resource, dtype=float), f.shape)[o]
    req = np.broadcast_to(np.asarray(requirement, dtype=float), f.shape)[o]
    marg = res - req
    ok = marg >= 0
    if ok.all():
        return {"f_ceiling": None, "status": "passes-whole-band", "f_max": float(f[-1])}
    if not ok.any():
        return {"f_ceiling": None, "status": "fails-whole-band", "f_min": float(f[0])}
    # last passing sample followed by a failing one, scanning from the top of the band
    for i in range(len(f) - 1, 0, -1):
        if ok[i - 1] and not ok[i]:
            fa, fb, ma, mb = f[i - 1], f[i], marg[i - 1], marg[i]
            fc = fa + (fb - fa) * ma / (ma - mb)
            highest_ok = f[ok].max()
            return {"f_ceiling": float(fc), "status": "ceiling-in-band",
                    "note": "" if highest_ok <= fc else "requirement is met again at higher sampled frequencies"}
    return {"f_ceiling": None, "status": "passes-whole-band", "f_max": float(f[-1])}
