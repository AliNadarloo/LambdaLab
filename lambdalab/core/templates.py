"""Device templates: specification + element → requirements, verdicts and the deciding rule.

Implements the design procedure of Paper §IX: translate the specification into requirements
(Table II), compare with the element budget, report utilization u = Λ_req/Λ.  Only rules of
Paper §V / SI S7–S16 are used (see rules.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from . import metrics as m
from . import rules as R
from .elements import Budget, Varactor
from .geometry import NEPER_TO_DB


@dataclass
class Report:
    template: str
    results: List[R.Result]
    notes: list = field(default_factory=list)
    overlays: dict = field(default_factory=dict)   # chart layers (rings, horocycles, …)

    @property
    def decided(self):
        return [r for r in self.results if r.passed is not None]

    @property
    def verdict(self) -> str:
        """EXCLUDED if any decided rule excludes; INCONCLUSIVE if a failure rests on a lower
        estimate only; otherwise NOT EXCLUDED (necessary conditions only, Paper §X)."""
        d = self.decided
        if any(r.verdict == R.EXCLUDED for r in d):
            return R.EXCLUDED
        if any(r.verdict == R.INCONCLUSIVE for r in d):
            return R.INCONCLUSIVE
        if d:
            return R.NOT_EXCLUDED
        return "Requirements only"

    @property
    def deciding(self) -> Optional[R.Result]:
        """The excluding rule, else the tightest rule (largest utilization or smallest relative margin)."""
        d = self.decided
        if not d:
            return None
        failed = [r for r in d if r.verdict == R.EXCLUDED] or [r for r in d if not r.passed]
        if failed:
            return failed[0]

        budget_rules = [r for r in d if r.utilization is not None]
        if budget_rules:                      # Paper §IX step 5: utilization of the budget decides
            return max(budget_rules, key=lambda r: r.utilization)

        def tightness(r):
            if r.available:
                return r.required / r.available if r.larger_is_better else r.available / r.required
            return 0.0
        return max(d, key=tightness)


def phase_shifter(budget: Budget, phase_deg, il_max_db, n_elements=None, reported_fom=None,
                  varactor: Optional[Varactor] = None, monotone_common_control=True) -> Report:
    """Analog phase shifter / TTD stage: Rules 1, 2, FoM bound; varactor floor and ceiling.  Paper §V-A,B."""
    phi = math.radians(phase_deg)
    ell = il_max_db / NEPER_TO_DB
    res = [R.phase_rule(phi, ell, budget)]
    res.append(R.fom_bound(budget.value, ell, reported_fom, budget.kind))
    if n_elements is not None and monotone_common_control:
        res.append(R.element_count_rule(phi, n_elements))
    rep = Report("Analog phase shifter", res)
    floor = f"phase-weighted mean loss ≥ {NEPER_TO_DB * R.mean_loss_floor(phi, budget.value):.3g} dB [Paper eq. (15)]"
    if budget.kind in ("lower", "estimate"):
        floor += f" — from a {budget.kind} estimate of Λ, so the true floor may be lower [SI S6.7]"
    rep.notes.append(floor)
    rep.notes.append("noise figure = insertion loss for a matched passive shifter at ambient temperature, so the "
                     "loss bounds are noise-figure floors [Paper §V-A, SI S7.7]")
    if varactor is not None:
        rep.notes.append(f"varactor peak-loss floor {R.varactor_loss_floor_db(phi, varactor.qmax(), varactor.n):.3g} dB, "
                         f"frequency ceiling {R.varactor_frequency_ceiling(varactor.fcv, varactor.n, ell, phi)/1e9:.4g} GHz "
                         f"[Paper eq. (17)]")
    ring = m.r_from_db(il_max_db)
    rep.overlays["price_ring"] = {"rho": float(ring), "il_db": il_max_db, "lambda360": float(m.lambda360(ring)),
                                  "price": float(m.lambda360(ring)) * phi / (2 * math.pi)}
    return rep


def single_element_cell(varactor: Varactor, phase_deg, z0=377.0, required_min_amplitude=None) -> Report:
    """Single-varactor reflecting cell: horocycle law, ceiling, improved cell.  Paper Rule 3, SI S9, S18 E2."""
    from .cells import improved_horocycle_cell
    lam = varactor.budget().value
    phi = math.radians(phase_deg)
    res = [R.horocycle_rule(lam, phi, required_min_amplitude)]
    ceil = R.ceiling_amplitude(phi, lam)
    rc = R.Result("Rule 1 ceiling: no passive cell keeps |t| above",
                  required_min_amplitude if required_min_amplitude is not None else ceil,
                  ceil if required_min_amplitude is not None else None, "|t|",
                  "|t| ≤ e^{−asinh(Φ/Λ)}   [Paper eq. (15), SI S9.2]")
    res.append(rc)
    rep = Report("Single-element reflecting cell", res)
    w = 2 * math.pi * varactor.f
    cell = improved_horocycle_cell(varactor.r_total, -1 / (w * varactor.cmin), -1 / (w * varactor.cmax), z0, phi)
    rep.overlays.update(ceiling_rho=ceil, horocycle=cell.horocycle, improved_cell=cell)
    rep.notes.append(f"improved cell (from the element): line {cell.line1_deg:.2f}°, transformer dividing the "
                     f"impedance by {cell.impedance_ratio:.2f} toward the port, line {cell.line2_deg:.2f}° "
                     f"(Z0 = {z0:g} Ω) [SI Lemma S2.1, S18 E2]")
    return rep


def two_state(kappa2, function, **spec) -> Report:
    """Two-state functions from the element κ² (Paper Rules 4, 5, 8a)."""
    kappa = math.sqrt(kappa2)
    K = float(m.K_from_kappa(kappa))
    d = float(m.d_from_kappa(kappa))
    res = []
    if function == "spst":
        res.append(R.spst_rule(spec["il_on_db"], spec["il_off_db"], kappa2))
    elif function == "spst_ideal":
        res.append(R.Result("Rule 4.1 (SPST, ideal isolation)", R.spst_ideal_isolation_floor_db(K), spec.get("il_on_db"),
                            "dB", "IL_on ≥ 20 log10[(K+1)/(K−1)]   [Paper Rule 4.1]",
                            attained_by="ideal 90° hybrid (SI S10.4)"))
    elif function == "bit":
        res.append(R.phase_bit_rule(math.radians(spec["step_deg"]), spec.get("il_db"), kappa))
    elif function == "filter":
        res.append(R.filter_rule(spec["passband_db"], spec["stopband_db"], kappa2))
    elif function == "spdt":
        res.append(R.spdt_rule(K, spec.get("il_db")))
    elif function in ("routing", "pattern", "polarization"):
        res.append(R.routing_rule(spec["eta"], spec.get("c", 0.0), d))
    else:
        raise ValueError(f"unknown two-state function {function!r}")
    rep = Report(f"Two-state: {function}", res)
    rep.notes.append(f"element: κ = {kappa:.4g}, d = {d:.4g}, K = {K:.4g} (CQF), r_c = {math.tanh(d/2):.6g}")
    return rep


def attenuator(budget: Budget, il_min_db, il_max_db) -> Report:
    return Report("Variable attenuator", [R.attenuator_rule(il_min_db, il_max_db, budget)])


def impedance_tuner(vswr, ml_db, n_states=None, lam1=None, lam2=None) -> Report:
    """Switched states (26); two continuous elements within the mismatch allowance by the
    finite-tolerance covering, which is weaker than exact coverage.  Paper Rule 7c, SI S12."""
    res = [R.switched_tuner_rule(vswr, ml_db, n_states)]
    if lam1 is not None and lam2 is not None:
        ok, worst, eps = R.finite_tolerance_check(lam1, lam2, vswr, ml_db)
        r = R.Result("Rule 7c (two continuous elements, within the allowance)", 1.0, worst, "ratio",
                     "N1N2 ≥ sinh²(D/2)/sinh²[(ε0+ε)/2] for every ε > 0, N_k = max(1, ⌈Λ_k/2ε⌉)   [SI S12]")
        r.extra["eps"] = eps
        res.append(r)
    rep = Report("Impedance tuner", res)
    if R.tolerance_vanishes(vswr, ml_db):
        rep.notes.append(f"a fixed match already meets {ml_db:g} dB over the whole VSWR {vswr:g} disk: "
                         "continuous tuning is not needed [SI S12]")
    rep.notes.append(f"presenting every load exactly would need Λ1Λ2 ≥ 4(S−1)²/S = "
                     f"{R.exact_coverage_required(vswr):.3g}; the allowance asks for less [Paper Rule 7c, SI S12]")
    return rep
