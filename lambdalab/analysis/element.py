"""Element models evaluated at the design frequency and over frequency (Paper Table I, SI S6)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from ..core import cells, elements as el, geometry as geo, metrics as m


@dataclass
class ElementEval:
    budget: Optional[el.Budget]
    two: Optional[el.TwoStateSummary]
    traj: Optional[np.ndarray]            # reflection trajectory in z0 (start first)
    z_states: Optional[np.ndarray]        # two (or sampled) impedances
    obj: object = None
    traj_label: str = "element"
    budget_vs_f: Optional[Callable] = None
    kappa2_vs_f: Optional[Callable] = None
    notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    f_samples: Optional[np.ndarray] = None   # imported data: only these frequencies can be judged
    budget_kind_vs_f: str = "exact"
    band_notes: List[str] = field(default_factory=list)


def evaluate_element(state) -> ElementEval:
    ek = state.get("element")
    v = state["values"]
    f = state["f"]
    z0 = state["z0"]
    w = 2 * math.pi * f
    if ek == "varactor":
        var = el.Varactor(v["rs"], v["cmin"], v["cmax"], f, v.get("rp") or 0.0)
        c = var.sweep_c(3001)
        traj = geo.z_to_gamma(var.z(c), z0)
        return ElementEval(var.budget(), var.two_state(), traj, var.z(np.array([var.cmin, var.cmax])), var,
                           "varactor", lambda ff: var.budget_vs_f(ff), lambda ff: (var.budget_vs_f(ff)) ** 2)
    if ek == "cellmodel":
        var = el.Varactor(v["rs"], v["cmin"], v["cmax"], f)
        c = var.sweep_c(6001)
        traj = cells.e2_cell_gamma(c, f, z0, l1=v["l1"], l2=v["l2"], r=v["rs"])
        e = ElementEval(var.budget(), var.two_state(), traj, var.z(np.array([var.cmin, var.cmax])), var,
                        "cell model", lambda ff: var.budget_vs_f(ff), lambda ff: (var.budget_vs_f(ff)) ** 2)
        e.notes.append("the fixed L1, L2 are lossless: the cell trajectory keeps the varactor length (SI S2, S18 E2)")
        return e
    if ek == "constq":
        q = el.ConstantQ(v["q"], v["cmin"], v["cmax"], f)
        traj = geo.z_to_gamma(q.z(q.sweep(3001)), z0)
        b = q.budget()
        alpha = v.get("alpha") or 0.0
        q_of = lambda ff: v["q"] * (f / np.asarray(ff, dtype=float)) ** alpha          # Q(f) = Q (f0/f)^α
        n = q.n
        e = ElementEval(b, q.two_state(), traj, q.z(np.array([q.vmin, q.vmax])), q, "constant-Q capacitor",
                        lambda ff: np.sqrt(1 + q_of(ff) ** 2) * np.log(n),                  # SI (S6.2) with Q(f)
                        lambda ff: (1 + q_of(ff) ** 2) * (n - 1) ** 2 / n)
        if alpha == 0:
            e.band_notes.append("Q is taken independent of frequency (α = 0). Over a wide band set its frequency law: "
                                "a constant-Q budget follows Q(f) (Paper §IV).")
        return e
    if ek == "dielectric":
        td = el.TunableDielectric(v["emin"], v["emax"], v["tand"])
        b = td.budget()
        q = el.ConstantQ(1 / v["tand"], v["emin"], v["emax"], f)
        cap = q.sweep(3001)
        z = q.z(cap * 1e-12 / v["emin"])  # capacitance ∝ εr, scale irrelevant (budget is scale invariant)
        z *= z0 / abs(z[len(z) // 2])
        alpha = v.get("alpha") or 0.0
        tau = td.tau
        tand_of = lambda ff: v["tand"] * (np.asarray(ff, dtype=float) / f) ** alpha
        e = ElementEval(b, q.two_state(), geo.z_to_gamma(z, z0), None, td, "representative dielectric cell",
                        lambda ff: np.sqrt(1 + 1 / tand_of(ff) ** 2) * np.log(1 / (1 - tau)))   # Paper eq. (14)
        e.notes.append(f"material FoM τ/tanδ = {td.material_fom():.3g} (small-τ approximation of Λ, Paper eq. (14))")
        e.notes.append("representative capacitor ∝ εr, scaled so |Z| at mid-sweep equals chart Z0; "
                       "the material alone does not specify an absolute impedance (Paper §IV)")
        if alpha == 0:
            e.band_notes.append("tanδ is taken independent of frequency (α = 0); set its frequency law for a wide band.")
        return e
    if ek == "switch":
        s = el.Switch(v["ron"], v["roff"], v["coff"], f)
        zz = np.array(s.states_z())
        e = ElementEval(None, s.two_state(), None, zz, s, "switch", None, lambda ff: s.kappa2(ff))
        e.notes.append(f"f_c = {s.fc/1e12:.4g} THz; κ ≈ f_c/f only while 1/(ωC_off) ≫ |R_off − R_on| "
                       f"({'holds' if s.reactive_dominated() else 'does NOT hold'} here, SI S6.3)")
        if abs(v["roff"] - v["ron"]) > 0:
            floor = abs(v["roff"] - v["ron"]) / math.sqrt(v["ron"] * v["roff"])
            e.band_notes.append(f"In this switch model κ never falls below |R_off − R_on|/√(R_on R_off) = {floor:.3g}, at "
                                "any frequency (SI S6.3). That floor is only as good as R_on, R_off and C_off at the band's "
                                "frequencies — set the model's validity range.")
        return e
    if ek == "twostate":
        zz = np.array([v["r1"] + 1j * v["x1"], v["r2"] + 1j * v["x2"]])
        return ElementEval(None, el.TwoStateElement(*zz).two_state(), None, zz, None, "two states")
    if ek == "table":
        tab = state.get("table") or {}
        if tab.get("error"):
            raise ValueError(tab["error"])
        if not all(key in tab for key in ("q", "r", "x")):
            raise ValueError("enter at least two table rows: control q, resistance R, reactance X")
        t = el.TableTrajectory(tab["q"], np.asarray(tab["r"]) + 1j * np.asarray(tab["x"]), bool(state.get("monotone")))
        b = t.best_for_exclusion()
        # draw the linear interpolant in the impedance plane (an estimate, SI E3)
        zz = np.concatenate([np.linspace(t.z[i], t.z[i + 1], 200, endpoint=False) for i in range(len(t.z) - 1)] + [t.z[-1:]])
        e = ElementEval(b, t.end_states(), geo.z_to_gamma(zz, z0), t.z, t, "table Z(q)")
        e.notes.append(f"sampled sum (lower) {t.lower().value:.4g}; linear interpolation (estimate) {t.interpolated().value:.4g}"
                       + (f"; monotone upper bound {t.upper().value:.4g}" if t.monotone else
                          "; tick 'monotone between points' to get an upper bound that can exclude (SI E3)"))
        return e
    if ek == "data":
        sw = state.get("data")
        if sw is None:
            raise ValueError("import a file first (drag a .sNp, folder, .mdf or .csv onto the window)")
        fi = int(np.argmin(np.abs(sw.f - f)))
        if abs(sw.f[fi] - f) > 1e-6 * f:
            raise ValueError(f"{f/1e9:g} GHz is not a sampled frequency; nearest is {sw.f[fi]/1e9:g} GHz")
        coef = state.get("coef", (0, 0))
        tr = sw.at_reference(z0).coefficient(coef[0], coef[1], fi)
        lower = sw.lower_budget(fi)
        b = el.Budget(lower, el.LOWER, "SI S6.7 (sampled sum)", "lower estimate: cannot exclude")
        if sw.nports == 1 and state.get("monotone"):
            b = el.Budget(sw.upper_budget(fi), el.UPPER, "SI S18 E3 (monotone between samples)")
        d = sw.state_distance(0, len(sw.states) - 1, fi)
        two = el.TwoStateSummary(float(m.kappa_from_d(d)) ** 2, "SI eq. (S4.11)" if sw.nports > 1 else "SI eq. (S2.6)")
        e = ElementEval(b, two, tr, None, sw, f"data S{coef[0]+1}{coef[1]+1}",
                        None)
        if sw.nports > 1:
            e.notes.append("matrix budget and distances use the matrix metric (Paper (5), SI (S4.11)); the chart shows "
                           f"the selected coefficient S{coef[0]+1}{coef[1]+1} only (SI S17.4)")
        # per-frequency resources at the file's own frequencies only (no interpolation for verdicts)
        if sw.nports == 1 and state.get("monotone"):
            lam_f = np.array([sw.upper_budget(i) for i in range(len(sw.f))])
            e.budget_kind_vs_f = el.UPPER
        else:
            lam_f = sw.lower_budget_vs_f()
            e.budget_kind_vs_f = el.LOWER
        d_f = np.array([sw.state_distance(0, len(sw.states) - 1, i) for i in range(len(sw.f))])
        lookup = lambda arr: (lambda ff: np.array([arr[int(np.argmin(np.abs(sw.f - x)))] for x in np.atleast_1d(ff)]))
        e.budget_vs_f = lookup(lam_f)
        e.kappa2_vs_f = lookup(np.asarray(m.kappa_from_d(d_f)) ** 2)   # end-state distance: exact at each sample
        e.f_samples = sw.f.copy()
        return e
    raise ValueError("choose an element model")
