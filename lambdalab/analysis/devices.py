"""One analyzer per device template (Paper §V rules; SI S7–S16)."""

from __future__ import annotations

import math

import numpy as np

from .. import band as B, scene as sc
from ..core import cells, elements as el, geometry as geo, matrix as mx, metrics as m, rules as R, templates as T
from ..core.geometry import NEPER_TO_DB
from .element import ElementEval, evaluate_element
from .result import Analysis
from .spec import TEMPLATES, operating_band


def _band(state, e: ElementEval, what, requirement_fn=None, req_label="requirement", rule=""):
    """Band check of the element resource ('lambda' = path budget, 'd' = two-state distance)."""
    if what == "lambda":
        fn, kind, ylabel = e.budget_vs_f, e.budget_kind_vs_f, "path budget Λ"
    else:
        if e.kappa2_vs_f is None:
            return None
        k2 = e.kappa2_vs_f
        fn, kind, ylabel = (lambda ff: np.asarray(m.d_from_kappa(np.sqrt(k2(ff))))), el.EXACT, "two-state distance d"
    if fn is None:
        return None
    vl, vh = (state.get("valid") or [None, None])
    bc = B.check(operating_band(state), fn, requirement_fn, kind, ylabel, req_label, e.f_samples, (vl, vh))
    bc.notes = e.band_notes + bc.notes
    bc.rule = rule
    return bc


def _finish_traj(scene, e: ElementEval, state, name=None, role="traj"):
    if e.traj is not None:
        lam_ex = e.budget.value if (e.budget and e.budget.kind == el.EXACT) else None
        sc.add_trajectory(scene, e.traj, role, name or e.traj_label, state.get("dlam", 5.0), lam_exact=lam_ex)


def _an_phase(state):
    v = state["values"]
    e = evaluate_element(state)
    phi = math.radians(v["phi"])
    ell = v["ilmax"] / NEPER_TO_DB
    var = e.obj if isinstance(e.obj, el.Varactor) else None
    count_applies = state["element"] in ("varactor", "cellmodel", "constq", "dielectric")
    rep = T.phase_shifter(e.budget, v["phi"], v["ilmax"], v.get("nel"), v.get("fom"), var,
                          monotone_common_control=count_applies)
    if v.get("nel") is not None and not count_applies:
        rep.notes.append("Rule 2 is not applied to general table or imported trajectories: a common monotone "
                         "control and linear-fractional element laws must be established separately (SI S8).")
    if v.get("ttd") and v.get("fh"):
        if var is None:
            rep.notes.append("true-time-delay limit (18) needs a varactor model")
        else:
            rep.results.append(R.ttd_rule(v["ttd"], v["fh"], ell, var.fcv, var.n))
    rep.notes += e.notes
    lam_req = phi / math.sinh(ell)
    ring = rep.overlays["price_ring"]

    def build(pt):
        s = sc.base_scene(pt, TEMPLATES["phase"]["plotted"])
        _finish_traj(s, e, state)
        sc.add_ring(s, ring["rho"], "spec", f"spec ring {v['ilmax']:g} dB: price of Φ = {lam_req:.3g}",
                    tooltip=f"|t| = {ring['rho']:.4f}; Λ360 = {ring['lambda360']:.3g}; price of {v['phi']:g}° = {lam_req:.4g}")
        return s

    if v.get("ttd"):
        # true-time delay: the phase travel grows with frequency, Φ(f) = 2πfΔτ (Paper §V-A, eq. (18))
        req_fn = lambda ff: 2 * math.pi * np.asarray(ff, dtype=float) * v["ttd"] / math.sinh(ell)
        lbl = "requirement 2πfΔτ / sinh ℓmax (TTD)"
    else:
        req_fn = lambda ff: np.full(np.shape(ff), lam_req)
        lbl = f"requirement Φ/sinh ℓmax = {lam_req:.3g}"
    bc = _band(state, e, "lambda", req_fn, lbl, "Rule 1 (phase range vs loss)")
    return Analysis(rep, build, e.budget, e.two, bc, _summary(rep, e.budget), plotted=TEMPLATES["phase"]["plotted"],
                    readouts={"Λ": e.budget.value, "Λ_req": lam_req})


def _an_cell(state):
    v = state["values"]
    f, z0 = state["f"], state["z0"]
    e = evaluate_element(state)
    var = e.obj
    w = 2 * math.pi * f
    if v.get("phi") is None:
        if state["element"] != "cellmodel":
            raise ValueError("give the phase travel Φ (or use the cell model)")
        ph = np.unwrap(np.angle(e.traj))
        phi = abs(ph[-1] - ph[0])
    else:
        phi = math.radians(v["phi"])
    rep = T.single_element_cell(var, math.degrees(phi), z0, v.get("tmin"))
    rep.notes += e.notes
    cell = rep.overlays["improved_cell"]
    lam = var.budget().value
    c = var.sweep_c(6001)
    g_el = geo.z_to_gamma(var.z(c), z0)
    line2 = v.get("line2")
    rot_note = ""
    if line2 is None and state["element"] == "cellmodel":
        # orient the improved response like the given cell: align the worst-amplitude directions
        # (reproduces SI S18 E2 / Fig. S5: +168.59° here vs. the printed +168.56° for a 5.51° line)
        from scipy.optimize import minimize_scalar
        fz = lambda lc: abs(complex(cells.e2_cell_gamma(math.exp(lc), f, z0, l1=v["l1"], l2=v["l2"], r=v["rs"])))
        res = minimize_scalar(fz, bounds=(math.log(var.cmin), math.log(var.cmax)), method="bounded",
                              options={"xatol": 1e-12})
        g_min = complex(cells.e2_cell_gamma(math.exp(res.x), f, z0, l1=v["l1"], l2=v["l2"], r=v["rs"]))
        # the symmetric segment has its minimum at ϑ = π, i.e. on the negative real axis before rotation
        rot_un = math.degrees(np.angle(cell.response(np.array([complex(geo.z_to_gamma(
            var.r_total - 1j * 0.5 * (1 / (w * var.cmin) + 1 / (w * var.cmax)), z0))]))[0]))
        rot = (math.degrees(np.angle(g_min)) - rot_un) % 360
        line2 = (cell.line2_deg - rot / 2) % 180
    if line2 is not None:
        rot_note = (f"output line set to {line2:.2f}° (from {cell.line2_deg:.2f}°): response rotated by "
                    f"{cells.output_rotation_deg(cell.line2_deg, line2):+.2f}° (SI S18 E2)")
        rep.notes.append(rot_note)
    improved = cell.response(g_el, line2)
    ceil = rep.overlays["ceiling_rho"]

    step = state.get("step")          # tutorial (SI Procedure C, Figs. S2–S5): 1…4, None = all layers

    def build(pt):
        s = sc.base_scene(pt, TEMPLATES["cell"]["plotted"])
        show = {"cell": True, "cell_faint": False, "ceil": True, "ceil_faint": False, "improved": True}
        if step == 1:
            show = {"cell": True, "cell_faint": False, "ceil": False, "ceil_faint": False, "improved": False}
        elif step == 2:
            show = {"cell": False, "cell_faint": True, "ceil": True, "ceil_faint": False, "improved": False}
        elif step == 3:
            show = {"cell": True, "cell_faint": False, "ceil": False, "ceil_faint": True, "improved": False}
        elif step == 4:
            show = {"cell": False, "cell_faint": True, "ceil": False, "ceil_faint": True, "improved": True}
        has_cell = state["element"] == "cellmodel"
        if show["ceil"] or show["ceil_faint"]:
            sc.add_ring(s, ceil, "ceiling" if show["ceil"] else "faint_ceiling",
                        f"bound on minimum amplitude {ceil:.3f} (Rule 1)" if show["ceil"] else "",
                        tooltip=f"no passive cell keeps |t| above {ceil:.4f} over Φ = {math.degrees(phi):.2f}° "
                                f"(ring of price 2πΛ/Φ = {2*math.pi*lam/phi:.3g})", width=1.8 if show["ceil"] else 1.0)
        if has_cell and show["cell_faint"]:
            s.curves.append(sc.Curve(e.traj, "faint_traj", 1.2, None, sc.Z_TRAJ, "", True, "the cell of step 1"))
        if has_cell and show["cell"]:
            sc.add_trajectory(s, e.traj, "traj", "cell model", state.get("dlam", 5.0), lam_exact=lam)
            i = int(np.argmin(np.abs(e.traj)))
            if step not in (1,):
                s.markers.append(sc.Marker(e.traj[i], "traj", "^", True, 8, sc.Z_MARK,
                                           f"worst amplitude {abs(e.traj[i]):.3f} ({-20*math.log10(abs(e.traj[i])):.1f} dB)"))
        if show["improved"]:
            sc.add_trajectory(s, improved, "alt", "same varactor, symmetric horocycle", state.get("dlam", 5.0), lam_exact=lam)
            i = int(np.argmin(np.abs(improved)))
            s.markers.append(sc.Marker(improved[i], "alt", "^", True, 8, sc.Z_MARK,
                                       f"worst amplitude {abs(improved[i]):.4f} ({-20*math.log10(abs(improved[i])):.1f} dB)"))
        return s

    req_fn = None
    if v.get("tmin"):
        lr = phi / math.sinh(-math.log(v["tmin"]))      # Rule 1 at |t| ≥ tmin: Λ ≥ Φ/sinh ℓ
        req_fn = lambda ff: np.full(np.shape(ff), lr)
    bc = _band(state, e, "lambda", req_fn, "Φ / sinh ℓ for the required |t| (Rule 1 ceiling)", "Rule 1 ceiling")
    if bc is not None:
        bc.notes.append("The cell's phase travel Φ is held at its design value over the band; a real cell's Φ changes "
                        "with frequency — enter the worst-case Φ.")
    return Analysis(rep, build, var.budget(), None, bc, _summary(rep, var.budget()), plotted=TEMPLATES["cell"]["plotted"],
                    readouts={"Λ": lam, "Φ°": math.degrees(phi), "ceiling": ceil, "|t|min (symmetric)": cell.horocycle.t_min})


def _two_state_scene(state, e: ElementEval, plotted, extra=None):
    z0 = state["z0"]

    def build(pt):
        s = sc.base_scene(pt, plotted)
        if e.traj is not None:
            sc.add_trajectory(s, e.traj, "traj", e.traj_label, state.get("dlam", 5.0),
                              lam_exact=e.budget.value if e.budget and e.budget.kind == el.EXACT else None, tick_labels=False)
        if e.z_states is not None:
            g1, g2 = geo.z_to_gamma(e.z_states[0], z0), geo.z_to_gamma(e.z_states[-1], z0)
            s.markers.append(sc.Marker(complex(g1), "contrast", "o", True, 8, sc.Z_MARK, "state 1"))
            s.markers.append(sc.Marker(complex(g2), "spec", "s", True, 8, sc.Z_MARK, "state 2"))
            d = float(geo.distance(g1, g2))
            if math.isfinite(d) and d < 12:
                sc.add_hyperbolic_circle(s, complex(g1), d, "contrast", f"d = {d:.3g} about state 1", "dot", 1.2)
        if extra:
            extra(s)
        return s
    return build


def _two_state_common(state, function, **spec):
    e = evaluate_element(state)
    if e.two is None:
        raise ValueError("this element has no two states")
    rep = T.two_state(e.two.kappa2, function, **spec)
    rep.notes += e.notes
    an = Analysis(rep, _two_state_scene(state, e, TEMPLATES[state["template"]]["plotted"]), e.budget, e.two, None,
                  _summary(rep, None), plotted=TEMPLATES[state["template"]]["plotted"],
                  readouts={"d": e.two.d, "K": e.two.K, "κ": e.two.kappa, "r_c": e.two.rc})
    rd = _required_distance(function, spec)
    an.band = _band(state, e, "d", None if rd is None else (lambda ff: np.full(np.shape(ff), rd)),
                    f"required distance d = {rd:.3g}" if rd is not None else "requirement", rep.results[0].rule)
    return an


def _required_distance(function, spec):
    """Distance a two-state element must provide for the spec (inverse of each Rule 4/5 floor)."""
    if function == "bit" and spec.get("il_db"):
        ell = spec["il_db"] / NEPER_TO_DB
        return float(m.d_from_kappa(2 * math.sin(math.radians(spec["step_deg"]) / 2) / math.sinh(ell)))
    if function == "spst" and spec.get("il_off_db"):
        L1, L2 = 10 ** (spec["il_on_db"] / 10), 10 ** (spec["il_off_db"] / 10)
        return float(m.d_from_kappa(math.sqrt(R.spst_kappa2_required(L1, L2))))
    if function == "spst_ideal" and spec.get("il_on_db"):
        r = 10 ** (-spec["il_on_db"] / 20)
        return float(m.d_from_rc(r))
    if function == "filter":
        L1, L2 = 10 ** (spec["passband_db"] / 10), 10 ** (spec["stopband_db"] / 10)
        return float(m.d_from_kappa(math.sqrt(R.spst_kappa2_required(L1, L2))))
    if function == "spdt" and spec.get("il_db"):
        x = 1 - 10 ** (-spec["il_db"] / 10)       # 1 − η ≥ sech(d/2)
        return 2 * math.acosh(1 / x)
    if function in ("routing", "pattern", "polarization"):
        return R.routing_separation(spec["eta"], spec.get("c", 0.0))
    return None


def _an_bit(state):
    v = state["values"]
    return _two_state_common(state, "bit", step_deg=v["dphi"], il_db=v.get("il"))


def _an_spst(state):
    v = state["values"]
    if v.get("iloff") is None:
        return _two_state_common(state, "spst_ideal", il_on_db=v["ilon"])
    return _two_state_common(state, "spst", il_on_db=v["ilon"], il_off_db=v["iloff"])


def _an_spdt(state):
    return _two_state_common(state, "spdt", il_db=state["values"].get("il"))


def _an_filter(state):
    v = state["values"]
    return _two_state_common(state, "filter", passband_db=v["lp"], stopband_db=v["ls"])


def _an_pattern(state):
    v = state["values"]
    an = _two_state_common(state, "pattern", eta=v["eta"], c=v["c"])
    if v.get("lamb") is not None:
        an.report.results.append(R.steering_rule(v["eta"], c=v["c"], budget=v["lamb"]))
        an.summary = _summary(an.report, an.budget)
    return an


def _an_atten(state):
    v = state["values"]
    e = evaluate_element(state)
    rep = T.attenuator(e.budget, v["il1"], v["il2"])
    rep.notes += e.notes
    r1, r2 = float(m.r_from_db(v["il1"])), float(m.r_from_db(v["il2"]))

    def build(pt):
        s = sc.base_scene(pt, TEMPLATES["atten"]["plotted"])
        _finish_traj(s, e, state)
        sc.add_ring(s, r1, "spec", f"{v['il1']:g} dB")
        sc.add_ring(s, r2, "spec", f"{v['il2']:g} dB")
        s.curves.append(sc.Curve(np.array([r2, r1], dtype=complex), "alt", 2.4, None, sc.Z_TRAJ,
                                 "radial path (geodesic, attains the bound)"))
        return s
    lr = rep.results[0].required
    bc = _band(state, e, "lambda", lambda ff: np.full(np.shape(ff), lr), f"requirement ln[tanh(ℓ2/2)/tanh(ℓ1/2)] = {lr:.3g}",
               "Rule 6 (attenuator)")
    return Analysis(rep, build, e.budget, e.two, bc, _summary(rep, e.budget), plotted=TEMPLATES["atten"]["plotted"],
                    readouts={"Λ": e.budget.value, "Λ_req": rep.results[0].required})


def _an_vecmod(state):
    v = state["values"]
    rep = T.Report("Vector modulator", [R.vector_modulator_rule(v["rho"], v.get("lam1"), v.get("lam2"))])

    def build(pt):
        s = sc.base_scene(pt, TEMPLATES["vecmod"]["plotted"])
        sc.add_ring(s, v["rho"], "spec", f"target disk |t| ≤ {v['rho']:g}")
        return s
    return Analysis(rep, build, None, None, None, _summary(rep, None), plotted=TEMPLATES["vecmod"]["plotted"])


def _an_tuner(state):
    v = state["values"]
    z0 = state["z0"]
    rep = T.impedance_tuner(v["vswr"], v["ml"], v.get("m"), v.get("lam1"), v.get("lam2"))
    za = v["ra"] + 1j * v["xa"]
    lam = v["lamr"]
    zl = (v["rl"] + 1j * v["xl"]) if v.get("rl") is not None and v.get("xl") is not None else None
    eps0 = float(m.d_from_mismatch_loss_db(v["ml"]))
    if zl is not None:
        dist = R.z_distance(np.conj(zl), za)
        exact = v.get("reachmode", 0) == 1
        allowance = 0.0 if exact else eps0
        rep.results.append(R.Result("Rule 7a (reach): " + ("exact conjugate match" if exact else "within mismatch allowance"),
                                    max(0.0, dist - allowance), lam, "d",
                                    "d(Z_L*, Z_A) ≤ Λ + ε0; ε0 = 0 for exact matching   [Paper Rule 7a,b; triangle inequality]"))
        rep.notes.append(f"load Z_L = {zl:.4g} Ω: d(Z_L*, Z_A) = {dist:.3g}; "
                         f"allowed mismatch distance ε0 = {allowance:.3g}. Reach is a necessary condition (Rule 7).")

    def build(pt):
        s = sc.base_scene(pt, TEMPLATES["tuner"]["plotted"])
        rS = (v["vswr"] - 1) / (v["vswr"] + 1)
        sc.add_ring(s, rS, "spec", f"loads to cover: VSWR {v['vswr']:g} (hyperbolic radius ln S = {math.log(v['vswr']):.3g})")
        ga = complex(geo.z_to_gamma(za, z0))
        sc.add_hyperbolic_circle(s, ga, lam, "reach", f"reach of the tuner: d ≤ Λ = {lam:g} about Z_A")
        s.markers.append(sc.Marker(ga, "reach", "o", True, 8, sc.Z_MARK, f"presented Z_A = {za:.4g} Ω"))
        sc.add_hyperbolic_circle(s, 0j, eps0, "contrast", f"one tolerance disk: {v['ml']:g} dB (ε = {eps0:.3g})", "dot", 1.2)
        if zl is not None:
            gl = complex(geo.z_to_gamma(np.conj(zl), z0))
            s.markers.append(sc.Marker(gl, "spec", "s", True, 8, sc.Z_MARK, f"load conjugate Z_L* = {np.conj(zl):.4g} Ω"))
        return s
    return Analysis(rep, build, None, None, None, _summary(rep, None), plotted=TEMPLATES["tuner"]["plotted"],
                    readouts={"states (bound)": rep.results[0].extra["bound_real"]})


def _an_element(state):
    e = evaluate_element(state)
    res = []
    rep = T.Report("Element budget", res)
    rep.notes += e.notes
    ro = {}
    if e.budget is not None:
        ro["Λ"] = e.budget.value
        rep.notes.insert(0, f"path budget Λ = {e.budget.value:.5g} ({e.budget.kind}; {e.budget.source})")
    if e.two is not None:
        ro.update({"d": e.two.d, "K": e.two.K, "κ": e.two.kappa, "κ²": e.two.kappa2, "r_c": e.two.rc})
        rep.notes.append(f"end states: d = {e.two.d:.5g}, K = e^d = {e.two.K:.5g} (CQF), κ = {e.two.kappa:.5g}, "
                         f"r_c = {e.two.rc:.6g}, mutual mismatch {e.two.mismatch_loss_db:.4g} dB")
    an = Analysis(rep, _two_state_scene(state, e, TEMPLATES["element"]["plotted"]), e.budget, e.two, None,
                  "Element summary (no specification)", plotted=TEMPLATES["element"]["plotted"], readouts=ro)
    an.band = _band(state, e, "lambda") if e.budget_vs_f is not None else _band(state, e, "d")
    return an


def multiport_targets(preset):
    """Two lossless target states S0, S1 (unitary) for the presets of the multiport template."""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    z2 = np.zeros((2, 2), dtype=complex)

    def matrix(t):
        return np.block([[z2, t], [t.T, z2]])         # reciprocal 2×2 switch matrix, SI S15.3
    if preset == 0:
        return matrix(np.eye(2, dtype=complex)), matrix(sx), "bar ↔ in-phase cross"
    if preset == 1:
        return matrix(np.eye(2, dtype=complex)), matrix(1j * sx), "bar ↔ quadrature cross"
    s0 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=complex)   # 1→2, port 3 reflective
    s1 = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=complex)   # 1→3, port 2 reflective
    return s0, s1, "SPDT input → port 2 ↔ input → port 3"


def _an_multiport(state):
    v = state["values"]
    e = evaluate_element(state)
    if e.two is None:
        raise ValueError("this element has no two states")
    s0, s1, name = multiport_targets(int(v["preset"]))
    ell = v["il"] / NEPER_TO_DB
    theta = mx.principal_eigenphase_max(s0, s1)
    d_req = mx.endpoint_distance_unitary(s0, s1, ell)              # Paper Rule 9a, SI S15.2
    rank = R.rank_rule(s0, s1, int(v["ports"]))                    # Paper Rule 9b, SI S15.3
    rank.rule = "Rule 9b (rank test)"
    dist = R.Result("Rule 9a (endpoint distance)", d_req, e.two.d, "d",
                    "d = 2 asinh[sin(Θ/2)/sinh ℓ], Θ = max |Arg λ(U0†U1)|   [Paper Rule 9a, SI S15.2]")
    rep = T.Report("Multiport", [rank, dist])
    rep.notes.append(f"targets: {name}, equal loss {v['il']:g} dB in every state; largest principal eigenphase "
                     f"Θ = {math.degrees(theta):.1f}°; required tuner distance {d_req:.4g}")
    rep.notes.append("toggling N independent identical switches moves the tuner by the single-switch distance "
                     "(d = max_k d_k, Paper §IV), so adding switches adds ports for the rank test but not distance")
    rep.notes += e.notes
    an = Analysis(rep, _two_state_scene(state, e, TEMPLATES["multiport"]["plotted"]), e.budget, e.two, None,
                  _summary(rep, None), plotted=TEMPLATES["multiport"]["plotted"],
                  readouts={"d (element)": e.two.d, "d required": d_req, "rank ΔS": rank.required, "Θ (deg)": math.degrees(theta)})
    an.band = _band(state, e, "d", lambda ff: np.full(np.shape(ff), d_req), f"required distance d = {d_req:.3g}",
                    "Rule 9a (endpoint distance)")
    return an


def _an_filter_poles_note(an, state):
    p = state["values"].get("poles")
    if p and an.report:
        an.report.notes.append(f"{int(p)} tuned resonators driven together count as one element (Paper §IV): the "
                               "requirement above is the same for any number of poles; poles tuned independently "
                               "combine by maximum distance, so more poles do not relax it either")
    return an


ANALYZERS = {"phase": _an_phase, "cell": _an_cell, "bit": _an_bit, "spst": _an_spst, "spdt": _an_spdt,
              "filter": lambda st: _an_filter_poles_note(_an_filter(st), st), "atten": _an_atten,
              "vecmod": _an_vecmod, "tuner": _an_tuner, "pattern": _an_pattern, "element": _an_element,
              "multiport": _an_multiport}


def _pct(u):
    return "< 1 %" if u < 0.01 else f"{100*u:.0f} %"


def _summary(rep: T.Report, budget):
    """Summary: verdict, deciding rule, utilization or the floor."""
    v = rep.verdict
    d = rep.deciding
    if d is None:
        # no comparison possible: state the floor/requirement itself
        for r in rep.results:
            if "t_min" in r.extra:
                return (f"Best symmetric cell keeps |t| ≥ {r.extra['t_min']:.3f}; no passive cell can hold more than "
                        f"{r.extra['ceiling']:.3f} over this phase travel.")
            if r.unit == "dB":
                return f"{r.rule}: at least {r.required:.3g} dB with this element (any passive circuit)."
            if r.unit in ("Λ", "Λ1Λ2", "d", "κ²", "states"):
                return f"{r.rule}: requires {r.unit} ≥ {r.required:.4g}."
        return "Requirements computed (no element budget to compare)."
    if v == R.EXCLUDED:
        return f"Excluded: {d.rule} fails — no passive topology can meet it with this element model."
    if v == R.INCONCLUSIVE:
        return f"Not decided: {d.rule} exceeds a lower estimate of the budget; an upper bound is needed."
    u = d.utilization
    return f"Not excluded — the tightest rule is {d.rule}" + (f", using {_pct(u)} of the budget." if u else ".")


def tutorial_line2():
    """Output line that rotates the improved E2 cell by +168.56° as in SI S18 E2 / Fig. S5.

    The SI quotes "a 5.51° line, which rotates the response by +168.56°"; with the exact first
    line (89.7926°) that is a 5.5126° line (prints 5.51°)."""
    w = 2 * math.pi * 2.4e9
    var = el.Varactor(2.5, 0.47e-12, 2.35e-12, 2.4e9)
    g = cells.e2_cell_gamma(var.sweep_c(20001))
    ph = np.unwrap(np.angle(g))
    cell = cells.improved_horocycle_cell(2.5, -1 / (w * var.cmin), -1 / (w * var.cmax), 377.0, abs(ph[-1] - ph[0]))
    return cell.line2_deg - 168.56 / 2
