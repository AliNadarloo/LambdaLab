"""Measured device data checked against the element: Theorem 1, Λ_F ≤ Λ_Γ (Paper eq. (7))."""

from __future__ import annotations

import math

import numpy as np

from .. import scene as sc
from ..core import elements as el, geometry as geo
from ..core.geometry import NEPER_TO_DB
from ..core.rules import Result


def device_coef(sw, state):
    c = state.get("dcoef")
    if c is not None:
        return tuple(c)
    return (1, 0) if sw.nports >= 2 else (0, 0)


def device_series(sw, coef, fi):
    """Measured device response t(q) at one frequency, in bias order, and its readings.

    Trajectory length = Σ d(t_k, t_k+1), a LOWER estimate of the delivered length (SI S6.7);
    phase travel = total variation of the unwrapped phase; loss ℓ = −ln|t| (Paper §V)."""
    t = sw.coefficient(coef[0], coef[1], fi)
    if np.any(np.abs(t) >= 1):
        raise ValueError("the measured device response reaches |t| ≥ 1 (not strictly passive); check the data")
    lam = geo.geodesic_polygon_length(t)
    ph = np.unwrap(np.angle(t))
    phi = float(np.sum(np.abs(np.diff(ph))))
    ell = -np.log(np.abs(t))
    return t, lam, phi, float(ell.max()), float(ell.min())


def _device_overlay(state, an):
    """Measured device data checked against the element: Theorem 1, Λ_F ≤ Λ_Γ (Paper eq. (7))."""
    sw = state["device"].at_reference(state["z0"])
    f = state["f"]
    fi = int(np.argmin(np.abs(sw.f - f)))
    if abs(sw.f[fi] - f) > 1e-9 * f:
        an.warnings.append(f"the device data has no sample at {f/1e9:g} GHz (nearest {sw.f[fi]/1e9:g} GHz); "
                           "device and element lengths are not compared across different frequencies")
        return
    coef = device_coef(sw, state)
    t, lam_f, phi, lmax, lmin = device_series(sw, coef, fi)
    name = f"measured device S{coef[0]+1}{coef[1]+1}"
    rep = an.report
    an.device = {"name": name, "f": float(sw.f[fi]), "lam": lam_f, "phi_deg": math.degrees(phi),
                 "il_max": NEPER_TO_DB * lmax, "il_min": NEPER_TO_DB * lmin, "states": len(sw.states)}
    rep.notes.insert(0, f"{name} at {sw.f[fi]/1e9:g} GHz, {len(sw.states)} bias states: phase travel "
                        f"{math.degrees(phi):.1f}°, loss {NEPER_TO_DB*lmin:.2f}–{NEPER_TO_DB*lmax:.2f} dB, length ≥ "
                        f"{lam_f:.3g} (sum of state distances: a lower estimate)")
    if an.budget is not None:
        r = Result("Theorem 1 on the measured device: device length ≤ element budget", lam_f, an.budget.value, "Λ",
                   "Λ_F ≤ Λ_Γ   [Paper eq. (7)]", budget_kind=an.budget.kind)
        rep.results.append(r)
        if r.passed is False and an.budget.kind in (el.EXACT, el.UPPER):
            rep.notes.insert(1, "the measured device moves farther than this element model allows: the model "
                                "under-states the element (or the data are noisy or not passive)")
        elif an.budget.value > 0:
            rep.notes.insert(1, f"the measured device uses at least {100*lam_f/an.budget.value:.0f} % of the element "
                                "budget at this frequency (utilization, Paper §IX)")
    else:
        rep.notes.insert(1, f"with no element model, the element budget is at least the device length, Λ ≥ {lam_f:.3g} "
                            "(Theorem 1)")
    an.readouts["Λ device (≥)"] = lam_f
    an.readouts["Φ device (°)"] = math.degrees(phi)
    build0 = an.build_scene

    def build(pt):
        s = build0(pt)
        s.curves.append(sc.Curve(t, "device", 1.8, None, sc.Z_TRAJ, f"{name} (bias order)", True,
                                 f"{name}: length ≥ {lam_f:.4g}, Φ = {math.degrees(phi):.1f}°"))
        for k, tk in enumerate(t):
            end = k in (0, len(t) - 1)
            s.markers.append(sc.Marker(tk, "device", "s" if k == len(t) - 1 else "o", end, 6 if end else 4, sc.Z_MARK,
                                       f"bias {sw.bias[k]:g}: |t| = {abs(tk):.3f}, ∠ {math.degrees(np.angle(tk)):.1f}°"))
        return s
    an.build_scene = build
    if an.band is not None and an.band.ylabel.startswith("path"):
        lo, hi = an.band.band
        idx = np.where((sw.f >= lo * (1 - 1e-9)) & (sw.f <= hi * (1 + 1e-9)))[0]
        lam_d = []
        for i in idx:
            try:
                lam_d.append(device_series(sw, coef, int(i))[1])
            except ValueError:
                lam_d.append(np.nan)
        an.band.device = {"f": sw.f[idx], "lam": np.array(lam_d), "label": f"{name}: length (lower estimate)"}
