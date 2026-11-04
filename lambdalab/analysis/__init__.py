"""Application layer (Qt-free).

A *state* is a plain dict — template, element, field values in SI units, design frequency, band —
saved verbatim in project files. :func:`analyze` turns it into an :class:`Analysis`.
"""

from __future__ import annotations

import math

from .. import scene as sc
from .devices import ANALYZERS, multiport_targets, tutorial_line2, _summary
from .element import ElementEval, evaluate_element
from .measured import _device_overlay, device_coef, device_series
from .result import Analysis
from .spec import (CONTINUOUS, ELEMENTS, EXAMPLES, TEMPLATES, TWO_STATE, UNITS, Field, apply_example, default_state,
                   operating_band)


def _validate(state):
    errs = []
    t = TEMPLATES[state["template"]]
    for f_ in t["fields"]:
        e = f_.validate(state["values"].get(f_.key, f_.default))
        if e:
            errs.append(e)
    ek = state.get("element")
    if ek and ek in ELEMENTS:
        for f_ in ELEMENTS[ek]["fields"]:
            e = f_.validate(state["values"].get(f_.key))
            if e:
                errs.append(e)
    v = state["values"]
    for key, name in (("f", "frequency"), ("z0", "reference impedance Z0"), ("dlam", "budget tick spacing ΔΛ")):
        x = state.get(key)
        if x is None:
            errs.append(f"{name} is required")
        elif not isinstance(x, (int, float)) or not math.isfinite(x):
            errs.append(f"{name}: not a number")
        elif x <= 0:
            errs.append(f"{name} must be > 0")
    for key, name in (("band", "operating band"), ("valid", "model validity")):
        pair = state.get(key)
        if pair is not None and (len(pair) != 2 or any(x is not None and
                (not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0) for x in pair)):
            errs.append(f"{name}: not a number or positive frequency pair")
    if errs:
        return errs
    if ek in ("varactor", "cellmodel", "constq") and v.get("cmax") is not None and v.get("cmin") is not None \
            and v["cmax"] <= v["cmin"]:
        errs.append("n = C max / C min must be > 1: make C max larger than C min")
    if ek == "dielectric" and v.get("emax", 0) <= v.get("emin", 0):
        errs.append("εr max must be larger than εr min")
    b = state.get("band")
    if b and (b[0] is not None or b[1] is not None):
        if b[0] is None or b[1] is None or not 0 < b[0] < b[1]:
            errs.append("operating band: give both edges, with 'from' > 0 and below 'to'")
    vl, vh = (state.get("valid") or [None, None])
    if vl is not None and vh is not None and not vl < vh:
        errs.append("model validity: 'from' must be below 'to'")
    if (vl is not None and state["f"] < vl) or (vh is not None and state["f"] > vh):
        errs.append("design frequency is outside the element model's validity range; no verdict can be given")
    return errs


def analyze(state) -> Analysis:
    errs = _validate(state)
    tk = state["template"]
    tdef = TEMPLATES[tk]
    plotted = tdef["plotted"]
    if errs:
        return Analysis(None, lambda pt: sc.base_scene(pt, plotted), errors=errs, plotted=plotted)
    try:
        for key in ("data", "device"):
            if state.get(key) is not None:
                state[key].require_passive()
        an = ANALYZERS[tk](state)
        if state.get("device") is not None:
            _device_overlay(state, an)
            if an.report and an.report.results:
                an.summary = _summary(an.report, an.budget)
        if an.band is not None and an.report is not None:
            # rules that do not depend on frequency and fail exclude the whole band
            an.band.other_failures = [r.rule for r in an.report.results
                                      if r.unit in ("ports", "elements", "states") and r.passed is False]
        return an
    except (ValueError, ZeroDivisionError, OverflowError, KeyError, TypeError) as exc:
        return Analysis(None, lambda pt: sc.base_scene(pt, plotted), errors=[str(exc)], plotted=plotted)
