"""Band check: the per-frequency necessary conditions over an operating band (Qt-free).

Paper §X / SI S20: "the rules apply at each frequency, and the worst frequency decides".
Each frequency is judged on its own.  A pass therefore means *not excluded at that frequency*
(some passive network could exist there); it does NOT show that one fixed network meets the
specification at all band frequencies at once — that needs a bandwidth (Bode–Fano type) bound
that the paper does not derive.  Results are only reported inside the band and inside the
element model's stated validity range; nothing is extrapolated beyond imported data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

OK, EXCLUDED, UNDECIDED, NOT_JUDGED = "ok", "excluded", "undecided", "not judged"

CAVEAT = ("Each frequency is checked on its own (necessary conditions, Paper §X). Passing means no passive "
          "network is excluded at that frequency — it does not show that one fixed network works across the whole "
          "band; that also needs a bandwidth limit (Bode–Fano type), which the paper does not derive.")


@dataclass
class Interval:
    f1: float
    f2: float
    status: str


@dataclass
class BandResult:
    band: tuple                         # (f_lo, f_hi) Hz, the operating band checked
    f: np.ndarray                       # frequencies judged (inside band and validity)
    resource: np.ndarray
    requirement: Optional[np.ndarray]
    status: np.ndarray                  # per frequency
    kind: str                           # exact / upper / lower / estimate
    ylabel: str
    req_label: str = "requirement"
    f_plot: np.ndarray = None           # wider context for the plot
    res_plot: np.ndarray = None
    req_plot: Optional[np.ndarray] = None
    intervals: List[Interval] = field(default_factory=list)
    worst: Optional[dict] = None        # {'f':…, 'u': requirement/resource, 'margin':…}
    notes: List[str] = field(default_factory=list)
    discrete: bool = False              # data samples rather than a model curve
    valid: tuple = (None, None)
    rule: str = ""                      # which rule this band check evaluates
    other_failures: List[str] = field(default_factory=list)   # frequency-independent rules that fail
    device: Optional[dict] = None       # measured device series {'f','lam','label'}

    @property
    def has_requirement(self):
        return self.requirement is not None and np.all(np.isfinite(self.requirement))

    @property
    def covers_band(self):
        return (not self.discrete and len(self.f) > 0 and self.f[0] <= self.band[0] * (1 + 1e-9)
                and self.f[-1] >= self.band[1] * (1 - 1e-9))

    def headline(self):
        """One sentence; names a frequency-independent failure first."""
        h = self._headline()
        h = h[:1].upper() + h[1:]
        if self.other_failures:
            return f"Excluded at every frequency: {self.other_failures[0]} fails, whatever the frequency."
        return h

    def _headline(self):
        lo, hi = self.band
        rng = f"{fmt_f(lo)}–{fmt_f(hi)}"
        if len(self.f) == 0:
            return f"No frequency of {rng} could be judged (outside the data or the model's validity range)."
        if not self.has_requirement:
            scope = f"at {len(self.f)} sampled frequencies" if self.discrete else f"over {fmt_f(self.f[0])}–{fmt_f(self.f[-1])}"
            return f"Element resource {scope} shown; enter a specification to check it."
        st = set(self.status)
        what = f"{self.rule}: " if self.rule else ""
        if self.discrete:
            words = {OK: "not excluded", EXCLUDED: "excluded", UNDECIDED: "not decided"}
            counts = ", ".join(f"{np.count_nonzero(self.status == key)} {words[key]}" for key in words if key in st)
            return (f"{what}{counts} at {len(self.f)} sampled frequencies in {rng}. "
                    "All other frequencies are not judged.")
        if not self.covers_band:
            rng = f"{fmt_f(self.f[0])}–{fmt_f(self.f[-1])} (the rest of the requested band is not judged)"
        if st == {OK}:
            w = self.worst
            tail = f" (tightest at {fmt_f(w['f'])}: uses {100*w['u']:.0f} % of the resource)" if w else ""
            return f"{what}not excluded at any frequency of {rng}{tail}."
        if st == {EXCLUDED}:
            return f"{what}excluded at every frequency of {rng} for this element model in any passive topology."
        if st == {UNDECIDED}:
            return f"{what}not decided anywhere in {rng}: the data give only a lower estimate below the requirement."
        parts = []
        for iv in self.intervals:
            word = {OK: "not excluded", EXCLUDED: "excluded", UNDECIDED: "not decided"}[iv.status]
            parts.append(f"{word} {fmt_f(iv.f1)}–{fmt_f(iv.f2)}")
        return f"{what}" + "; ".join(parts) + "."


def fmt_f(f):
    if f >= 1e12:
        return f"{f/1e12:.4g} THz"
    if f >= 1e9:
        return f"{f/1e9:.4g} GHz"
    if f >= 1e6:
        return f"{f/1e6:.4g} MHz"
    return f"{f/1e3:.4g} kHz"


def _status(margin, kind):
    if kind in ("lower", "estimate"):
        return np.where(margin >= 0, OK, UNDECIDED)       # a lower estimate can never exclude (SI S6.7)
    return np.where(margin >= 0, OK, EXCLUDED)


def _intervals(f, margin, status, discrete):
    """Contiguous runs of equal status; boundaries interpolated in log f (model curves only)."""
    out = []
    if len(f) == 0:
        return out
    if discrete:
        return [Interval(float(x), float(x), str(s)) for x, s in zip(f, status)]
    start = f[0]
    for i in range(1, len(f)):
        if status[i] != status[i - 1]:
            if discrete:
                edge = math.sqrt(f[i - 1] * f[i])
            else:
                a, b = margin[i - 1], margin[i]
                t = a / (a - b) if a != b else 0.5
                edge = math.exp(math.log(f[i - 1]) + t * (math.log(f[i]) - math.log(f[i - 1])))
            out.append(Interval(start, edge, str(status[i - 1])))
            start = edge
    out.append(Interval(start, f[-1], str(status[-1])))
    return out


def check(band, resource_fn: Callable, requirement_fn: Optional[Callable], kind, ylabel, req_label="requirement",
          f_samples=None, valid=(None, None), npts=600) -> BandResult:
    """Evaluate resource(f) and requirement(f) over the band and classify each frequency.

    ``f_samples``: frequencies of imported data — only those are judged (interpolation of the
    data is not used for verdicts; nothing beyond the data range).
    ``valid``: optional (f_min, f_max) of the element model; outside it nothing is judged.
    """
    lo, hi = float(band[0]), float(band[1])
    vlo, vhi = valid
    notes = []
    if f_samples is not None:
        fs = np.sort(np.asarray(f_samples, dtype=float))
        f = fs[(fs >= lo * (1 - 1e-9)) & (fs <= hi * (1 + 1e-9))]
        if lo < fs[0] * (1 - 1e-9) or hi > fs[-1] * (1 + 1e-9):
            notes.append(f"The band reaches outside the data ({fmt_f(fs[0])}–{fmt_f(fs[-1])}); those frequencies are "
                         "not judged (no extrapolation).")
        f_plot = fs
        discrete = True
    else:
        f = np.geomspace(lo, hi, npts)
        f_plot = np.geomspace(lo / 3, hi * 3, npts)
        discrete = False
    for lim, cmp, word in ((vlo, np.greater_equal, "below"), (vhi, np.less_equal, "above")):
        if lim:
            keep = cmp(f, lim)
            if not keep.all():
                notes.append(f"Frequencies {word} {fmt_f(lim)} are outside the element model's validity and are not judged.")
            f = f[keep]
            f_plot = f_plot[cmp(f_plot, lim)]
    res = np.asarray(resource_fn(f), dtype=float) if len(f) else np.array([])
    res_plot = np.asarray(resource_fn(f_plot), dtype=float) if len(f_plot) else np.array([])
    req = req_plot = None
    status = np.array([NOT_JUDGED] * len(f))
    worst = None
    intervals = []
    if requirement_fn is not None:
        req = np.asarray(requirement_fn(f), dtype=float) if len(f) else np.array([])
        req_plot = np.asarray(requirement_fn(f_plot), dtype=float) if len(f_plot) else np.array([])
        if len(f):
            margin = res - req
            status = _status(margin, kind)
            intervals = _intervals(f, margin, status, discrete)
            with np.errstate(divide="ignore", invalid="ignore"):
                u = np.where(res > 0, req / res, np.inf)
            i = int(np.argmax(u))
            worst = {"f": float(f[i]), "u": float(u[i]), "margin": float(margin[i])}
    return BandResult((lo, hi), f, res, req, status, kind, ylabel, req_label, f_plot, res_plot, req_plot, intervals,
                      worst, notes, discrete, valid)
