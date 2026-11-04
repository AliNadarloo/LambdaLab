"""Λ-chart rulers (SI Table S1, Note S17.2; Paper §VI, Fig. 2c).

Left rulers are linear in the radius r ∈ [0, 1] and have the length of the chart radius.
Right rulers are linear in the two-state distance d ∈ [0, D_MAX] (12 on the printed sheet).
Positions are returned as fractions u ∈ [0, 1] of the ruler length.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from . import metrics as m

D_MAX = 12.0  # SI S17.2: "from 0 to 12 on the printed sheet"


class PlottedQuantity(Enum):
    """What the plotted complex number means."""

    MATCH = "reflection (match)"   # S11-type: VSWR and RL apply; IL, Λ360 do not
    OUTPUT = "output response"     # S21 or metasurface-cell reflection: IL, Λ360 apply; VSWR does not


@dataclass(frozen=True)
class Ruler:
    key: str
    label: str
    side: str                 # "left" (radius) or "right" (distance)
    major: tuple = ()
    minor: tuple = ()
    applies_to: tuple = field(default=(PlottedQuantity.MATCH, PlottedQuantity.OUTPUT))

    def position(self, value):
        """Fraction of ruler length for a reading (Table S1 formulas)."""
        return position(self.key, value)

    def value(self, u):
        """Reading at fraction u of ruler length (inverse of :meth:`position`)."""
        return value_at(self.key, u)

    def applies(self, quantity: PlottedQuantity) -> bool:
        return quantity in self.applies_to


def position(key, v):
    """Ruler position u of reading v.  SI Table S1."""
    v = np.asarray(v, dtype=float)
    if key == "vswr":
        return m.r_from_vswr(v)                      # r = (S−1)/(S+1)
    if key in ("loss", "rl", "il"):
        return m.r_from_db(v)                        # r = 10^{−dB/20}
    if key == "l360":
        return m.rho_from_lambda360(v)               # Λ360 = 4πr/(1−r²)
    if key == "d0":
        return np.tanh(v / 2)                        # d(0,γ) = 2 atanh r
    if key == "d":
        return v / D_MAX
    if key == "K":
        return np.log(v) / D_MAX                     # K = e^d
    if key == "kappa":
        return m.d_from_kappa(v) / D_MAX             # κ = 2 sinh(d/2)
    if key == "rc":
        return m.d_from_rc(v) / D_MAX                # r_c = tanh(d/2)
    if key == "ml":
        return m.d_from_mismatch_loss_db(v) / D_MAX  # ML = 20 log10 cosh(d/2)
    raise KeyError(key)


def value_at(key, u):
    """Reading at ruler fraction u.  Inverse of Table S1 formulas."""
    u = np.asarray(u, dtype=float)
    if key == "vswr":
        return m.vswr_from_r(u)
    if key in ("loss", "rl", "il"):
        return m.db_from_r(u)
    if key == "l360":
        return m.lambda360(u)
    if key == "d0":
        return 2 * np.arctanh(u)
    d = u * D_MAX
    if key == "d":
        return d
    if key == "K":
        return m.K_from_d(d)
    if key == "kappa":
        return m.kappa_from_d(d)
    if key == "rc":
        return m.rc_from_d(d)
    if key == "ml":
        return m.mutual_mismatch_loss_db(d)
    raise KeyError(key)


_M, _O = PlottedQuantity.MATCH, PlottedQuantity.OUTPUT

# Paper order (Fig. 2c, Table S1). The loss row is shared: "RL (dB)" for a match reading,
# "IL (dB)" for an output reading; both are −20 log10 r.
LEFT_RULERS = (
    Ruler("vswr", "VSWR", "left", (1, 1.5, 2, 3, 5, 10, 20), (1.2, 4, 7, 15), (_M,)),
    Ruler("loss", "RL, IL (dB)", "left", (20, 10, 6, 3, 2, 1), (15, 8, 4, 1.5, 0.5), (_M, _O)),
    Ruler("l360", "Λ360", "left", (1, 2, 5, 10, 20, 50, 100), (30, 40, 60, 70, 80, 90), (_O,)),
    Ruler("d0", "d(0,γ)", "left", (0.5, 1, 2, 3, 4), (1.5, 2.5, 3.5), (_M, _O)),
)

RIGHT_RULERS = (
    Ruler("d", "d", "right", (0, 2, 4, 6, 8, 10, 12), (1, 3, 5, 7, 9, 11)),
    Ruler("K", "CQF K", "right", (1, 10, 1e2, 1e3, 1e4, 1e5)),
    Ruler("kappa", "κ", "right", (1, 2, 5, 10, 20, 50, 100, 300)),
    Ruler("rc", "contrast r_c", "right", (0.5, 0.9, 0.99, 0.999, 0.9999)),
    Ruler("ml", "mismatch loss (dB)", "right", (1, 3, 6, 10, 20, 30, 40)),
)

_BY_KEY = {r.key: r for r in LEFT_RULERS + RIGHT_RULERS}


def ruler(key) -> Ruler:
    return _BY_KEY[key]


def left_label(key, quantity: PlottedQuantity) -> str:
    """Row label; the shared loss row reads RL for a match and IL for an output."""
    if key == "loss":
        return "RL (dB)" if quantity is PlottedQuantity.MATCH else "IL (dB)"
    return _BY_KEY[key].label


def applicable(quantity: PlottedQuantity):
    """Keys of left rulers that apply to the plotted quantity."""
    return [r.key for r in LEFT_RULERS if r.applies(quantity)]


def left_layout(quantity: PlottedQuantity):
    """Row order top→bottom: non-applicable rows first (greyed), then applicable rows in paper
    order, d(0,γ) last.  A reading line starts at the bottom row and therefore never crosses a
    non-applicable ruler.  For an output this is the paper order of Fig. S3."""
    na = [r.key for r in LEFT_RULERS if not r.applies(quantity)]
    ap = [r.key for r in LEFT_RULERS if r.applies(quantity)]
    return na + ap


def reading_line_extent(keys_read, quantity: PlottedQuantity):
    """Rows crossed by a divider line that reads ``keys_read``: from the bottom row up to the
    highest of the rulers read.  Raises if it would cross (or read) a non-applicable ruler."""
    order = left_layout(quantity)
    for k in keys_read:
        if not _BY_KEY[k].applies(quantity):
            raise ValueError(f"ruler {k!r} does not apply to a {quantity.value}")
    top = min(order.index(k) for k in keys_read)
    crossed = order[top:]
    bad = [k for k in crossed if not _BY_KEY[k].applies(quantity)]
    if bad:  # cannot happen with left_layout, kept as a guard
        raise ValueError(f"reading line would cross non-applicable ruler(s): {bad}")
    return crossed
