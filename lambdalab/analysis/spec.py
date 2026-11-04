"""Inputs of the application: units, fields, element models, device templates, examples."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


UNITS = {
    "freq": [("GHz", 1e9), ("MHz", 1e6), ("THz", 1e12), ("kHz", 1e3), ("Hz", 1.0)],
    "cap": [("pF", 1e-12), ("fF", 1e-15), ("nF", 1e-9)],
    "ind": [("nH", 1e-9), ("pH", 1e-12), ("µH", 1e-6)],
    "res": [("Ω", 1.0), ("kΩ", 1e3)],
    "db": [("dB", 1.0)],
    "deg": [("°", 1.0)],
    "time": [("ps", 1e-12), ("ns", 1e-9)],
    "none": [("", 1.0)],
}


@dataclass
class Field:
    key: str
    label: str
    default: float
    unit: str = "none"          # unit family
    lo: Optional[float] = None  # SI, exclusive lower bound
    hi: Optional[float] = None
    help: str = ""
    integer: bool = False
    optional: bool = False      # may be left empty (None)
    choices: Optional[list] = None   # if given, the value is an index into this list

    def validate(self, v):
        if v is None:
            if self.optional:
                return None
            return f"{self.label} is required"
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            return f"{self.label}: not a number"
        if self.integer and int(v) != v:
            return f"{self.label} must be an integer"
        if self.choices is not None:
            return None if 0 <= int(v) < len(self.choices) else f"choose a {self.label.lower()}"
        if self.lo is not None and not v > self.lo:
            return f"{self.label} must be > {self._fmt(self.lo)}"
        if self.hi is not None and not v < self.hi:
            return f"{self.label} must be < {self._fmt(self.hi)}"
        return None

    def _fmt(self, v):
        u, s = UNITS[self.unit][0]
        return f"{v / s:g} {u}".strip()


ELEMENTS = {
    "varactor": dict(
        name="Varactor / MEMS capacitor (constant Rs)",
        fields=[Field("rs", "Rs", 1.0, "res", 0, help="series resistance: Z = Rs − j/(ωC)"),
                Field("cmin", "C min", 0.45e-12, "cap", 0), Field("cmax", "C max", 2.72e-12, "cap", 0,
                help="n = Cmax/Cmin must be > 1"),
                Field("rp", "Rp (fixed loss)", 0.0, "res", -1e-30, optional=True,
                      help="SI S6.4: absorbing a fixed loss gives a tighter, valid budget")],
        source="Paper Table I, SI eq. (S6.1)"),
    "cellmodel": dict(
        name="Varactor cell model  L1 ∥ (L2 + C + R)",
        fields=[Field("l1", "L1", 2.5e-9, "ind", 0), Field("l2", "L2", 0.7e-9, "ind", -1e-30),
                Field("rs", "R (varactor)", 2.5, "res", 0), Field("cmin", "C min", 0.47e-12, "cap", 0),
                Field("cmax", "C max", 2.35e-12, "cap", 0)],
        source="SI eq. (S18.1)"),
    "constq": dict(
        name="Constant-Q capacitor (ferroelectric, LC)",
        fields=[Field("q", "Q at f", 50.0, "none", 0, help="quality factor at the design frequency"), Field("cmin", "C min", 1e-12, "cap", 0),
                Field("cmax", "C max", 2e-12, "cap", 0),
                Field("alpha", "α (loss vs f)", 0.0, "none", -5.0001, 5.0001,
                      help="Q(f) = Q·(f0/f)^α around the design frequency f0. α = 0 keeps Q fixed, which over a wide "
                           "band is rarely true; α = 1 means tanδ ∝ f. Paper §IV: a constant-Q budget follows Q(f).")],
        source="Paper Table I, SI eq. (S6.2)"),
    "dielectric": dict(
        name="Tunable dielectric (constant tanδ)",
        fields=[Field("emin", "εr min", 2.5, "none", 0), Field("emax", "εr max", 3.29, "none", 0),
                Field("tand", "tanδ at f", 0.0143, "none", 0),
                Field("alpha", "α (loss vs f)", 0.0, "none", -5.0001, 5.0001,
                      help="tanδ(f) = tanδ·(f/f0)^α around the design frequency f0; α = 0 keeps tanδ fixed.")],
        source="Paper eq. (14)"),
    "switch": dict(
        name="Switch (PIN, FET, MEMS, phase-change)",
        fields=[Field("ron", "R on", 1.0, "res", 0), Field("roff", "R off", 1.0, "res", 0,
                help="series resistance of the off state; = R on if only R on and C off are known (SI S6.3)"),
                Field("coff", "C off", 31.8e-15, "cap", 0)],
        source="Paper Table I, SI eq. (S6.4)"),
    "twostate": dict(
        name="Two measured states (Z1, Z2)",
        fields=[Field("r1", "R1", 3.66, "res", 0), Field("x1", "X1", -49.89, "res"),
                Field("r2", "R2", 2.65, "res", 0), Field("x2", "X2", -101.63, "res")],
        source="Paper eq. (12)"),
    "table": dict(name="Table Z(q) (datasheet / model points)", fields=[], source="SI S6.7, S18 E3"),
    "data": dict(name="Imported Touchstone / MDIF / CSV states", fields=[], source="SI S6.7"),
}
CONTINUOUS = ("varactor", "cellmodel", "constq", "dielectric", "table", "data")
TWO_STATE = ("switch", "twostate", "varactor", "cellmodel", "constq", "table", "data")


def F(*a, **k):
    return Field(*a, **k)


TEMPLATES = {
    "phase": dict(name="Analog phase shifter / true-time delay", icon="phase",
                  blurb="Can this element give the phase range at this loss?",
                  elements=CONTINUOUS, plotted="output response",
                  fields=[F("phi", "Phase travel Φ", 385.0, "deg", 0, help="total variation of the unwrapped phase"),
                          F("ilmax", "Max IL", 1.56, "db", 0, help="largest insertion loss allowed at any phase setting"),
                          F("nel", "Elements N", 6, "none", 0, integer=True, optional=True,
                            help="for Rule 2 (common monotone control, linear-fractional elements)"),
                          F("fom", "Claimed FoM (°/dB)", None, "none", 0, optional=True, help="a reported figure of merit to compare with the bound (16)"),
                          F("ttd", "Delay Δτ (TTD)", None, "time", 0, optional=True, help="true-time delay: the phase travel becomes 2πfΔτ at each frequency"),
                          F("fh", "f_H (TTD)", None, "freq", 0, optional=True, help="top of the delay band, for eq. (18)")],
                  example="E1"),
    "cell": dict(name="Reflecting cell (metasurface, reflectarray, RIS)", icon="cell",
                 blurb="Best worst-case amplitude of a one-varactor cell (horocycle law).",
                 elements=("cellmodel", "varactor"), plotted="output response",
                 fields=[F("phi", "Phase travel Φ", None, "deg", 0, optional=True, help="blank: taken from the cell model"),
                         F("tmin", "Min |t| required", None, "none", 0, 1, optional=True),
                         F("line2", "Output line", None, "deg", optional=True,
                           help="output line of the improved cell; blank = orient like the given cell. Changing it from θ1 to θ2 rotates the response by 2(θ1−θ2).")],
                 example="E2"),
    "bit": dict(name="Digital phase bit (any Δφ)", icon="bit", blurb="Loss floor of a balanced phase bit.",
                elements=TWO_STATE, plotted="output response",
                fields=[F("dphi", "Phase step Δφ", 180.0, "deg", 0, 360), F("il", "Loss per state", None, "db", 0, optional=True, help="blank: show the floor only")],
                example="E3"),
    "spst": dict(name="SPST switch / attenuator step", icon="spst", blurb="On-state loss vs. isolation.",
                 elements=TWO_STATE, plotted="output response",
                 fields=[F("ilon", "On-state loss", 0.5, "db", 0), F("iloff", "Isolation", 30.0, "db", 0, optional=True, help="off-state loss; blank = ideal isolation")]),
    "spdt": dict(name="SPDT / SPnT / T-R routing switch", icon="spdt", blurb="Routing loss floor.",
                 elements=("switch", "twostate", "data"), plotted="output response",
                 fields=[F("il", "Max IL", 0.3, "db", 0, optional=True)]),
    "filter": dict(name="Tunable / switched filter (any number of poles)", icon="filter",
                   blurb="Passband vs. rejection at one frequency, checked over the tuning band.",
                   elements=TWO_STATE, plotted="output response",
                   fields=[F("lp", "Passband loss", 1.0, "db", 0), F("ls", "Rejection", 30.0, "db", 0),
                           F("poles", "Poles", 3, "none", 0, integer=True, optional=True,
                             help="identical elements driven together count once (Paper §IV); "
                                  "independently tuned poles combine by maximum distance")]),
    "multiport": dict(name="Multiport / switch matrix (Rule 9)", icon="multiport",
                      blurb="Rank test and two-state distance for multiport targets.",
                      elements=("switch", "twostate", "data"), plotted="output response",
                      fields=[F("preset", "Target states", 1, "none", choices=[
                                  "2×2 switch matrix: bar ↔ in-phase cross",
                                  "2×2 switch matrix: bar ↔ quadrature cross",
                                  "SPDT: input → port 2 ↔ input → port 3"]),
                              F("il", "Loss per state", 1.0, "db", 0),
                              F("ports", "Tuner ports", 2, "none", 0, integer=True, help="number of independently switched ports (switches) available")]),
    "atten": dict(name="Variable attenuator", icon="atten", blurb="Budget for a loss range.",
                  elements=CONTINUOUS, plotted="output response",
                  fields=[F("il1", "Minimum loss", 0.5, "db", 0), F("il2", "Maximum loss", 30.0, "db", 0)]),
    "vecmod": dict(name="Vector modulator / complex weight", icon="vecmod", blurb="Two controls covering a disk.",
                   elements=(), plotted="output response",
                   fields=[F("rho", "Weight radius ρ", 0.8, "none", 0, 1), F("lam1", "Budget Λ1", None, "none", 0, optional=True),
                           F("lam2", "Budget Λ2", None, "none", 0, optional=True)]),
    "tuner": dict(name="Impedance tuner / tunable matching", icon="tuner", blurb="Reach and state count.",
                  elements=(), plotted="reflection (match)",
                  fields=[F("vswr", "Load VSWR to cover S", 10.0, "none", 1), F("ml", "Mismatch loss allowed", 0.1, "db", 0),
                          F("m", "Switched states available", None, "none", 0, integer=True, optional=True),
                          F("lam1", "Continuous budget Λ1", None, "none", 0, optional=True),
                          F("lam2", "Continuous budget Λ2", None, "none", 0, optional=True),
                          F("ra", "Presented R_A", 50.0, "res", 0), F("xa", "Presented X_A", 0.0, "res"),
                          F("lamr", "Tuner budget Λ (reach)", 1.5, "none", 0),
                          F("reachmode", "Load matching", 0, choices=["Within mismatch allowance", "Exact conjugate match"]),
                          F("rl", "Load R_L", 20.0, "res", 0, optional=True), F("xl", "Load X_L", 15.0, "res", optional=True)]),
    "pattern": dict(name="Pattern / polarization / beam switching", icon="pattern", blurb="Settings distance for two patterns.",
                    elements=TWO_STATE, plotted="output response",
                    fields=[F("eta", "Total efficiency η", 0.9, "none", 0, 1), F("c", "Pattern correlation c", 0.0, "none", -1e-30, 1),
                            F("lamb", "Steering budget Λ (optional)", None, "none", 0, optional=True)]),
    "element": dict(name="Element budget only (Procedure H)", icon="element", blurb="Λ, d, K, κ of any element.",
                    elements=CONTINUOUS + ("switch", "twostate"), plotted="reflection (match)", fields=[]),
}


def default_state(template="phase"):
    t = TEMPLATES[template]
    elem = t["elements"][0] if t["elements"] else None
    vals = {f.key: f.default for f in t["fields"]}
    if elem:
        vals.update({f.key: f.default for f in ELEMENTS[elem]["fields"]})
    st = {"template": template, "element": elem, "values": vals, "f": 2e9, "z0": 50.0, "dlam": 10.0,
          "band": None, "valid": [None, None], "table": None, "monotone": False}
    return apply_example(st, t.get("example"))


def operating_band(state):
    """The band to check: the user's, or ±10 % around the design frequency."""
    b = state.get("band")
    if b and b[0] and b[1]:
        return float(b[0]), float(b[1])
    f = state.get("f") or 1e9
    return 0.9 * f, 1.1 * f


EXAMPLES = {
    "E1": dict(template="phase", element="varactor", f=2e9, z0=50.0, dlam=10.0,
               values=dict(rs=1.0, cmin=0.45e-12, cmax=2.72e-12, rp=None, phi=385.0, ilmax=1.56, nel=6, fom=246.8)),
    "E2": dict(template="cell", element="cellmodel", f=2.4e9, z0=377.0, dlam=5.0,
               values=dict(l1=2.5e-9, l2=0.7e-9, rs=2.5, cmin=0.47e-12, cmax=2.35e-12, phi=None, tmin=None, line2=None)),
    "E3": dict(template="bit", element="twostate", f=5.8e9, z0=50.0, dlam=5.0,
               values=dict(r1=3.66, x1=-1 / (2 * math.pi * 5.8e9 * 0.55e-12), r2=2.65, x2=-1 / (2 * math.pi * 5.8e9 * 0.27e-12),
                           dphi=180.0, il=None)),
    "E4": dict(template="bit", element="switch", f=2.3e9, z0=50.0, dlam=5.0,
               values=dict(ron=0.8, roff=10.0, coff=202e-15, dphi=180.0, il=None)),
    "E6": dict(template="tuner", element=None, f=1e9, z0=50.0, dlam=1.0,
               values=dict(vswr=10.0, ml=0.1, m=None, lam1=None, lam2=None, ra=50.0, xa=0.0, lamr=1.5, rl=20.0, xl=15.0)),
    "E7": dict(template="phase", element="dielectric", f=20e9, z0=50.0, dlam=5.0,
               values=dict(emin=2.5, emax=2.5 / 0.76, tand=0.0143, phi=360.0, ilmax=3.0, nel=None, fom=None)),
}


def apply_example(state, key):
    if not key:
        return state
    ex = EXAMPLES[key]
    st = dict(state)
    st.update({k: v for k, v in ex.items() if k != "values"})
    vals = {f.key: f.default for f in TEMPLATES[ex["template"]]["fields"]}
    if ex["element"]:
        vals.update({f.key: f.default for f in ELEMENTS[ex["element"]]["fields"]})
    vals.update(ex["values"])
    st["values"] = vals
    st["example"] = key
    return st
