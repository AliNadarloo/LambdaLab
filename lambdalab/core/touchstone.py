"""Measured / simulated data import (Touchstone via scikit-rf) and reduction to the tuner.

Parsing, unit handling and parameter conversion are delegated to scikit-rf [numerics].
The theory used on the data:

* passivity: σ_max(S) ≤ 1 at every frequency (SI S1);
* port reduction: terminated-network formula, Paper eq. (2);
* budgets of sampled sweeps: Σ d(Γ_i, Γ_i+1) — lower estimate (SI S6.7);
  matrix distance SI eq. (S4.11) for multiport tuners;
* rigorous upper bound only for one-port impedances assumed monotone between samples (SI S18 E3).
"""

from __future__ import annotations

import csv
import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from . import geometry as geo
from . import matrix as mx

log = logging.getLogger(__name__)

try:  # scikit-rf is required for import; the rest of the core works without it
    import skrf
except Exception:  # pragma: no cover
    skrf = None

PASSIVITY_TOL = 1e-6


# ---------------------------------------------------------------- loading
@dataclass
class Dataset:
    """S-parameters on a frequency grid with per-port real reference impedances."""

    f: np.ndarray            # Hz, (nf,)
    s: np.ndarray            # (nf, n, n)
    z0: np.ndarray           # (nf, n) real
    name: str = ""
    warnings: list = field(default_factory=list)

    def __post_init__(self):
        self.f = np.asarray(self.f, dtype=float)
        self.s = np.asarray(self.s, dtype=complex)
        self.z0 = np.asarray(self.z0, dtype=float)
        if self.f.ndim != 1 or not len(self.f) or not np.all(np.isfinite(self.f)) or np.any(self.f <= 0) \
                or np.any(np.diff(self.f) <= 0):
            raise ValueError("frequencies must be finite, positive and strictly increasing")
        if self.s.ndim != 3 or self.s.shape[0] != len(self.f) or self.s.shape[1] != self.s.shape[2] \
                or self.s.shape[1] == 0 or not np.all(np.isfinite(self.s)):
            raise ValueError("S-parameters must be finite square matrices, one per frequency")
        if self.z0.shape != (len(self.f), self.s.shape[1]) or not np.all(np.isfinite(self.z0)) or np.any(self.z0 <= 0):
            raise ValueError("reference resistances must be finite, positive and specified for each port and frequency")

    @property
    def nports(self):
        return self.s.shape[1]

    def passivity(self):
        """Largest singular value of S at each frequency (passive ⇔ ≤ 1).  SI S1."""
        return np.array([np.linalg.norm(si, 2) for si in self.s])

    def passivity_violations(self, tol=PASSIVITY_TOL):
        sv = self.passivity()
        bad = np.where(sv > 1 + tol)[0]
        return [(float(self.f[i]), float(sv[i])) for i in bad]

    def renormalize(self, z_new):
        """Change reference impedances (power waves, real references) [numerics via scikit-rf]."""
        net = to_network(self)
        net.renormalize(z_new)
        return from_network(net, self.name)


def to_network(ds: Dataset):
    if skrf is None:
        raise ImportError("scikit-rf is required for Touchstone handling")
    freq = skrf.Frequency.from_f(ds.f, unit="Hz")
    return skrf.Network(frequency=freq, s=ds.s, z0=ds.z0, name=ds.name)


def from_network(net, name="") -> Dataset:
    z0 = np.asarray(net.z0)
    warns = []
    if np.any(np.abs(z0.imag) > 1e-12 * np.abs(z0.real)):
        net = net.copy()
        net.renormalize(z0.real)
        warns.append("complex reference impedances were renormalized to their real resistances (power waves, SI S1)")
        z0 = np.asarray(net.z0)
    if np.any(z0.real <= 0):
        warns.append("non-positive reference resistance")
    return Dataset(np.asarray(net.f, dtype=float), np.asarray(net.s, dtype=complex), z0.real.astype(float),
                   name or net.name or "", warns)


def load(path) -> Dataset:
    """Load any .sNp (Touchstone 1.x/2.0; RI/MA/DB; Hz…GHz; S/Y/Z/H/G) as S-parameters.

    Noise blocks are ignored.  Passivity violations are reported in ``warnings``.
    """
    if skrf is None:
        raise ImportError("scikit-rf is required for Touchstone import")
    version, param, ref = _option_line(path)
    if version == 1 and param in ("H", "G") and abs(ref - 1.0) > 1e-12:
        # Touchstone 2.0 spec: v1 G/H data are "normalized" by R but the per-element rule is
        # not spelled out; with R = 1 normalization is the identity and the file is unambiguous.
        raise ValueError("Touchstone 1.x H/G-parameter files with R ≠ 1 are not supported (per-element "
                         "normalization is not defined in the spec); use R 1, Touchstone 2.0, or S-parameters")
    net = skrf.Network(str(path))
    if version == 1 and param == "Y":
        # scikit-rf 1.1 multiplies normalized v1 data by R for Y as well as Z; for Y the
        # physical value is data/R (Touchstone 1.x).  Undo: y_true = y_skrf / R².
        z0 = np.asarray(net.z0)
        y_wrong = skrf.network.s2y(net.s, z0)
        net.s = skrf.network.y2s(y_wrong / (z0[:, :, None] ** 2), z0)
    ds = from_network(net, os.path.basename(str(path)))
    v = ds.passivity_violations()
    if v:
        fmax = max(v, key=lambda t: t[1])
        ds.warnings.append(f"data is not passive at {len(v)} of {len(ds.f)} frequencies "
                           f"(largest singular value {fmax[1]:.6f} at {fmax[0]/1e9:.6g} GHz); "
                           f"the theorem needs passive data (SI S1)")
    for w in ds.warnings:
        log.warning("%s: %s", path, w)
    return ds


def _option_line(path):
    """(version, parameter letter, reference) from the header of a Touchstone file."""
    version, param, ref = 1, "S", 50.0
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            t = line.split("!", 1)[0].strip()
            if not t:
                continue
            low = t.lower()
            if low.startswith("[version]"):
                version = 2 if low.split()[1].startswith("2") else 1
            elif t.startswith("#"):
                toks = t[1:].upper().split()
                for tok in toks:
                    if tok in ("S", "Y", "Z", "H", "G"):
                        param = tok
                if "R" in toks and toks.index("R") + 1 < len(toks):
                    ref = float(toks[toks.index("R") + 1])
                break
    return version, param, ref


# ---------------------------------------------------------------- writing (export and tests)
_UNITS = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}


def _fmt_pair(x, fmt):
    if fmt == "RI":
        return x.real, x.imag
    if fmt == "MA":
        return abs(x), math.degrees(np.angle(x))
    if fmt == "DB":
        return 20 * math.log10(abs(x)), math.degrees(np.angle(x))
    raise ValueError(fmt)


def write_touchstone(path, f, s, z0=50.0, fmt="RI", unit="GHZ", version=1, param="S", comment=""):
    """Write S (or Y/Z, normalized per Touchstone 1.x if version 1) data as .sNp.

    Version 1: single real reference for all ports, 2-port order 11 21 12 22, ≤ 4 pairs per line.
    Version 2: [Version] 2.0, [Reference] per port, [Two-Port Data Order] 12_21 for 2-ports.
    """
    f = np.asarray(f, dtype=float)
    s = np.asarray(s, dtype=complex)
    if s.ndim == 1:
        s = s.reshape(-1, 1, 1)
    nf, n, _ = s.shape
    z0 = np.broadcast_to(np.asarray(z0, dtype=float), (n,)).copy()
    fmt, unit, param = fmt.upper(), unit.upper(), param.upper()
    mult = _UNITS[unit]
    lines = []
    if comment:   # Touchstone is ASCII: transliterate the few symbols we use, replace the rest
        tr = {"Λ": "Lambda", "Ω": "ohm", "κ": "kappa", "°": "deg", "–": "-", "—": "-", "µ": "u"}
        comment = "".join(tr.get(ch, ch) for ch in comment).encode("ascii", "replace").decode("ascii")
        lines += ["! " + c for c in comment.splitlines()]
    if version == 2:
        lines.append("[Version] 2.0")
        lines.append(f"# {unit} {param} {fmt} R {z0[0]:.12g}")
        lines.append(f"[Number of Ports] {n}")
        if n == 2:
            lines.append("[Two-Port Data Order] 12_21")
        lines.append(f"[Number of Frequencies] {nf}")
        lines.append("[Reference] " + " ".join(f"{z:.12g}" for z in z0))
        lines.append("[Network Data]")
    else:
        if np.any(z0 != z0[0]):
            raise ValueError("Touchstone 1.x supports a single reference impedance; use version=2")
        lines.append(f"# {unit} {param} {fmt} R {z0[0]:.12g}")
    for i in range(nf):
        m = s[i]
        if param in ("Y", "Z") and version == 1:
            m = m * (z0[0] if param == "Y" else 1 / z0[0])  # v1 Y, Z are normalized
        if n == 2 and version == 1:
            order = [(0, 0), (1, 0), (0, 1), (1, 1)]
        else:
            order = [(r, c) for r in range(n) for c in range(n)]
        vals = []
        for (r, c) in order:
            vals.extend(_fmt_pair(m[r, c], fmt))
        if n <= 2:
            lines.append(f"{f[i]/mult:.15g} " + " ".join(f"{v:.15g}" for v in vals))
        else:
            # one matrix row per line block, max 4 pairs per line
            first = True
            for r in range(n):
                row = vals[2 * n * r: 2 * n * (r + 1)]
                for k in range(0, len(row), 8):
                    chunk = " ".join(f"{v:.15g}" for v in row[k:k + 8])
                    lines.append((f"{f[i]/mult:.15g} " if first else "    ") + chunk)
                    first = False
    if version == 2:
        lines.append("[End]")
    with open(path, "w", encoding="ascii") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- port reduction
Termination = Union[str, complex, float, "Dataset"]


def termination_gamma(term, z0):
    """Reflection of a one-port termination relative to the port reference z0.

    'matched' → 0, 'open' → +1, 'short' → −1, impedance Z_L → (Z_L − z0)/(Z_L + z0).
    """
    if isinstance(term, str):
        t = term.lower()
        if t in ("matched", "match", "load50", "z0"):
            return 0.0 + 0j
        if t == "open":
            return 1.0 + 0j
        if t == "short":
            return -1.0 + 0j
        raise ValueError(f"unknown termination {term!r}")
    zl = complex(term)
    return (zl - z0) / (zl + z0)


def reduce_ports(ds: Dataset, keep: Sequence[int], terminations: Dict[int, Termination] | None = None,
                 network_loads: Sequence[tuple] = ()) -> Dataset:
    """Reduce a network to the ports ``keep`` with the others terminated.

    Γ_kept = S_kk + S_kt Γ_L (I − S_tt Γ_L)^{-1} S_tk — Paper eq. (2) with the terminations
    as the 'tuner'.  ``terminations`` maps a port index to 'matched' | 'open' | 'short' |
    impedance.  ``network_loads`` is a sequence of (Dataset, [ports of ds]) connecting a
    multiport load file port-by-port (load port j ↔ ds port ports[j]); it is renormalized to
    the references of those ports and interpolated onto ds.f (no extrapolation).
    """
    terminations = dict(terminations or {})
    n = ds.nports
    keep = list(keep)
    others = [p for p in range(n) if p not in keep]
    covered = set(terminations) | {p for _, ps in network_loads for p in ps}
    missing = [p for p in others if p not in covered]
    if missing:
        raise ValueError(f"ports {[p + 1 for p in missing]} need a termination")
    tun = others
    nt = len(tun)
    out = np.empty((len(ds.f), len(keep), len(keep)), dtype=complex)
    gl_all = np.zeros((len(ds.f), nt, nt), dtype=complex)
    for p, term in terminations.items():
        if p in keep:
            raise ValueError(f"port {p + 1} is kept and terminated")
        j = tun.index(p)
        gl_all[:, j, j] = [termination_gamma(term, ds.z0[i, p]) for i in range(len(ds.f))]
    for load, ports in network_loads:
        if load.nports != len(ports):
            raise ValueError("load network port count must equal the number of connected ports")
        fmin, fmax = load.f.min(), load.f.max()
        if ds.f.min() < fmin * (1 - 1e-12) or ds.f.max() > fmax * (1 + 1e-12):
            raise ValueError("load file does not cover the band of the element file (no extrapolation)")
        net = to_network(load)
        net.renormalize(ds.z0[0, list(ports)])
        sl = np.stack([np.stack([np.interp(ds.f, load.f, net.s[:, a, b].real) + 1j * np.interp(ds.f, load.f, net.s[:, a, b].imag)
                                 for b in range(len(ports))], axis=-1) for a in range(len(ports))], axis=-2)
        idx = [tun.index(p) for p in ports]
        for a_, ia in enumerate(idx):
            for b_, ib in enumerate(idx):
                gl_all[:, ia, ib] = sl[:, a_, b_]
    for i in range(len(ds.f)):
        out[i] = mx.terminated_response(ds.s[i], gl_all[i], keep, tun) if nt else ds.s[i][np.ix_(keep, keep)]
    return Dataset(ds.f.copy(), out, ds.z0[:, keep].copy(), ds.name + f" [ports {','.join(str(k+1) for k in keep)}]",
                   list(ds.warnings))


# ---------------------------------------------------------------- bias sweeps
_BIAS_RE = [
    re.compile(r"(?i)(?<![a-z0-9.])(-?\d+(?:[.p]\d+)?)\s*(?:v|mv|ma|ua)(?![a-z])"),     # '3p5V', '_12V'
    re.compile(r"(?i)(?:bias|vbias|vb|vg|vr|v|state)\s*[=_\-]\s*(-?\d+(?:[.p]\d+)?)"),  # 'bias=-1.25', 'V-2.5'
    re.compile(r"(?<![a-zA-Z0-9.])(-?\d+(?:[.p]\d+)?)(?![a-zA-Z0-9])"),                 # last free-standing number
]


def parse_bias(filename) -> Optional[float]:
    """Guess a bias value from a file name, e.g. 'varactor_3p5V.s1p' → 3.5 [numerics/heuristic]."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    for rx in _BIAS_RE:
        mt = list(rx.finditer(stem))
        if mt:
            return float(mt[-1].group(1).replace("p", "."))
    return None


@dataclass
class Sweep:
    """States of a tuning element (one Dataset per bias), sorted by bias."""

    bias: np.ndarray
    states: List[Dataset]

    def __post_init__(self):
        if len(self.states) < 1 or np.ndim(self.bias) != 1 or len(self.bias) != len(self.states) \
                or not np.all(np.isfinite(self.bias)) or len(np.unique(self.bias)) != len(self.bias):
            raise ValueError("each state needs one distinct, finite bias value")
        o = np.argsort(self.bias)
        self.bias = np.asarray(self.bias, dtype=float)[o]
        self.states = [self.states[i] for i in o]
        f0 = self.states[0].f
        for st in self.states[1:]:
            if st.f.shape != f0.shape or np.max(np.abs(st.f - f0)) > 1e-9 * f0.max():
                raise ValueError("all states must share one frequency grid")
            if st.nports != self.states[0].nports:
                raise ValueError("all states must have the same number of ports")
        z_ref = self.states[0].z0
        for i, st in enumerate(self.states):
            if not np.allclose(st.z0, z_ref, rtol=1e-12, atol=0):
                ds = st.renormalize(z_ref)
                ds.warnings = list(st.warnings) + [f"renormalized to the reference impedances of the first state "
                                                   f"({', '.join(f'{z:g}' for z in z_ref[0])} Ω) so states compare"]
                self.states[i] = ds

    def require_passive(self):
        """Reject active data before applying passive-network bounds (SI S1, S20)."""
        for st in self.states:
            if st.passivity_violations(tol=1e-9):
                raise ValueError(f"{st.name or 'imported state'} is not passive; no passive-network verdict can be given")

    def at_reference(self, z0):
        """A common real reference for displaying or selecting response coefficients."""
        if all(np.all(st.z0 == z0) for st in self.states):
            return self
        return Sweep(self.bias.copy(), [st.renormalize(z0) for st in self.states])

    @property
    def f(self):
        return self.states[0].f

    @property
    def nports(self):
        return self.states[0].nports

    def gamma(self, fi):
        """Matrices Γ(q_i) at frequency index fi, shape (nstates, n, n)."""
        return np.stack([st.s[fi] for st in self.states])

    def coefficient(self, i, j, fi):
        """Scalar trajectory S_ij(q) at frequency index fi (for display on the Λ-chart)."""
        return np.array([st.s[fi, i, j] for st in self.states])

    def lower_budget(self, fi):
        """Σ d(Γ_k, Γ_k+1) at one frequency: scalar (S2.6) or matrix (S4.11).  LOWER estimate, SI S6.7."""
        g = self.gamma(fi)
        if self.nports == 1:
            return float(sum(self.state_distance(i, i + 1, fi) for i in range(len(g) - 1)))
        return float(sum(mx.matrix_distance_limit(a, b)[0] for a, b in zip(g[:-1], g[1:])))

    def lower_budget_vs_f(self):
        return np.array([self.lower_budget(i) for i in range(len(self.f))])

    def impedances(self, fi):
        if self.nports != 1:
            raise ValueError("impedance form needs a one-port element")
        z0 = np.array([st.z0[fi, 0] for st in self.states])
        return geo.gamma_to_z(self.gamma(fi)[:, 0, 0], z0)

    def upper_budget(self, fi):
        """Monotone-between-samples upper bound (one-port).  SI S18 E3 — needs the user's assertion."""
        return geo.monotone_upper_bound_z(self.impedances(fi))

    def state_distance(self, a, b, fi):
        """d between states a and b at one frequency (scalar S2.6 or matrix S4.11)."""
        ga, gb = self.states[a].s[fi], self.states[b].s[fi]
        if self.nports == 1:
            if np.any(np.abs([ga[0, 0], gb[0, 0]]) > 1):
                raise ValueError("a scalar state lies outside the passive disk; check calibration")
            if ga[0, 0] == gb[0, 0]:
                return 0.0
            if abs(ga[0, 0]) == 1 or abs(gb[0, 0]) == 1:
                return float("inf")
            return float(geo.distance(ga[0, 0], gb[0, 0]))
        return mx.matrix_distance_limit(ga, gb)[0]   # SI S20 limit if a direction is lossless

    def reduce(self, keep, terminations=None, network_loads=()):
        return Sweep(self.bias.copy(), [reduce_ports(st, keep, terminations, network_loads) for st in self.states])


def load_sweep(paths, biases=None) -> Sweep:
    """Load one file per state; bias from ``biases`` or parsed from file names."""
    paths = list(paths)
    if biases is None:
        biases = [parse_bias(p) for p in paths]
        if any(b is None for b in biases):
            missing = [os.path.basename(p) for p, b in zip(paths, biases) if b is None]
            raise ValueError(f"bias value missing for {missing}; enter them in the bias table")
    return Sweep(np.asarray(biases, dtype=float), [load(p) for p in paths])


# ---------------------------------------------------------------- MDIF multi-state
def _mdif_fallback(path):
    """Vendor MDIF style: VAR lines, BEGIN <name>, optional DATA/#, '% freq(real) S11dB(real) S11Ang(real) …'.

    Columns S<i><j> with suffixes dB/Ang, Mag/Ang, Re/Im (case-insensitive); frequency in Hz unless a
    '#' option line gives the unit.  Non-S blocks (noise, compression) are skipped.
    """
    blocks, cur_vars, vars_now = [], {}, {}
    lines = open(path, "r", errors="replace").read().splitlines()
    i = 0
    while i < len(lines):
        t = lines[i].split("!", 1)[0].strip()
        low = t.lower()
        if low.startswith("var "):
            name, val = (x.strip() for x in t[4:].split("=", 1))
            vars_now[name.split("(")[0].strip()] = float(val.strip().strip('"'))
        elif low.startswith("begin"):
            cur_vars = dict(vars_now)
            unit = 1.0
            head, rows = None, []
            i += 1
            while i < len(lines) and not lines[i].strip().lower().startswith("end"):
                u = lines[i].split("!", 1)[0].strip()
                if u.startswith("#"):
                    for tok in u[1:].split():
                        if tok.upper() in _UNITS:
                            unit = _UNITS[tok.upper()]
                elif u.startswith("%"):
                    head = [re.sub(r"\(.*?\)", "", h).strip().lower() for h in u[1:].split()]
                elif u and u.lower() != "data":
                    rows.append([float(x) for x in u.split()])
                i += 1
            if head and any(re.match(r"s\d\d", h) for h in head):
                blocks.append((cur_vars, head, np.array(rows), unit))
        i += 1
    out = []
    for vars_, head, a, unit in blocks:
        cols = {h: k for k, h in enumerate(head)}
        ports = sorted({int(h[1]) for h in head if re.match(r"s\d\d", h)} | {int(h[2]) for h in head if re.match(r"s\d\d", h)})
        n = max(ports)
        s = np.zeros((len(a), n, n), dtype=complex)
        for r in range(1, n + 1):
            for c in range(1, n + 1):
                key = f"s{r}{c}"
                if key + "db" in cols:
                    mag = 10 ** (a[:, cols[key + "db"]] / 20)
                    ang = np.radians(a[:, cols[key + "ang"]])
                elif key + "mag" in cols:
                    mag, ang = a[:, cols[key + "mag"]], np.radians(a[:, cols[key + "ang"]])
                elif key + "re" in cols:
                    s[:, r - 1, c - 1] = a[:, cols[key + "re"]] + 1j * a[:, cols[key + "im"]]
                    continue
                else:
                    raise ValueError(f"MDIF block lacks {key.upper()} columns")
                s[:, r - 1, c - 1] = mag * np.exp(1j * ang)
        out.append((vars_, Dataset(a[:, 0] * unit, s, np.full((len(a), n), 50.0), "mdif block")))
    return out


def read_mdif(path, var=None) -> Sweep:
    """Multi-state MDIF (ADS/AWR 'BEGIN ACDATA' via scikit-rf, or vendor S11dB/S11Ang style).

    ``var`` selects the VAR used as bias (default: the first VAR that varies between blocks).
    """
    states = []
    try:
        from skrf.io.mdif import Mdif
        md = Mdif(str(path))
        for k, net in enumerate(md.networks):
            vals = {p: float(v) for p, v in (getattr(net, "params", None) or {}).items()}
            states.append((vals, from_network(net, f"mdif block {k}")))
    except Exception as exc:  # fall back to the vendor style
        log.info("scikit-rf MDIF reader failed (%s); trying vendor style", exc)
        states = _mdif_fallback(path)
    if not states:
        raise ValueError("no S-parameter blocks found in MDIF file")
    names = list(states[0][0])
    if var is None:
        varying = [n for n in names if len({st[0].get(n) for st in states}) > 1]
        if not varying:
            raise ValueError("MDIF blocks do not differ in any VAR; enter bias values in the table")
        var = varying[0]
    return Sweep(np.array([st[0][var] for st in states]), [st[1] for st in states])


# ---------------------------------------------------------------- CSV multi-state
def read_states_csv(path, z0=50.0) -> Sweep:
    """CSV with header: bias, freq_hz, then S<i><j>_re, S<i><j>_im for all i, j (row-major).

    One row per (bias, frequency).  Reference impedance ``z0`` for all ports.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.reader(row for row in fh if not row.lstrip().startswith("#"))
        head = [h.strip().lower() for h in next(rd)]
        rows = [[float(x) for x in r] for r in rd if r]
    a = np.array(rows)
    nvals = (len(head) - 2) // 2
    n = int(round(math.sqrt(nvals)))
    if n * n != nvals:
        raise ValueError("CSV must have 2 + 2n² columns")
    states, biases = [], []
    for b in np.unique(a[:, 0]):
        sub = a[a[:, 0] == b]
        sub = sub[np.argsort(sub[:, 1])]
        s = (sub[:, 2::2] + 1j * sub[:, 3::2]).reshape(-1, n, n)
        states.append(Dataset(sub[:, 1].copy(), s, np.full((len(sub), n), float(z0)), f"bias {b:g}"))
        biases.append(b)
    return Sweep(np.array(biases), states)


def write_trajectory_csv(path, header, columns):
    """Export computed trajectories/results as CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in zip(*columns):
            w.writerow([f"{v:.12g}" if isinstance(v, (float, np.floating)) else v for v in row])
