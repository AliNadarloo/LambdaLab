"""Qt-free description of everything drawn on the Λ-chart (Paper §VI, SI S17).

The live view (pyqtgraph) and the vector export (Matplotlib) both render a :class:`Scene`,
so the screen and the printed figure cannot disagree.  Coordinates are the reflection
plane (unit disk).  Sizes of text are in points; ``pt`` (data units per point) converts.

Draw order: grid < price rings < ring labels < contrast circles /
requirement curves < trajectories < ticks/markers < readout boxes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .core import geometry as geo
from .core import metrics as m

Z_GRID, Z_RING, Z_RING_LABEL, Z_CIRCLE, Z_TRAJ, Z_MARK, Z_READOUT = 0, 1, 2, 3, 4, 5, 6


@dataclass
class Curve:
    pts: np.ndarray            # complex
    role: str                  # colour role (see theme)
    width: float = 1.0         # points
    dash: Optional[str] = None  # None | 'dash' | 'dot'
    z: int = Z_TRAJ
    name: str = ""             # legend name ('' = no legend entry)
    data: bool = True          # labels must never cover data curves
    tooltip: str = ""


@dataclass
class Marker:
    pos: complex
    role: str
    symbol: str = "o"          # 'o' circle, 's' square, '^' triangle, '+' cross
    filled: bool = True
    size: float = 6.0          # points
    z: int = Z_MARK
    tooltip: str = ""


@dataclass
class Label:
    text: str
    pos: complex               # anchor point (data)
    role: str
    size: float = 7.5          # points
    box: bool = False          # opaque background box
    halign: str = "center"     # left | center | right
    valign: str = "center"     # top | center | bottom
    z: int = Z_RING_LABEL
    kind: str = "label"        # 'grid' labels may sit on grid lines

    def bbox(self, pt):
        """(x0, y0, x1, y1) in data units; width ≈ 0.56·size per character [layout heuristic]."""
        w = (0.56 * self.size * max(1, len(self.text)) + 4) * pt
        h = (1.25 * self.size + 2) * pt
        x, y = self.pos.real, self.pos.imag
        x0 = {"left": x, "center": x - w / 2, "right": x - w}[self.halign]
        y0 = {"bottom": y, "center": y - h / 2, "top": y - h}[self.valign]
        return (x0, y0, x0 + w, y0 + h)


@dataclass
class Scene:
    pt: float = 1 / 230.0                 # data units per point (chart radius 230 pt)
    curves: List[Curve] = field(default_factory=list)
    markers: List[Marker] = field(default_factory=list)
    labels: List[Label] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    title: str = ""
    plotted: str = "output response"      # 'reflection (match)' or 'output response'
    pending: list = field(default_factory=list)   # (Label, candidates, min_clear) placed in finalize()

    def data_paths(self):
        """Data curves plus every non-grid marker (as a point), which labels must not cover."""
        paths = [c.pts for c in self.curves if c.data]
        paths += [np.array([mk.pos, mk.pos]) for mk in self.markers if mk.role not in ("grid_label",)]
        return paths


# =============================================================== geometry helpers for labels
def _seg_rect_intersect(p, q, r):
    """Does segment p–q intersect axis-aligned rectangle r = (x0, y0, x1, y1)?  (Liang–Barsky)"""
    x0, y0, x1, y1 = r
    dx, dy = q.real - p.real, q.imag - p.imag
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, p.real - x0), (dx, x1 - p.real), (-dy, p.imag - y0), (dy, y1 - p.imag)):
        if pp == 0:
            if qq < 0:
                return False
        else:
            t = qq / pp
            if pp < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def path_hits_rect(pts, r):
    pts = np.asarray(pts)
    x0, y0, x1, y1 = r
    # quick reject
    if pts.real.max() < x0 or pts.real.min() > x1 or pts.imag.max() < y0 or pts.imag.min() > y1:
        return False
    inside = (pts.real >= x0) & (pts.real <= x1) & (pts.imag >= y0) & (pts.imag <= y1)
    if inside.any():
        return True
    for a, b in zip(pts[:-1], pts[1:]):
        if _seg_rect_intersect(a, b, r):
            return True
    return False


def rect_distance(pts, r):
    """Smallest distance from sampled path points to rectangle r (0 if inside)."""
    x0, y0, x1, y1 = r
    pts = np.asarray(pts)
    dx = np.maximum.reduce([x0 - pts.real, np.zeros(len(pts)), pts.real - x1])
    dy = np.maximum.reduce([y0 - pts.imag, np.zeros(len(pts)), pts.imag - y1])
    return float(np.min(np.hypot(dx, dy))) if len(pts) else float("inf")


def rects_overlap(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def densify(pts, step):
    """Insert points so consecutive points are at most ``step`` apart (for clearance checks)."""
    pts = np.asarray(pts, dtype=complex)
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(abs(b - a) / step)))
        out.append(a + (b - a) * np.arange(1, n + 1) / n)
    return np.concatenate(out)


def place_label(scene: Scene, label: Label, candidates, min_clear_heights=2.0, prefer_first=True):
    """Place a label at the first candidate (in preference order) that overlaps no other label
    and keeps ≥ ``min_clear_heights`` label heights from every data path; otherwise at the
    candidate with the largest clearance.  If even that is too close, the label is drawn
    without a box, beneath the data layer.  Returns the label, or None if
    every candidate overlaps another label (the caller may drop it)."""
    pt = scene.pt
    paths = [densify(p, 2 * pt) for p in scene.data_paths()]
    boxes = [l.bbox(pt) for l in scene.labels]
    h = label.bbox(pt)[3] - label.bbox(pt)[1]
    need = min_clear_heights * h
    best, best_clear = None, -1.0
    scored = []
    for c in candidates:
        label.pos = complex(c)
        r = label.bbox(pt)
        if any(rects_overlap(r, b) for b in boxes):
            continue
        clear = min([rect_distance(p, r) for p in paths] + [10.0])
        scored.append((complex(c), clear))
        if prefer_first and clear >= need:
            best, best_clear = complex(c), clear
            break
        if clear > best_clear:
            best, best_clear = complex(c), clear
    if prefer_first and best is not None and best_clear < need and scored:
        # nothing fully clear: the first position (in preference order) that is nearly as clear as the best
        best, best_clear = next((c, cl) for c, cl in scored if cl >= 0.85 * best_clear)
    if best is None:
        label.pos = complex(candidates[0])
        label.box = False
        label.z = Z_GRID
        return None
    label.pos = best
    if best_clear < need:
        label.box = False
        label.z = Z_GRID
    scene.labels.append(label)
    return label


def check_no_label_covers_data(scene: Scene):
    """Check that no boxed label intersects any data path or another
    boxed label.  Returns a list of violations (empty when clean)."""
    bad = []
    boxed = [l for l in scene.labels if l.box]
    for l in boxed:
        r = l.bbox(scene.pt)
        for c in scene.curves:
            if c.data and path_hits_rect(c.pts, r):
                bad.append((l.text, c.name or c.role))
    for i, a in enumerate(boxed):
        for b in boxed[i + 1:]:
            if rects_overlap(a.bbox(scene.pt), b.bbox(scene.pt)):
                bad.append((a.text, b.text))
    return bad


# =============================================================== layers
SMITH_R = (0.2, 0.5, 1.0, 2.0, 5.0)
SMITH_X = (0.2, 0.5, 1.0, 2.0, 5.0)
PRICE_RINGS_DB = (0.5, 1, 2, 3, 6, 10)


def add_smith_grid(scene: Scene):
    """Smith grid (SI S2.3): r-circles (horocycles) and x-arcs (geodesics), rim, axis, labels."""
    t = np.linspace(0, 2 * np.pi, 721)
    scene.curves.append(Curve(np.exp(1j * t), "rim", 1.4, None, Z_GRID, data=False))
    scene.curves.append(Curve(np.array([-1, 1], dtype=complex), "grid", 0.6, None, Z_GRID, data=False))
    for r in SMITH_R:
        scene.curves.append(Curve(geo.smith_resistance_circle(r), "grid", 0.6, None, Z_GRID, data=False))
    for x in SMITH_X:
        for s in (1, -1):
            scene.curves.append(Curve(geo.smith_reactance_arc(s * x), "grid", 0.6, None, Z_GRID, data=False))
    pt = scene.pt
    for r in SMITH_R:
        g = complex(geo.z_to_gamma(r))
        scene.labels.append(Label(f"{r:g}", g - 0.012 + 1j * 6 * pt, "grid_label", 6.5, False, "right", "bottom", Z_GRID, "grid"))
    for x in SMITH_X:
        for s in (1, -1):
            g = complex(geo.z_to_gamma(1j * s * x))
            lab = f"{'+' if s > 0 else '-'}j{x:g}"
            scene.labels.append(Label(lab, g * 1.035, "grid_label", 6.5, False,
                                      "right" if g.real < -0.05 else ("left" if g.real > 0.05 else "center"),
                                      "bottom" if g.imag > 0 else "top", Z_GRID, "grid"))
    for ang in range(-150, 181, 30):
        if ang in (0, 180):
            continue
        g = np.exp(1j * math.radians(ang))
        scene.curves.append(Curve(np.array([g, g * 1.02]), "rim", 1.0, None, Z_GRID, data=False))
        scene.labels.append(Label(f"{ang}°", g * 1.155, "angle_label", 6.0, False, "center", "center", Z_GRID, "grid"))
    scene.labels.append(Label("short", -1.03 + 0j, "grid_label", 7, False, "right", "center", Z_GRID, "grid"))
    scene.labels.append(Label("open", 1.03 + 0j, "grid_label", 7, False, "left", "center", Z_GRID, "grid"))
    scene.markers.append(Marker(0j, "grid_label", "+", True, 7, Z_GRID, "match point (center)"))


def add_price_rings(scene: Scene, db_values=PRICE_RINGS_DB):
    """Price rings |t| = ρ labeled 'IL dB | Λ360', Λ360 = 4πρ/(1−ρ²).  Paper §VI, SI S17.2."""
    t = np.linspace(0, 2 * np.pi, 721)
    for il in db_values:
        rho = float(m.r_from_db(il))
        scene.curves.append(Curve(rho * np.exp(1j * t), "ring", 0.8, "dash", Z_RING, data=False,
                                  tooltip=f"price ring: |t| = {rho:.4f}, IL = {il:g} dB, Λ360 = {m.lambda360(rho):.1f}"))


def finalize(scene: Scene, db_values=PRICE_RINGS_DB):
    """Place all labels after every data layer exists: trajectory tick labels first (dropped if
    they cannot be placed clear of data), then the price-ring labels."""
    for lab, cands, clear in scene.pending:
        placed = place_label(scene, lab, cands, min_clear_heights=clear)
        if placed is not None and not lab.box:      # never draw a tick label on the curve
            scene.labels.remove(lab)
    scene.pending = []
    add_price_ring_labels(scene, db_values)
    return scene


def add_price_ring_labels(scene: Scene, db_values=PRICE_RINGS_DB):
    """Ring labels placed after the data layers so they avoid every curve."""
    for il in db_values:
        rho = float(m.r_from_db(il))
        text = f"{il:g} dB | {m.lambda360(rho):.0f}"
        angs = np.radians(np.concatenate([np.arange(-50, -10, 5), np.arange(-60, -95, -5), np.arange(-5, 50, 5),
                                          np.arange(-100, -180, -5), np.arange(50, 180, 5)]))
        cands = rho * np.exp(1j * angs)
        place_label(scene, Label(text, cands[0], "ring_label", 6.5, True, "center", "center", Z_RING_LABEL), cands)


def ticks_along(g, lam_cum, dlam):
    """Positions where the cumulative Λ (from the sweep start) crosses k·ΔΛ (SI S17.2 item 5)."""
    out = []
    k = 1
    while k * dlam <= lam_cum[-1] + 1e-12:
        target = k * dlam
        i = int(np.searchsorted(lam_cum, target))
        i = min(max(i, 1), len(g) - 1)
        f = (target - lam_cum[i - 1]) / max(lam_cum[i] - lam_cum[i - 1], 1e-300)
        out.append((g[i - 1] + f * (g[i] - g[i - 1]), target))
        k += 1
    return out


def add_trajectory(scene: Scene, g, role="traj", name="", dlam=5.0, label_every=None, lam_exact=None,
                   tick_labels=True, width=2.2):
    """Element/response trajectory with budget ticks every ΔΛ, cumulative from the start, start
    circle and end square (SI Fig. S2).  Returns (Λ by integration, crowded flag)."""
    g = np.asarray(g, dtype=complex)
    lam_cum = geo.cumulative_length_gamma(g)
    lam = float(lam_cum[-1])
    scene.curves.append(Curve(g, role, width, None, Z_TRAJ, name,
                              tooltip=f"{name}: Λ = {lam_exact if lam_exact is not None else lam:.4g} "
                                      f"(ticks every ΔΛ = {dlam:g}, cumulative from the start ●)"))
    ticks = ticks_along(g, lam_cum, dlam)
    crowded = False
    min_sep = 4.0 * scene.pt
    last = g[0]
    for pos, val in ticks:
        if abs(pos - last) < min_sep:
            crowded = True
        last = pos
        scene.markers.append(Marker(pos, role, "o", False, 4.5, Z_MARK, f"Λ = {val:g} from the start"))
    scene.markers.append(Marker(g[0], role, "o", True, 7, Z_MARK, "start of sweep"))
    scene.markers.append(Marker(g[-1], role, "s", True, 7, Z_MARK, "end of sweep"))
    if tick_labels and ticks:
        every = label_every or max(1, int(round(10 / dlam)))
        for pos, val in ticks:
            k = int(round(val / dlam))
            if k % every:
                continue
            normal = pos / abs(pos) if abs(pos) > 1e-9 else 1j
            cands = [pos - normal * s_ * scene.pt for s_ in (14, 20, 26)] + [pos + normal * s_ * scene.pt for s_ in (14, 20)]
            scene.pending.append((Label(f"{val:g}", cands[0], role, 6.5, True, "center", "center", Z_MARK), cands, 0.6))
    if crowded:
        scene.notes.append(f"{name or 'trajectory'}: ticks crowd near the rim; Λ = "
                           f"{lam_exact if lam_exact is not None else lam:.4g} is computed, not counted")
    return lam, crowded


def add_hyperbolic_circle(scene: Scene, g1, D, role="contrast", name="", dash=None, width=1.4, data=True, label=None):
    """Circle d(γ, γ1) = D: center (1−r²)γ1/(1−r²|γ1|²), radius r(1−|γ1|²)/(1−r²|γ1|²).  SI (S2.7)."""
    c, rad = geo.hyperbolic_circle(g1, D)
    pts = geo.circle_points(c, rad, 541)
    scene.curves.append(Curve(pts, role, width, dash, Z_CIRCLE, name, data,
                              tooltip=f"hyperbolic circle d = {D:g} about γ1 = {complex(g1):.3f}"))
    if label:
        cands = [c + rad * np.exp(1j * a) * 1.0 for a in np.radians(np.arange(90, 450, 15))]
        place_label(scene, Label(label, cands[0], role, 6.5, True, "center", "bottom", Z_CIRCLE), cands)
    return c, rad


def add_ring(scene: Scene, rho, role, name, dash="dash", width=1.8, tooltip=""):
    t = np.linspace(0, 2 * np.pi, 721)
    scene.curves.append(Curve(rho * np.exp(1j * t), role, width, dash, Z_CIRCLE, name, True, tooltip))


def base_scene(pt=1 / 230.0, plotted="output response"):
    s = Scene(pt=pt, plotted=plotted)
    add_smith_grid(s)
    add_price_rings(s)
    return s


def transform_data(scene: Scene, fn):
    """Apply a disk map (e.g. re-centering γ ↦ (γ−γ1)/(1−γ1*γ), Paper §VI) to the data layers only;
    the Smith grid and price rings stay fixed, as on paper."""
    for c in scene.curves:
        if c.data and c.role not in ("ceiling", "spec"):
            c.pts = fn(np.asarray(c.pts))
    for mk in scene.markers:
        if mk.role not in ("grid_label",):
            mk.pos = complex(fn(np.array([mk.pos]))[0])
    scene.pending = [(lab, [complex(fn(np.array([c]))[0]) for c in cands], clr) for lab, cands, clr in scene.pending]
    return scene


def render_scene(build, pt, transform=None, extras=None):
    """Build → optional re-centering transform → extra layers → place labels (finalize)."""
    s = build(pt)
    if transform is not None:
        transform_data(s, transform)
    if extras is not None:
        extras(s)
    return finalize(s)
