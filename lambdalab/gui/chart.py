"""Live Λ-chart (pyqtgraph renderer of :mod:`lambdalab.scene`).  Paper §VI, SI S17."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .. import scene as sc
from ..core import geometry as geo

pg.setConfigOptions(antialias=True)

_SYMBOL = {"o": "o", "s": "s", "^": "t1", "+": "+"}
_DASH = {None: QtCore.Qt.SolidLine, "dash": QtCore.Qt.DashLine, "dot": QtCore.Qt.DotLine}


def add_divider(s, u, angle_deg=-55.0, circle=True):
    """Dividers swung from the centre (SI Figs. S3–S5): radial arrow, optional dashed circle."""
    if circle:
        t = np.linspace(0, 2 * np.pi, 361)
        s.curves.append(sc.Curve(u * np.exp(1j * t), "spec", 1.6, "dash", sc.Z_READOUT, "", False,
                                 f"divider radius r = {u:.4f}"))
    d = np.exp(1j * math.radians(angle_deg))
    tip = u * d
    head = 0.035
    s.curves.append(sc.Curve(np.array([0, tip]), "spec", 1.6, None, sc.Z_READOUT, "", False))
    s.curves.append(sc.Curve(np.array([tip - head * d * np.exp(0.45j), tip, tip - head * d * np.exp(-0.45j)]),
                             "spec", 1.6, None, sc.Z_READOUT, "", False))


class ChartWidget(QtWidgets.QWidget):
    """The Λ-chart: Smith grid, price rings, trajectories with budget ticks, contrast circles."""

    radiusChanged = QtCore.Signal(float, float)   # chart radius in px, disk centre x in widget px
    stateSelected = QtCore.Signal(object)          # complex γ1 or None
    message = QtCore.Signal(str)

    def __init__(self, theme, parent=None):
        super().__init__(parent)
        self.theme = theme
        self.build = None
        self.z0 = 50.0
        self.selected = None             # γ1 for contrast circles / re-centering
        self.contrast_ds = (0.5, 1.0, 1.5)
        self.recenter_t = 0.0            # 0 = original, 1 = fully re-centred on self.selected
        self.divider_u = None            # radius transferred from the rulers
        self.divider_angle = -55.0       # direction of the radial divider arrow (deg)
        self.divider_circle = True
        self.scene_obj = None
        self._data_curves = []
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        pi = self.plot.getPlotItem()
        pi.hideAxis("left")
        pi.hideAxis("bottom")
        pi.hideButtons()
        self.vb = pi.getViewBox()
        self.vb.setAspectLocked(True)
        self.vb.setRange(xRange=(-1.26, 1.26), yRange=(-1.26, 1.26), padding=0)
        self.legend = QtWidgets.QLabel()
        self.legend.setWordWrap(True)
        self.legend.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.legend)
        lay.addWidget(self.plot)
        self.readout = QtWidgets.QLabel(self.plot)
        self.readout.setObjectName("mono")
        self.readout.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.readout.move(8, 8)
        self.readout.hide()
        self.notes = QtWidgets.QLabel(self.plot)
        self.notes.setWordWrap(True)
        self.notes.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self._proxy = pg.SignalProxy(self.plot.scene().sigMouseMoved, rateLimit=40, slot=self._hover)
        self.plot.scene().sigMouseClicked.connect(self._click)
        self.vb.sigRangeChanged.connect(self._range_changed)
        self._anim = QtCore.QTimer(self)
        self._anim.setInterval(16)
        self._anim.timeout.connect(self._anim_step)
        self._anim_target = 0.0
        self._last_pt = None
        self.apply_theme(theme)

    # ------------------------------------------------------------------ public
    def apply_theme(self, theme):
        self.theme = theme
        self.plot.setBackground(theme["bg"])
        self.readout.setStyleSheet(f"background: {theme['panel']}; color: {theme['text']}; border: 1px solid "
                                   f"{theme['border']}; border-radius: 4px; padding: 4px 6px; font-family: Consolas;")
        self.notes.setStyleSheet(f"background: transparent; color: {theme['warn']}; font-size: 9pt;")
        self.redraw()

    def set_analysis(self, build, z0, plotted):
        self.build = build
        self.z0 = z0
        self.plotted = plotted
        self.redraw()

    def reset_view(self):
        self.vb.setRange(xRange=(-1.26, 1.26), yRange=(-1.26, 1.26), padding=0)

    def set_divider(self, u):
        self.divider_u = u
        self.redraw()

    def clear_selection(self):
        self.selected = None
        self.recenter_t = 0.0
        self.stateSelected.emit(None)
        self.redraw()

    def toggle_recenter(self):
        """Animated re-centering on the selected state (Möbius map, Paper §VI, SI S17.3)."""
        if self.selected is None:
            self.message.emit("Click a state on the chart first, then re-center on it.")
            return
        self._anim_target = 0.0 if self.recenter_t > 0.5 else 1.0
        self._anim.start()

    def pt(self):
        """Data units per typographic point at the current zoom."""
        px = self.vb.viewPixelSize()[0] or (2.44 / max(self.vb.width(), 1))
        dpi = self.logicalDpiX() or 96
        return px * dpi / 72.0

    # ------------------------------------------------------------------ drawing
    def _transform(self):
        if self.selected is None or self.recenter_t <= 0:
            return None
        a = self.recenter_t * self.selected
        return lambda g: (g - a) / (1 - np.conj(a) * g)

    def _extras(self, s):
        if self.selected is not None:
            g1 = self.selected if self.recenter_t <= 0 else complex(self._transform()(np.array([self.selected]))[0])
            for d in self.contrast_ds:
                c, r = geo.hyperbolic_circle(g1, d)
                s.curves.append(sc.Curve(geo.circle_points(c, r, 361), "contrast", 1.3, "dot", sc.Z_CIRCLE,
                                         "", True, f"contrast circle d = {d:g} about the selected state "
                                                   f"(centre {c:.3f} ≠ state)"))
            s.markers.append(sc.Marker(g1, "contrast", "o", True, 8, sc.Z_MARK, "selected state γ1"))
        if self.divider_u is not None:
            add_divider(s, self.divider_u, self.divider_angle, self.divider_circle)

    def redraw(self):
        if self.build is None:
            return
        pt = self.pt()
        self._last_pt = pt
        self.scene_obj = sc.render_scene(self.build, pt, self._transform(), self._extras)
        self._draw(self.scene_obj)

    def _pen(self, role, width, dash):
        col = self.theme.get(role, self.theme["text"])
        p = pg.mkPen(col, width=width)
        p.setStyle(_DASH[dash])
        p.setCosmetic(True)
        return p

    def _draw(self, s: sc.Scene):
        pi = self.plot.getPlotItem()
        pi.clear()

        self._data_curves = []
        for c in s.curves:
            item = pg.PlotCurveItem(np.real(c.pts), np.imag(c.pts), pen=self._pen(c.role, c.width, c.dash))
            item.setZValue(c.z * 10)
            if c.tooltip:
                item.setToolTip(c.tooltip)
            pi.addItem(item)
            if c.data and c.role in ("traj", "alt"):
                self._data_curves.append((c.name or c.role, np.asarray(c.pts), geo.cumulative_length_gamma(np.asarray(c.pts))))
        for mk in s.markers:
            col = self.theme.get(mk.role, self.theme["text"])
            brush = pg.mkBrush(col) if mk.filled else pg.mkBrush(self.theme["bg"])
            it = pg.ScatterPlotItem([mk.pos.real], [mk.pos.imag], symbol=_SYMBOL.get(mk.symbol, "o"),
                                    size=mk.size * 1.3, pen=pg.mkPen(col, width=1.4), brush=brush)
            it.setZValue(mk.z * 10)
            if mk.tooltip:
                it.setToolTip(mk.tooltip)
            pi.addItem(it)
        for lab in s.labels:
            col = self.theme.get(lab.role, self.theme["text"])
            anchor = ({"left": 0, "center": 0.5, "right": 1}[lab.halign], {"top": 0, "center": 0.5, "bottom": 1}[lab.valign])
            ti = pg.TextItem(lab.text, color=col, anchor=anchor,
                             fill=pg.mkBrush(self.theme["bg"]) if lab.box else None)
            f = QtGui.QFont("Segoe UI")
            f.setPointSizeF(lab.size)
            ti.setFont(f)
            ti.setPos(lab.pos.real, lab.pos.imag)
            ti.setZValue(lab.z * 10 + (5 if lab.box else 0))
            pi.addItem(ti)
        glyph = {None: "━━━", "dash": "╺ ╺ ╸", "dot": "┈┈┈"}
        items = [f"<span style='color:{self.theme.get(c.role, self.theme['text'])}'>{glyph[c.dash]}</span>&nbsp;{c.name}"
                 for c in s.curves if c.name]
        self.legend.setText("&nbsp;&nbsp;&nbsp;".join(items))
        self.notes.setText("\n".join(s.notes))
        self.notes.adjustSize()
        self.notes.move(8, max(8, self.plot.height() - self.notes.height() - 8))
        self._emit_geometry()

    # ------------------------------------------------------------------ interaction
    def _emit_geometry(self):
        c = self.vb.mapViewToScene(QtCore.QPointF(0, 0))
        e = self.vb.mapViewToScene(QtCore.QPointF(1, 0))
        c = self.plot.mapFromScene(c)
        e = self.plot.mapFromScene(e)
        self.radiusChanged.emit(float(e.x() - c.x()), float(c.x()))

    def _range_changed(self, *_):
        pt = self.pt()
        if self._last_pt is None or abs(pt - self._last_pt) > 0.08 * self._last_pt:
            self.redraw()                    # labels are re-placed for the new zoom
        else:
            self._emit_geometry()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        QtCore.QTimer.singleShot(0, self.redraw)

    def _hover(self, evt):
        pos = evt[0]
        if not self.plot.sceneBoundingRect().contains(pos):
            return
        p = self.vb.mapSceneToView(pos)
        g = complex(p.x(), p.y())
        if abs(g) >= 1:
            self.readout.hide()          # nothing to read outside the passive disk
            return
        z = complex(geo.gamma_to_z(g, self.z0))
        r = abs(g)
        lines = [f"Γ   {r:.4f} ∠ {math.degrees(math.atan2(g.imag, g.real)):7.2f}°",
                 f"Z   {z.real:9.4g} {'+' if z.imag >= 0 else '−'} j{abs(z.imag):.4g} Ω  (Z0 = {self.z0:g})",
                 f"|t| {r:.4f}   IL {(-20*math.log10(r)) if r > 0 else float('inf'):.3f} dB",
                 f"d(0,Γ) {float(geo.distance_from_center(g)):.4f}   VSWR {(1+r)/(1-r):.4g}"]
        best = None
        tol = 10 * self.vb.viewPixelSize()[0]
        for name, pts, cum in self._data_curves:
            i = int(np.argmin(np.abs(pts - g)))
            dd = abs(pts[i] - g)
            if dd < tol and (best is None or dd < best[0]):
                best = (dd, name, cum[i])
        if best:
            lines.append(f"{best[1]}: Λ = {best[2]:.4g} from the start")
        self.readout.setText("\n".join(lines))
        self.readout.adjustSize()
        self.readout.show()

    def _click(self, ev):
        if ev.button() != QtCore.Qt.LeftButton:
            return
        p = self.vb.mapSceneToView(ev.scenePos())
        g = complex(p.x(), p.y())
        if ev.double():
            self.clear_selection()
            return
        if abs(g) >= 1:
            return
        if self.recenter_t > 0:
            self.message.emit("Undo the re-centering before selecting another state.")
            return
        # snap to the nearest trajectory point if close
        tol = 12 * self.vb.viewPixelSize()[0]
        for name, pts, _ in self._data_curves:
            i = int(np.argmin(np.abs(pts - g)))
            if abs(pts[i] - g) < tol:
                g = complex(pts[i])
                break
        self.selected = g
        self.stateSelected.emit(g)
        self.redraw()

    def _anim_step(self):
        step = 0.06 if self._anim_target > self.recenter_t else -0.06
        self.recenter_t = min(1.0, max(0.0, self.recenter_t + step))
        if (step > 0 and self.recenter_t >= 1) or (step < 0 and self.recenter_t <= 0):
            self._anim.stop()
        self.redraw()
