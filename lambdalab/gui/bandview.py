"""Band tab: per-frequency necessary conditions over the operating band (Paper §X)."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .. import band as B


class Collapsible(QtWidgets.QWidget):
    """A 'Details ▸' toggle that shows or hides its content (keeps the screen quiet)."""

    def __init__(self, title="Details", parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.btn = QtWidgets.QToolButton()
        self.btn.setText(f"{title} ▸")
        self.btn.setCheckable(True)
        self.btn.setStyleSheet("QToolButton { border: none; padding: 2px; }")
        self.btn.toggled.connect(self._toggle)
        self.title = title
        lay.addWidget(self.btn, 0, QtCore.Qt.AlignLeft)
        self.body = QtWidgets.QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(QtCore.Qt.RichText)
        self.body.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.body.setVisible(False)
        lay.addWidget(self.body)

    def _toggle(self, on):
        self.body.setVisible(on)
        self.btn.setText(f"{self.title} {'▾' if on else '▸'}")

    def set_html(self, html):
        self.body.setText(html)
        self.setVisible(bool(html))


class LogAxis(pg.AxisItem):
    """Log axis labelled 1, 2, 5 × 10ⁿ in plain numbers (no crowded minor labels)."""

    def tickValues(self, minVal, maxVal, size):
        lo, hi = math.floor(minVal), math.ceil(maxVal)
        span = maxVal - minVal
        mults = (1, 2, 5) if span < 2.5 else ((1, 3) if span < 4 else (1,))
        major = [math.log10(m * 10 ** e) for e in range(lo, hi + 1) for m in mults]
        minor = [math.log10(m * 10 ** e) for e in range(lo, hi + 1) for m in range(2, 10) if m not in mults]
        inside = lambda vs: [v for v in vs if minVal <= v <= maxVal]
        return [(None, inside(major)), (None, inside(minor))]

    def tickStrings(self, values, scale, spacing):
        return [f"{10 ** v:.6g}" for v in values]


def _rgba(hexcol, a):
    c = QtGui.QColor(hexcol)
    c.setAlpha(a)
    return c


class BandView(QtWidgets.QWidget):
    def __init__(self, theme, parent=None):
        super().__init__(parent)
        self.theme = theme
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.head = QtWidgets.QLabel()
        self.head.setWordWrap(True)
        self.head.setStyleSheet("font-size: 12pt; font-weight: 600;")
        lay.addWidget(self.head)
        self.sub = QtWidgets.QLabel()
        self.sub.setWordWrap(True)
        self.sub.setObjectName("muted")
        lay.addWidget(self.sub)
        self.p1 = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom"), "left": LogAxis("left")})
        self.p1.setLogMode(True, True)
        self.p1.showGrid(True, True, 0.12)
        self.p1.setLabel("bottom", "frequency (GHz)")
        self.p1.setMenuEnabled(False)
        self.leg = self.p1.addLegend(offset=(-10, 10))
        lay.addWidget(self.p1, 3)
        self.p2 = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom")})
        self.p2.setLogMode(True, False)
        self.p2.showGrid(True, True, 0.12)
        self.p2.setLabel("left", "use of resource (%)")
        self.p2.setLabel("bottom", "frequency (GHz)")
        self.p2.setMenuEnabled(False)
        self.p2.setXLink(self.p1)
        lay.addWidget(self.p2, 1)
        key = QtWidgets.QLabel()
        key.setTextFormat(QtCore.Qt.RichText)
        self.key = key
        lay.addWidget(key)
        self.details = Collapsible("Details")
        lay.addWidget(self.details)

    def set_theme(self, theme):
        self.theme = theme

    def show_analysis(self, an, no_element=False):
        t = self.theme
        for p in (self.p1, self.p2):
            p.clear()
            p.setBackground(t["bg"])
        bc = an.band if an is not None and not an.errors else None
        self.key.setText(f"<span style='color:{t['ok']}'>■</span> not excluded &nbsp;&nbsp;"
                         f"<span style='color:{t['bad']}'>■</span> excluded &nbsp;&nbsp;"
                         f"<span style='color:{t['warn']}'>■</span> not decided (lower estimate) &nbsp;&nbsp;"
                         f"<span style='color:{t['muted']}'>┊</span> band edges")
        if bc is None:
            self.head.setText("No band check for this case")
            self.head.setStyleSheet(f"font-size: 12pt; font-weight: 600; color: {t['muted']};")
            why = ("This element has no frequency model (two fixed impedances or a table). Choose a model, or import "
                   "S-parameters, to check a band.") if an is not None and not an.errors else "Fix the inputs first."
            if no_element:
                why = "This template takes budgets as numbers; check the band of an element in the ‘Element budget only’ device."
            self.sub.setText(why)
            self.details.set_html("")
            return
        statuses = set(bc.status)
        col = t["ok"] if statuses == {B.OK} and not bc.other_failures else (
            t["bad"] if (B.EXCLUDED in statuses or bc.other_failures) else t["warn"])
        if not bc.has_requirement:
            col = t["text"]
        self.head.setText(bc.headline())
        self.head.setStyleSheet(f"font-size: 12pt; font-weight: 600; color: {col};")
        self.sub.setText(f"{bc.rule} vs frequency. " if bc.other_failures and bc.rule else "")
        self.sub.setToolTip(B.CAVEAT)
        fp = np.asarray(bc.f_plot) / 1e9
        lo, hi = bc.band
        # shaded status regions inside the band
        for iv in bc.intervals:
            c = {B.OK: t["ok"], B.EXCLUDED: t["bad"], B.UNDECIDED: t["warn"]}.get(iv.status)
            if bc.other_failures:
                c = t["bad"]
            if c:
                for p in (self.p1, self.p2):
                    reg = pg.LinearRegionItem(values=(math.log10(iv.f1 / 1e9), math.log10(max(iv.f2, iv.f1 * 1.0001) / 1e9)),
                                              movable=False, brush=pg.mkBrush(_rgba(c, 38)),
                                              pen=pg.mkPen(_rgba(c, 0)))
                    reg.setZValue(-10)
                    p.addItem(reg)
        for edge in (lo, hi):
            for p in (self.p1, self.p2):
                p.addItem(pg.InfiniteLine(math.log10(edge / 1e9), angle=90,
                                          pen=pg.mkPen(t["muted"], width=1, style=QtCore.Qt.DashLine)))
        if bc.valid[1]:
            for p in (self.p1, self.p2):
                p.addItem(pg.InfiniteLine(math.log10(bc.valid[1] / 1e9), angle=90,
                                          pen=pg.mkPen(t["bad"], width=1.2, style=QtCore.Qt.DotLine),
                                          label="model limit", labelOpts={"color": t["muted"], "position": 0.92}))
        self.p1.setLabel("left", bc.ylabel)
        res = np.asarray(bc.res_plot, dtype=float)
        good = np.isfinite(res) & (res > 0)
        sym = "o" if bc.discrete else None
        self.p1.plot(fp[good], res[good], pen=pg.mkPen(t["traj"], width=2), symbol=sym, symbolSize=5,
                     symbolBrush=t["traj"], name=f"element ({bc.kind})")
        if bc.req_plot is not None:
            req = np.asarray(bc.req_plot, dtype=float)
            okr = np.isfinite(req) & (req > 0)
            self.p1.plot(fp[okr], req[okr], pen=pg.mkPen(t["reach"], width=2, style=QtCore.Qt.DashLine),
                         name=bc.req_label)
            with np.errstate(divide="ignore", invalid="ignore"):
                u = np.where(good & okr, 100 * req / res, np.nan)
            self.p2.plot(fp, u, pen=pg.mkPen(t["accent"], width=2))
            self.p2.addItem(pg.InfiniteLine(100, angle=0, pen=pg.mkPen(t["bad"], width=1, style=QtCore.Qt.DashLine)))
            finite = u[np.isfinite(u)]
            if finite.size:
                self.p2.setYRange(0, min(max(110, float(np.nanmax(finite)) * 1.05), 400))
        if bc.device is not None and len(bc.device["f"]):
            self.p1.plot(np.asarray(bc.device["f"]) / 1e9, bc.device["lam"], pen=None, symbol="d", symbolSize=8,
                         symbolBrush=t["device"], symbolPen=t["device"], name=bc.device["label"])
        rows = []
        for iv in bc.intervals:
            word = {B.OK: "not excluded", B.EXCLUDED: "excluded", B.UNDECIDED: "not decided"}[iv.status]
            rows.append(f"<tr><td>{B.fmt_f(iv.f1)} – {B.fmt_f(iv.f2)}</td><td>&nbsp;&nbsp;{word}</td></tr>")
        html = ""
        if rows:
            html += "<b>Intervals</b><table>" + "".join(rows) + "</table><br>"
        if bc.worst:
            w = bc.worst
            html += (f"Tightest frequency: {B.fmt_f(w['f'])} — the requirement is {100*w['u']:.0f} % of the resource.<br>")
        for n in bc.notes:
            html += f"• {n}<br>"
        html += f"<br><i>{B.CAVEAT}</i>"
        self.details.set_html(html)
