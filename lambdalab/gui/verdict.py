"""Right panel: verdict card (compact; details on demand) and the imported-data tab."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .. import band as B
from ..core import rules as R
from .bandview import Collapsible


def _num(v, unit=""):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, float) and math.isinf(v):
        return "∞" if v > 0 else "−∞"
    if unit == "s":
        return f"{v*1e12:.4g} ps"
    s = f"{v:.4g}"
    return f"{s} {unit}".strip() if unit not in ("Λ", "d", "κ²", "Λ1Λ2", "|t|") else s


class VerdictCard(QtWidgets.QFrame):
    showBand = QtCore.Signal()

    def __init__(self, theme, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.theme = theme
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)
        self.badge = QtWidgets.QLabel("—")
        self.badge.setAlignment(QtCore.Qt.AlignCenter)
        self.badge.setWordWrap(True)
        lay.addWidget(self.badge)
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("font-size: 10.5pt;")
        lay.addWidget(self.summary)
        self.band_btn = QtWidgets.QPushButton("")
        self.band_btn.setStyleSheet("text-align: left; padding: 6px 8px;")
        self.band_btn.setToolTip("Open the Band tab")
        self.band_btn.clicked.connect(self.showBand.emit)
        lay.addWidget(self.band_btn)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Rule", "Verdict"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        self.table.setWordWrap(True)
        self.table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.table.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustToContents)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setToolTip("Hover a row for its equation")
        lay.addWidget(self.table)
        self.details = Collapsible("Details")
        lay.addWidget(self.details)
        row = QtWidgets.QHBoxLayout()
        self.copy_btn = QtWidgets.QPushButton("Copy results")
        self.copy_btn.setToolTip("Copy all results as a tab-separated table")
        self.copy_btn.clicked.connect(self.copy_table)
        row.addWidget(self.copy_btn)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)
        self._an = None

    def set_theme(self, theme):
        self.theme = theme
        if self._an:
            self.show_analysis(self._an)

    def show_analysis(self, an):
        self._an = an
        t = self.theme
        if an.errors:
            self._badge("CHECK INPUTS", t["warn"])
            self.summary.setText("\n".join("• " + e for e in an.errors))
            self.table.setRowCount(0)
            self.band_btn.setVisible(False)
            self.details.set_html("")
            return
        rep = an.report
        v = rep.verdict
        if v == R.EXCLUDED:
            self._badge("EXCLUDED", t["bad"], "for this element model, in any passive topology")
        elif v == R.NOT_EXCLUDED:
            self._badge("NOT EXCLUDED", t["ok"], "at the design frequency")
        elif v == R.INCONCLUSIVE:
            self._badge("NOT DECIDED", t["warn"], "only a lower estimate of the budget")
        else:
            self._badge("LIMITS", t["accent"], "floors for this element")
        self.summary.setText(an.summary)
        bc = an.band
        if bc is not None and bc.has_requirement:
            st = set(bc.status)
            col = t["ok"] if st == {B.OK} and not bc.other_failures else (
                t["bad"] if (B.EXCLUDED in st or bc.other_failures) else t["warn"])
            lo, hi = bc.band
            short = {frozenset({B.OK}): "not excluded anywhere", frozenset({B.EXCLUDED}): "excluded everywhere",
                     frozenset({B.UNDECIDED}): "not decided"}.get(frozenset(st), "partly excluded")
            if bc.other_failures:
                short = "excluded everywhere"
            elif not len(bc.f):
                short = "not judged"
            elif bc.discrete:
                short = f"{len(bc.f)} samples checked"
            elif not bc.covers_band:
                short = "valid portion checked"
            self.band_btn.setText(f"Band {B.fmt_f(lo)}–{B.fmt_f(hi)}:  {short}   ›")
            self.band_btn.setToolTip(bc.headline())
            self.band_btn.setStyleSheet(f"text-align: left; padding: 6px 8px; color: {col}; border-color: {col};")
            self.band_btn.setVisible(True)
        else:
            self.band_btn.setVisible(False)
        self.table.setRowCount(len(rep.results))
        for i, r in enumerate(rep.results):
            if r.available is not None:
                nums = f"needs {_num(r.required, r.unit)} · has {_num(r.available, r.unit)}"
                if r.utilization is not None:
                    nums += " · u " + (f"{100*r.utilization:.0f} %" if r.utilization >= 0.01 else "< 1 %")
            else:
                nums = f"{_num(r.required, r.unit)}"
            label = f"{r.rule}\n   {nums}"
            if r.passed is None:
                verdict = "limit"
            elif r.passed:
                verdict = "✔ not excluded"
            else:
                verdict = "✖ excluded" if r.verdict == R.EXCLUDED else "? not decided"
            tip = r.equation + (f"\nattained by: {r.attained_by}" if r.attained_by else "") + \
                ("\n" + "\n".join(r.notes) if r.notes else "")
            for j, txt in enumerate((label, verdict)):
                it = QtWidgets.QTableWidgetItem(txt)
                it.setToolTip(tip)
                if j == 1 and r.passed is not None:
                    it.setForeground(QtGui.QColor(t["ok"] if r.passed else (t["bad"] if r.verdict == R.EXCLUDED else t["warn"])))
                self.table.setItem(i, j, it)
        self.table.resizeRowsToContents()
        html = ""
        ro = []
        if an.budget is not None:
            ro.append(f"Λ = {an.budget.value:.5g} ({an.budget.kind}; {an.budget.source})")
        for k, val in an.readouts.items():
            if not (k == "Λ" and an.budget is not None):
                ro.append(f"{k} = {val:.5g}")
        if ro:
            html += "<span style='font-family:Consolas'>" + "<br>".join(ro) + "</span><br><br>"
        html += "<br>".join("• " + n for n in rep.notes)
        if an.warnings:
            html += "<br>" + "<br>".join(f"<span style='color:{t['warn']}'>⚠ {w}</span>" for w in an.warnings)
        html += "<br><br><i>Rules are necessary conditions: “not excluded” does not promise that a circuit exists.</i>"
        self.details.set_html(html)

    def _badge(self, text, colour, sub=""):
        self.badge.setText(f"<div style='font-size:19pt; font-weight:700; letter-spacing:2px'>{text}</div>"
                           f"<div style='font-size:9pt'>{sub}</div>")
        self.badge.setStyleSheet(f"color: {colour}; border: 2px solid {colour}; border-radius: 8px; padding: 6px;")

    def table_text(self):
        an = self._an
        if not an or not an.report:
            return ""
        rows = ["Rule\tRequired\tElement/spec\tMargin\tVerdict\tEquation"]
        for r in an.report.results:
            rows.append("\t".join([r.rule, _num(r.required, r.unit), _num(r.available, r.unit),
                                   _num(r.margin, r.unit) if r.margin is not None else "—", r.verdict, r.equation]))
        rows.append("")
        rows.append(an.summary)
        if an.band is not None:
            rows.append(an.band.headline())
            for iv in an.band.intervals:
                rows.append(f"{B.fmt_f(iv.f1)}\t{B.fmt_f(iv.f2)}\t{iv.status}")
        return "\n".join(rows)

    def copy_table(self):
        QtWidgets.QApplication.clipboard().setText(self.table_text())


class DataTab(QtWidgets.QWidget):
    """Imported-data inspection: |S| versus frequency for each state and the passivity check."""

    def __init__(self, theme, parent=None):
        super().__init__(parent)
        self.theme = theme
        lay = QtWidgets.QVBoxLayout(self)
        self.which = QtWidgets.QComboBox()
        self.which.addItems(["element data", "device data"])
        self.which.currentIndexChanged.connect(lambda _: self._redraw())
        lay.addWidget(self.which)
        self.p1 = pg.PlotWidget()
        self.p1.setLabel("left", "|S| (dB)")
        self.p1.showGrid(True, True, 0.15)
        self.p2 = pg.PlotWidget()
        self.p2.setLabel("left", "σ_max(S)")
        self.p2.setLabel("bottom", "frequency (GHz)")
        self.p2.showGrid(True, True, 0.15)
        self.p2.setXLink(self.p1)
        lay.addWidget(self.p1, 2)
        lay.addWidget(self.p2, 1)
        self.info = QtWidgets.QLabel("Import data to inspect it here.")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self._sets = {}

    def show_sweeps(self, element=None, ecoef=(0, 0), device=None, dcoef=(1, 0)):
        self._sets = {0: (element, ecoef), 1: (device, dcoef)}
        if element is None and device is not None:
            self.which.setCurrentIndex(1)
        self._redraw()

    def _redraw(self):
        for p in (self.p1, self.p2):
            p.clear()
            p.setBackground(self.theme["bg"])
        sw, coef = self._sets.get(self.which.currentIndex(), (None, (0, 0)))
        for p in (self.p1, self.p2):
            p.setVisible(sw is not None)
        if sw is None:
            self.info.setText("No data imported. Use “Import element S-parameters…” or “Import device S-parameters…” "
                              "on the left, or drag files onto the window.")
            return
        coef = tuple(coef)
        f = sw.f / 1e9
        n = len(sw.states)
        warn = []
        for k, st in enumerate(sw.states):
            col = pg.intColor(k, hues=max(n, 2), values=1, maxValue=230)
            self.p1.plot(f, 20 * np.log10(np.abs(st.s[:, coef[0], coef[1]]) + 1e-300), pen=pg.mkPen(col, width=1.4))
            self.p2.plot(f, st.passivity(), pen=pg.mkPen(col, width=1.2))
            warn += st.warnings
            if st.passivity_violations(tol=1e-9):
                warn.append(f"bias {sw.bias[k]:g}: not passive (σ_max > 1)")
        self.p1.setLabel("left", f"|S{coef[0]+1}{coef[1]+1}| (dB)")
        self.p2.addItem(pg.InfiniteLine(1.0, angle=0, pen=pg.mkPen(self.theme["bad"], style=QtCore.Qt.DashLine)))
        self.info.setText(f"{n} states (bias {sw.bias.min():g} … {sw.bias.max():g}), {sw.nports}-port. "
                          + ("⚠ " + " | ".join(sorted(set(warn))) if warn else "All states passive (σ_max ≤ 1)."))
