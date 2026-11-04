"""Rulers below the Λ-chart (SI Table S1, Note S17.2).

Left set: linear in radius, same length as the chart radius; right set: linear in d over
0–12.  Non-applicable left rulers are greyed and the reading line never crosses them.
"""

from __future__ import annotations

import math

from PySide6 import QtCore, QtGui, QtWidgets

from ..core import rulers as ru

ROW_H = 40
TOP = 22


def _fmt_tick(key, v):
    if key == "K":
        e = int(round(math.log10(v)))
        sup = str(e).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return "1" if e == 0 else ("10" if e == 1 else f"10{sup}")
    return f"{v:g}"


class RulersWidget(QtWidgets.QWidget):
    dividerChanged = QtCore.Signal(object)   # radius u or None
    distanceChanged = QtCore.Signal(object)  # d or None

    def __init__(self, theme, parent=None):
        super().__init__(parent)
        self.theme = theme
        self.quantity = ru.PlottedQuantity.OUTPUT
        self.L = 300.0                 # px = chart radius
        self.left_x0 = 110.0
        self.right_x0 = 0.0
        self.u = None                  # divider radius
        self.d = None                  # right marker distance
        self.d_source = ""             # text: where d comes from
        self.keys_read = None
        self.carry = False             # carry divider reading of d(0,γ) to the right rulers
        self.setMinimumHeight(TOP + 5 * ROW_H + 10)
        self.setMouseTracking(True)
        self._drag = None

    # ------------------------------------------------------------------ api
    def set_theme(self, theme):
        self.theme = theme
        self.update()

    def set_quantity(self, label):
        self.quantity = ru.PlottedQuantity.MATCH if "match" in label else ru.PlottedQuantity.OUTPUT
        self.keys_read = None
        self.update()

    def set_geometry(self, radius_px, center_x):
        """Keep the left rulers exactly as long as the chart radius (SI Fig. S1)."""
        self.L = max(80.0, radius_px)
        self.update()

    def set_divider(self, u, keys=None):
        self.u = None if u is None else min(max(u, 0.0), 0.99999)
        if keys is not None:
            self.keys_read = keys
        if self.carry and self.u is not None:
            self.d = 2 * math.atanh(self.u)
            self.d_source = "carried from d(0,γ)"
        self.update()

    def set_distance(self, d, source=""):
        self.d = d
        self.d_source = source
        self.update()

    def default_keys(self):
        return ["loss", "l360"] if self.quantity is ru.PlottedQuantity.OUTPUT else ["vswr", "loss"]

    # ------------------------------------------------------------------ geometry
    def _layout(self):
        w = self.width()
        label_w = 100
        gap = 40
        L = min(self.L, (w - 2 * label_w - gap - 30) / 2)
        self.left_x0 = label_w + 6
        self.right_x0 = self.left_x0 + L + gap + label_w
        return L

    def _row_y(self, i):
        return TOP + i * ROW_H + 18

    # ------------------------------------------------------------------ painting
    def paintEvent(self, ev):
        L = self._layout()
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        t = self.theme
        p.fillRect(self.rect(), QtGui.QColor(t["bg"]))
        small = QtGui.QFont("Segoe UI", 7)
        lab_font = QtGui.QFont("Segoe UI", 8)
        order = ru.left_layout(self.quantity)
        keys = self.keys_read or self.default_keys()
        # header
        p.setFont(lab_font)
        p.setPen(QtGui.QColor(t["muted"]))
        p.drawText(QtCore.QRectF(self.left_x0, 0, L, 16), QtCore.Qt.AlignLeft,
                   f"radius rulers ({self.quantity.value})")
        p.drawText(QtCore.QRectF(self.right_x0, 0, L, 16), QtCore.Qt.AlignLeft, "distance rulers (two states, 0–12)")
        # left rulers
        for i, key in enumerate(order):
            r = ru.ruler(key)
            ok = r.applies(self.quantity)
            col = QtGui.QColor(t["ruler"][key] if ok else t["grey"])
            self._draw_ruler(p, key, r, ru.left_label(key, self.quantity), self.left_x0, L, self._row_y(i), col, small, lab_font)
        # right rulers
        for i, r in enumerate(ru.RIGHT_RULERS):
            col = QtGui.QColor(t["ruler"][r.key])
            self._draw_ruler(p, r.key, r, r.label, self.right_x0, L, self._row_y(i), col, small, lab_font)
        # divider line on the left set: from the bottom row up to the highest ruler read
        if self.u is not None:
            try:
                crossed = ru.reading_line_extent(keys, self.quantity)
            except ValueError:
                crossed = ["d0"]
            top_i = order.index(crossed[0])
            x = self.left_x0 + self.u * L
            pen = QtGui.QPen(QtGui.QColor(t["spec"]), 1.4, QtCore.Qt.DashLine)
            p.setPen(pen)
            p.drawLine(QtCore.QPointF(x, self._row_y(top_i) - 6), QtCore.QPointF(x, self._row_y(len(order) - 1) + 10))
            # arrow from the ruler origin (dividers set from the left end)
            y_arrow = self._row_y(len(order) - 1) + 14
            p.setPen(QtGui.QPen(QtGui.QColor(t["spec"]), 1.4))
            p.drawLine(QtCore.QPointF(self.left_x0, y_arrow), QtCore.QPointF(x, y_arrow))
            for k in crossed:
                if k in keys:
                    self._readout(p, x, self._row_y(order.index(k)), self._reading(k, self.u), t["spec"], small)
        # right marker: one distance d spans all right rulers (all are functions of d)
        if self.d is not None and math.isfinite(self.d):
            u = min(self.d / ru.D_MAX, 1.0)
            x = self.right_x0 + u * L
            p.setPen(QtGui.QPen(QtGui.QColor(t["contrast"]), 1.4, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(x, self._row_y(0) - 10), QtCore.QPointF(x, self._row_y(4) + 10))
            for i, r in enumerate(ru.RIGHT_RULERS):
                self._readout(p, x, self._row_y(i), self._reading(r.key, u), t["contrast"], small)
            if self.d > ru.D_MAX:
                p.setPen(QtGui.QColor(t["warn"]))
                p.drawText(QtCore.QPointF(self.right_x0, self._row_y(4) + 26), f"d = {self.d:.3g} is beyond the printed 0–12 range")
        p.end()

    def _draw_ruler(self, p, key, r, label, x0, L, y, col, small, lab_font):
        p.setPen(QtGui.QPen(col, 1.2))
        p.drawLine(QtCore.QPointF(x0, y), QtCore.QPointF(x0 + L, y))
        p.setFont(lab_font)
        p.drawText(QtCore.QRectF(x0 - 104, y - 9, 98, 18), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, label)
        p.setFont(small)
        fm = QtGui.QFontMetrics(small)
        last_right = -1e9
        for v in r.major:
            u = float(ru.position(key, v))
            if not 0 <= u <= 1:
                continue
            x = x0 + u * L
            p.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x, y - 5))
            txt = _fmt_tick(key, v)
            tw = fm.horizontalAdvance(txt)
            if x - tw / 2 < last_right + 3:      # tick labels never overlap: keep the tick, drop the label
                continue
            last_right = x + tw / 2
            p.drawText(QtCore.QRectF(x - 20, y - 18, 40, 12), QtCore.Qt.AlignHCenter | QtCore.Qt.AlignBottom, txt)
        for v in r.minor:
            u = float(ru.position(key, v))
            if 0 <= u <= 1:
                x = x0 + u * L
                p.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x, y - 3))

    @staticmethod
    def _sci(v):
        """2.18×10⁴ instead of 2.178e+04 (readable numbers)."""
        if abs(v) < 1e4:
            return f"{v:.4g}"
        e = int(math.floor(math.log10(abs(v))))
        sup = str(e).translate(str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"))
        return f"{v / 10 ** e:.3g}×10{sup}"

    def _reading(self, key, u):
        v = float(ru.value_at(key, u))
        if key in ("loss", "ml"):
            return f"{v:.3g} dB"
        if key == "K":
            return f"K = {self._sci(v)}"
        if key == "rc":
            return f"r_c = {v:.5f}"
        if key == "kappa":
            return f"κ = {v:.4g}"
        if key in ("d", "d0"):
            return f"d = {v:.4g}"
        if key == "l360":
            return f"Λ360 = {v:.4g}"
        if key == "vswr":
            return f"VSWR {v:.4g}"
        return f"{v:.4g}"

    def _readout(self, p, x, y, text, colour, font):
        """Readout boxes sit in the gap below the ruler line, never on ruler labels."""
        p.setFont(font)
        fm = QtGui.QFontMetrics(font)
        w = fm.horizontalAdvance(text) + 8
        x0 = x + 4 if x + 4 + w < self.width() - 4 else x - 4 - w   # flip left near the right edge
        rect = QtCore.QRectF(x0, y + 3, w, fm.height() + 2)
        p.setPen(QtGui.QPen(QtGui.QColor(colour), 1))
        p.setBrush(QtGui.QColor(self.theme["bg"]))
        p.drawRoundedRect(rect, 3, 3)
        p.drawText(rect, QtCore.Qt.AlignCenter, text)
        p.setBrush(QtCore.Qt.NoBrush)

    # ------------------------------------------------------------------ mouse (dividers)
    def mousePressEvent(self, ev):
        L = self._layout()
        x = ev.position().x()
        if self.left_x0 - 5 <= x <= self.left_x0 + L + 5:
            self._drag = "left"
        elif self.right_x0 - 5 <= x <= self.right_x0 + L + 5:
            self._drag = "right"
        self.mouseMoveEvent(ev)

    def mouseMoveEvent(self, ev):
        if not self._drag or not (ev.buttons() & QtCore.Qt.LeftButton):
            return
        L = self._layout()
        x = ev.position().x()
        if self._drag == "left":
            u = min(max((x - self.left_x0) / L, 0.0), 0.99999)
            self.set_divider(u)
            self.dividerChanged.emit(u)
        else:
            u = min(max((x - self.right_x0) / L, 0.0), 1.0)
            self.set_distance(u * ru.D_MAX, "set by hand")
            self.distanceChanged.emit(self.d)

    def mouseReleaseEvent(self, ev):
        self._drag = None

    def mouseDoubleClickEvent(self, ev):
        self.set_divider(None)
        self.dividerChanged.emit(None)
