"""Left input panel: element, design point, specification, band, measured device.

Short labels use ⓘ tooltips for explanations.
"""

from __future__ import annotations

import copy

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import analysis as A

KEEP = ("data", "device")          # objects passed through, not deep-copied


def _fmt(v):
    return "" if v is None or v != v else f"{v:.6g}"


class ValueField(QtWidgets.QWidget):
    """A number with a unit selector (stores SI values), or a drop-down for choice fields."""

    changed = QtCore.Signal()

    def __init__(self, fld: A.Field, value, unit_idx=0, placeholder="", parent=None):
        super().__init__(parent)
        self.fld = fld
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self._value = value
        if fld.choices is not None:
            self.combo = QtWidgets.QComboBox()
            self.combo.addItems(fld.choices)
            self.combo.setCurrentIndex(int(value or 0))
            self.combo.currentIndexChanged.connect(self._chosen)
            lay.addWidget(self.combo, 1)
            self.edit = None
            self.unit = QtWidgets.QComboBox()
            self.unit.setVisible(False)
            return
        self.edit = QtWidgets.QLineEdit()
        self.edit.setObjectName("num")
        self.edit.setPlaceholderText(placeholder or ("optional" if fld.optional else ""))
        lay.addWidget(self.edit, 1)
        units = A.UNITS[fld.unit]
        self.unit = QtWidgets.QComboBox()
        for name, _ in units:
            self.unit.addItem(name)
        self.unit.setCurrentIndex(unit_idx)
        self.unit.setMinimumWidth(58)
        self.unit.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.edit.setMinimumWidth(80)
        if len(units) == 1:
            self.unit.setEnabled(False)
            if not units[0][0]:
                self.unit.setVisible(False)
        lay.addWidget(self.unit)
        self._show()
        self.edit.textEdited.connect(self._edited)
        self.unit.currentIndexChanged.connect(self._show)

    def _chosen(self, i):
        self._value = float(i)
        self.changed.emit()

    def scale(self):
        return A.UNITS[self.fld.unit][self.unit.currentIndex()][1]

    def _show(self):
        if self.edit is not None and self._value == self._value:
            self.edit.setText(_fmt(None if self._value is None else self._value / self.scale()))

    def _edited(self, txt):
        txt = txt.strip().replace(",", ".")
        if not txt:
            self._value = None
        else:
            try:
                self._value = float(txt) * self.scale()
                if self.fld.integer:
                    self._value = float(int(round(self._value)))
            except (ValueError, OverflowError):
                self._value = float("nan")
        self.changed.emit()

    def value(self):
        return self._value

    def set_invalid(self, msg):
        if self.edit is None:
            return
        self.edit.setProperty("invalid", bool(msg))
        self.edit.setToolTip(msg or self.fld.help)
        self.edit.style().unpolish(self.edit)
        self.edit.style().polish(self.edit)


def info_label(text, tip):
    """A label with a small ⓘ that carries the explanation."""
    l = QtWidgets.QLabel(f"{text} <span style='color:gray'>ⓘ</span>" if tip else text)
    l.setTextFormat(QtCore.Qt.RichText)
    l.setWordWrap(True)
    if tip:
        l.setToolTip(tip)
    return l


class InputPanel(QtWidgets.QWidget):
    """Builds the form for the current template + element and emits the edited state."""

    stateChanged = QtCore.Signal(dict)
    importRequested = QtCore.Signal(str)        # 'element' or 'device'

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = A.default_state("phase")
        self.fields = {}
        self.units = {}            # remember the chosen unit per field key
        self._timer = QtCore.QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self._emit)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll)
        self.inner = None

    # ------------------------------------------------------------------ build
    def set_state(self, state):
        self.state = copy.deepcopy({k: v for k, v in state.items() if k not in KEEP})
        for k in KEEP:
            self.state[k] = state.get(k)
        self._rebuild()

    def _rebuild(self):
        st = self.state
        t = A.TEMPLATES[st["template"]]
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(7)
        title = QtWidgets.QLabel(t["name"])
        title.setObjectName("h2")
        title.setWordWrap(True)
        title.setToolTip(t["blurb"])
        lay.addWidget(title)
        self.fields = {}

        # ---- element
        if t["elements"]:
            lay.addWidget(self._section("Tuning element", A.ELEMENTS[st["element"]]["source"]))
            self.elem_combo = QtWidgets.QComboBox()
            for k in t["elements"]:
                self.elem_combo.addItem(A.ELEMENTS[k]["name"], k)
            if st.get("element") in t["elements"]:
                self.elem_combo.setCurrentIndex(t["elements"].index(st["element"]))
            self.elem_combo.currentIndexChanged.connect(self._element_changed)
            lay.addWidget(self.elem_combo)
            form = self._form()
            for f in A.ELEMENTS[st["element"]]["fields"]:
                self._add_field(form, f)
            lay.addLayout(form)
            if st["element"] == "table":
                lay.addWidget(self._table_editor())
            if st["element"] == "data":
                lay.addWidget(self._data_box("data", "coef", (0, 0)))
            if "data" in t["elements"] and st["element"] != "data":
                b = QtWidgets.QPushButton("Import element S-parameters…")
                b.setToolTip("The tuning element alone, at its own ports: one Touchstone file per bias "
                             "(or one MDIF / CSV). Drag files onto the window works too.")
                b.clicked.connect(lambda: self.importRequested.emit("element"))
                lay.addWidget(b)
            if st["element"] in ("table", "data"):
                cb = QtWidgets.QCheckBox("Monotone between points")
                cb.setToolTip("If R(q) and X(q) are monotone between the samples, Λ has a rigorous upper bound "
                              "that can exclude a design (SI E3). Otherwise the samples only give a lower estimate.")
                cb.setChecked(bool(st.get("monotone")))
                cb.toggled.connect(lambda v: self._set("monotone", v))
                lay.addWidget(cb)

        # ---- design point
        lay.addWidget(self._section("Design point"))
        form = self._form()
        self._add_top(form, A.Field("f", "Frequency", st["f"], "freq", 0,
                                    help="the frequency of the single-frequency verdict and of the chart"))
        self._add_top(form, A.Field("z0", "Chart Z0", st["z0"], "res", 0,
                                    help="reference of the chart only — budgets do not depend on it (SI S2.4)"))
        self._add_top(form, A.Field("dlam", "Tick every ΔΛ", st.get("dlam", 5.0), "none", 0,
                                    help="budget ticks on trajectories, counted from the start of the sweep (●)"))
        lay.addLayout(form)

        # ---- specification
        if t["fields"]:
            lay.addWidget(self._section("Specification"))
            form = self._form()
            for f in t["fields"]:
                self._add_field(form, f)
            lay.addLayout(form)

        # ---- band
        lo, hi = A.operating_band(st)
        lay.addWidget(self._section("Bandwidth check",
                                    "Each frequency of the band is checked on its own (Paper §X). See the Band tab."))
        form = self._form()
        self._add_top(form, A.Field("band_lo", "Band from", lo, "freq", 0), key="band", idx=0)
        self._add_top(form, A.Field("band_hi", "Band to", hi, "freq", 0), key="band", idx=1)
        vl, vh = (st.get("valid") or [None, None])
        self._add_top(form, A.Field("valid_hi", "Model valid to", vh, "freq", 0, optional=True,
                                    help="Highest frequency at which the element model (R, C, Q values) still holds. "
                                         "Nothing above it is judged."), key="valid", idx=1)
        lay.addLayout(form)

        # ---- measured device
        lay.addWidget(self._section("Measured device (optional)",
                                    "S-parameters of the whole device at each bias. Its trajectory is drawn and checked "
                                    "against the element budget (Theorem 1: device length ≤ element budget)."))
        if st.get("device") is None:
            b = QtWidgets.QPushButton("Import device S-parameters…")
            b.clicked.connect(lambda: self.importRequested.emit("device"))
            lay.addWidget(b)
        else:
            lay.addWidget(self._data_box("device", "dcoef", A.device_coef(st["device"], st), removable=True))

        self.msg = QtWidgets.QLabel("")
        self.msg.setWordWrap(True)
        self.msg.setStyleSheet("color: #ff5470;")
        lay.addWidget(self.msg)
        lay.addStretch(1)
        self.scroll.setWidget(w)
        self.inner = w

    def _form(self):
        f = QtWidgets.QFormLayout()
        f.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        f.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        f.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        f.setHorizontalSpacing(10)
        f.setVerticalSpacing(5)
        return f

    def _section(self, text, tip=""):
        l = info_label(text.upper(), tip)
        l.setObjectName("muted")
        l.setStyleSheet("font-size: 8pt; letter-spacing: 1px; margin-top: 8px;")
        return l

    def _add_field(self, form, f: A.Field):
        vf = ValueField(f, self.state["values"].get(f.key, f.default), self.units.get(f.key, 0))
        vf.unit.currentIndexChanged.connect(lambda i, k=f.key: self.units.__setitem__(k, i))
        vf.changed.connect(lambda k=f.key, vf=vf: self._field_changed(k, vf))
        form.addRow(info_label(f.label, f.help), vf)
        self.fields[f.key] = vf

    def _add_top(self, form, f: A.Field, key=None, idx=None):
        """Fields stored at the top of the state (f, z0, dlam) or in a pair (band, valid)."""
        vf = ValueField(f, f.default, self.units.get(f.key, 0))
        vf.unit.currentIndexChanged.connect(lambda i, k=f.key: self.units.__setitem__(k, i))

        def changed(vf=vf):
            v = vf.value()
            if key is None:
                self.state[f.key] = v
            else:
                pair = list(self.state.get(key) or ([None, None] if key == "valid" else list(A.operating_band(self.state))))
                pair[idx] = v
                self.state[key] = pair
            vf.set_invalid(f.validate(v))
            self._timer.start()
        vf.changed.connect(changed)
        form.addRow(info_label(f.label, f.help), vf)
        self.fields[f.key] = vf

    def _table_editor(self):
        box = QtWidgets.QWidget()
        l = QtWidgets.QVBoxLayout(box)
        l.setContentsMargins(0, 0, 0, 0)
        l.addWidget(info_label("Points: q, R, X", "one point per line: control value, resistance (Ω), reactance (Ω)"))
        ed = QtWidgets.QPlainTextEdit()
        tab = self.state.get("table") or {"q": [0, 7, 16], "r": [4.51, 3.66, 2.65], "x": [-11.88, -49.89, -101.63]}
        self.state["table"] = tab
        ed.setPlainText(tab["text"] if "error" in tab else
                        "\n".join(f"{q:g}, {r:g}, {x:g}" for q, r, x in zip(tab["q"], tab["r"], tab["x"])))
        ed.setMinimumHeight(100)

        def parse():
            try:
                rows = [[float(v) for v in ln.replace(";", ",").split(",")] for ln in ed.toPlainText().splitlines() if ln.strip()]
                if not rows or any(len(row) != 3 for row in rows):
                    raise ValueError("each line needs three numbers")
                q, r, x = zip(*[(a[0], a[1], a[2]) for a in rows])
                self.state["table"] = {"q": list(q), "r": list(r), "x": list(x)}
                self.msg.setText("")
                self._timer.start()
            except Exception:
                msg = "Table: each line needs three numbers: q, R, X"
                self.state["table"] = {"error": msg, "text": ed.toPlainText()}
                self.msg.setText(msg)
                self._timer.start()
        ed.textChanged.connect(parse)
        l.addWidget(ed)
        return box

    def _data_box(self, key, coef_key, coef, removable=False):
        box = QtWidgets.QWidget()
        l = QtWidgets.QVBoxLayout(box)
        l.setContentsMargins(0, 0, 0, 0)
        sw = self.state.get(key)
        if sw is None:
            b = QtWidgets.QPushButton("Import S-parameters…")
            b.clicked.connect(lambda: self.importRequested.emit("element"))
            l.addWidget(b)
            return box
        info = info_label(f"{len(sw.states)} states · {sw.nports}-port · {sw.f.min()/1e9:g}–{sw.f.max()/1e9:g} GHz",
                          f"bias {sw.bias.min():g} … {sw.bias.max():g}; {len(sw.f)} frequency points. "
                          "Only the file's own frequencies are judged.")
        l.addWidget(info)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(info_label("Chart shows S", "which coefficient is drawn; budgets of multiport data use the full "
                                                  "matrix metric (Paper (5), SI (S4.11))"))
        ci, cj = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for s_, v in ((ci, coef[0]), (cj, coef[1])):
            s_.setRange(1, sw.nports)
            s_.setValue(v + 1)
            row.addWidget(s_)
        ci.valueChanged.connect(lambda _: self._set(coef_key, (ci.value() - 1, cj.value() - 1)))
        cj.valueChanged.connect(lambda _: self._set(coef_key, (ci.value() - 1, cj.value() - 1)))
        row.addStretch(1)
        b = QtWidgets.QPushButton("Replace…")
        b.clicked.connect(lambda: self.importRequested.emit("device" if key == "device" else "element"))
        row.addWidget(b)
        if removable:
            r = QtWidgets.QPushButton("Remove")
            r.clicked.connect(lambda: (self.state.__setitem__(key, None), self._rebuild(), self._timer.start()))
            row.addWidget(r)
        l.addLayout(row)
        return box

    # ------------------------------------------------------------------ edits
    def _element_changed(self, i):
        k = self.elem_combo.itemData(i)
        if k == "data" and self.state.get("data") is None:
            self.importRequested.emit("element")
            return
        self.state["element"] = k
        for f in A.ELEMENTS[k]["fields"]:
            self.state["values"].setdefault(f.key, f.default)
        self._rebuild()
        self._timer.start()

    def _field_changed(self, key, vf):
        v = vf.value()
        self.state["values"][key] = v
        vf.set_invalid(vf.fld.validate(v))
        self._timer.start()

    def _set(self, key, v):
        self.state[key] = v
        self._timer.start()

    def _emit(self):
        st = self.state
        if st["element"] == "data" and st.get("data") is not None and st.get("f") is not None and np.isfinite(st["f"]):
            sw = st["data"]
            fi = int(np.argmin(np.abs(sw.f - (st.get("f") or sw.f[0]))))
            st["f"] = float(sw.f[fi])
        self.stateChanged.emit(st)

    def show_errors(self, errors):
        self.msg.setText("\n".join("• " + e for e in errors))
