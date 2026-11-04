"""Import dialog: files → bias table → element ports and terminations → Sweep."""

from __future__ import annotations

import os
import re

from PySide6 import QtWidgets

from ..core import touchstone as ts

EXT = (".s1p", ".s2p", ".s3p", ".s4p", ".s5p", ".s6p", ".s8p", ".ts", ".mdf", ".mdif", ".csv")


def expand_paths(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(EXT) or
                          re.search(r"\.s[1-9]\d*p$", f, re.IGNORECASE))
        else:
            out.append(p)
    return out


class ImportDialog(QtWidgets.QDialog):
    """Asks only what cannot be inferred: bias values (pre-filled from file names) and, for
    multiport files, which ports belong to the tuning element and how the others end."""

    def __init__(self, paths, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Import measured / simulated states")
        self.resize(720, 560)
        self.paths = expand_paths(paths)
        self.sweep = None
        self.sources = None
        lay = QtWidgets.QVBoxLayout(self)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["File", "Bias / state", "Ports", "Check"])
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        lay.addWidget(self.table, 1)
        self.port_box = QtWidgets.QGroupBox("Ports of the tuning element (the others are terminated)")
        self.port_lay = QtWidgets.QGridLayout(self.port_box)
        lay.addWidget(self.port_box)
        self.warn = QtWidgets.QLabel("")
        self.warn.setWordWrap(True)
        self.warn.setStyleSheet("color: #ffb43a;")
        lay.addWidget(self.warn)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._kind = "files"
        self._load()

    def _load(self):
        p0 = self.paths[0] if self.paths else ""
        low = p0.lower()
        self.datasets = []
        if low.endswith((".mdf", ".mdif")):
            self._kind = "mdif"
            sw = ts.read_mdif(p0)
            self._prefill_sweep(sw, os.path.basename(p0))
        elif low.endswith(".csv"):
            self._kind = "csv"
            sw = ts.read_states_csv(p0)
            self._prefill_sweep(sw, os.path.basename(p0))
        else:
            self._kind = "files"
            self.table.setRowCount(len(self.paths))
            warns = []
            for i, p in enumerate(self.paths):
                try:
                    ds = ts.load(p)
                    self.datasets.append(ds)
                    chk = "passive" if not ds.passivity_violations() else "NOT passive"
                    warns += [f"{os.path.basename(p)}: {w}" for w in ds.warnings]
                    ports = str(ds.nports)
                except Exception as exc:
                    self.datasets.append(None)
                    chk, ports = f"cannot read: {exc}", "—"
                b = ts.parse_bias(p)
                self.table.setItem(i, 0, QtWidgets.QTableWidgetItem(os.path.basename(p)))
                self.table.setItem(i, 1, QtWidgets.QTableWidgetItem("" if b is None else f"{b:g}"))
                self.table.setItem(i, 2, QtWidgets.QTableWidgetItem(ports))
                self.table.setItem(i, 3, QtWidgets.QTableWidgetItem(chk))
            self.warn.setText("\n".join(warns))
            n = next((d.nports for d in self.datasets if d is not None), 1)
            self._ports(n)
            self.info.setText(f"{len(self.paths)} file(s). Bias values were guessed from the file names — "
                              "check them; states are sorted by bias. One file per state.")

    def _prefill_sweep(self, sw, name):
        self._sweep_pre = sw
        self.table.setRowCount(len(sw.states))
        for i, (b, st) in enumerate(zip(sw.bias, sw.states)):
            self.table.setItem(i, 0, QtWidgets.QTableWidgetItem(f"{name} [{i+1}]"))
            self.table.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{b:g}"))
            self.table.setItem(i, 2, QtWidgets.QTableWidgetItem(str(st.nports)))
            self.table.setItem(i, 3, QtWidgets.QTableWidgetItem("passive" if not st.passivity_violations() else "NOT passive"))
        self._ports(sw.nports)
        self.info.setText(f"{len(sw.states)} states read from {name}.")

    def _ports(self, n):
        while self.port_lay.count():
            w = self.port_lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.keep_cb, self.term_cb, self.term_z = [], [], []
        for k in range(n):
            cb = QtWidgets.QCheckBox(f"port {k+1}")
            cb.setChecked(True)
            tc = QtWidgets.QComboBox()
            tc.addItems(["matched (Z0)", "open", "short", "load Z (Ω)"])
            ze = QtWidgets.QLineEdit("50+0j")
            ze.setMaximumWidth(110)
            self.port_lay.addWidget(cb, k, 0)
            self.port_lay.addWidget(QtWidgets.QLabel("if not element, terminate with"), k, 1)
            self.port_lay.addWidget(tc, k, 2)
            self.port_lay.addWidget(ze, k, 3)
            self.keep_cb.append(cb)
            self.term_cb.append(tc)
            self.term_z.append(ze)
        self.port_box.setVisible(n > 1)

    def _accept(self):
        try:
            biases = []
            for i in range(self.table.rowCount()):
                txt = (self.table.item(i, 1).text() if self.table.item(i, 1) else "").strip()
                if not txt:
                    raise ValueError(f"bias value missing in row {i+1}: enter it in the table")
                biases.append(float(txt))
            if len(set(biases)) != len(biases):
                raise ValueError("two states have the same bias value; states must be distinct")
            keep = [k for k, cb in enumerate(self.keep_cb) if cb.isChecked()]
            if not keep:
                raise ValueError("select at least one port of the tuning element")
            terms = {}
            for k, (tc, ze) in enumerate(zip(self.term_cb, self.term_z)):
                if k in keep:
                    continue
                i = tc.currentIndex()
                if i == 3:
                    z = complex(ze.text().replace(" ", "").replace("i", "j"))
                    terms[k] = [z.real, z.imag]
                else:
                    terms[k] = ["matched", "open", "short"][i]
            src = {"kind": self._kind, "paths": self.paths, "biases": biases, "keep": keep, "terminations": terms}
            if self._kind == "files":
                bad = [os.path.basename(p) for p, d in zip(self.paths, self.datasets) if d is None]
                if bad:
                    raise ValueError(f"cannot read {bad}")
                sw = ts.Sweep(biases, list(self.datasets))
                if len(keep) < sw.nports:
                    sw = sw.reduce(keep, {k: (complex(*v) if isinstance(v, list) else v) for k, v in terms.items()})
            else:
                sw = self._sweep_pre
                import numpy as np
                sw = ts.Sweep(np.array(biases), list(sw.states))
                if len(keep) < sw.nports:
                    sw = sw.reduce(keep, {k: (complex(*v) if isinstance(v, list) else v) for k, v in terms.items()})
            if len(sw.states) < 2:
                raise ValueError("at least two states are needed")
            sw.require_passive()
            self.sweep, self.sources = sw, src
            self.accept()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Import", str(exc))
