"""Λ-Lab main window."""

from __future__ import annotations

import copy
import logging

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import APP_AUTHOR, CITATION, __version__, analysis as A, project
from . import guide
from .chart import ChartWidget
from .forms import InputPanel
from .import_dialog import ImportDialog
from .rulers import RulersWidget
from .theme import DARK, LIGHT, qss
from .bandview import BandView
from .verdict import DataTab, VerdictCard

log = logging.getLogger(__name__)

CARD_ORDER = ["phase", "cell", "bit", "spst", "spdt", "filter", "multiport", "atten", "vecmod", "tuner", "pattern", "element"]


class StartPage(QtWidgets.QWidget):
    chosen = QtCore.Signal(str)
    tutorial = QtCore.Signal()
    openProject = QtCore.Signal()
    importData = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(40, 30, 40, 20)
        h = QtWidgets.QLabel("Λ-Lab")
        h.setObjectName("h1")
        h.setStyleSheet("font-size: 28pt; font-weight: 700;")
        outer.addWidget(h)
        sub = QtWidgets.QLabel("Choose a device to open a worked example. Then bring your own element and specification "
                               "to see how far the tuning budget can take you.")
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        outer.addWidget(sub)
        outer.addSpacing(14)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(10)
        for i, key in enumerate(CARD_ORDER):
            t = A.TEMPLATES[key]
            b = QtWidgets.QPushButton(f"{t['name']}\n{t['blurb']}")
            b.setObjectName("card")
            b.setCursor(QtCore.Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.chosen.emit(k))
            grid.addWidget(b, i // 3, i % 3)
        outer.addLayout(grid)
        outer.addSpacing(16)
        row = QtWidgets.QHBoxLayout()
        tb = QtWidgets.QPushButton("▶  Tutorial: the single-varactor cell, step by step (SI Figs. S2–S5)")
        tb.setObjectName("primary")
        tb.clicked.connect(self.tutorial.emit)
        row.addWidget(tb)
        ob = QtWidgets.QPushButton("Open project…")
        ob.clicked.connect(self.openProject.emit)
        row.addWidget(ob)
        ib = QtWidgets.QPushButton("Import measured data…")
        ib.clicked.connect(self.importData.emit)
        row.addWidget(ib)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(1)
        foot = QtWidgets.QLabel(f"Λ-Lab {__version__} · App made by {APP_AUTHOR}\n{CITATION}")
        foot.setObjectName("muted")
        foot.setWordWrap(True)
        outer.addWidget(foot)


class TutorialPanel(QtWidgets.QFrame):
    stepChanged = QtCore.Signal(int)
    closed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.steps = guide.tutorial_steps()
        self.i = 0
        lay = QtWidgets.QVBoxLayout(self)
        self.title = QtWidgets.QLabel()
        self.title.setObjectName("h2")
        self.text = QtWidgets.QLabel()
        self.text.setWordWrap(True)
        lay.addWidget(self.title)
        lay.addWidget(self.text)
        row = QtWidgets.QHBoxLayout()
        self.back = QtWidgets.QPushButton("◀ Back")
        self.next = QtWidgets.QPushButton("Next ▶")
        self.next.setObjectName("primary")
        close = QtWidgets.QPushButton("Close tutorial")
        self.back.clicked.connect(lambda: self.go(self.i - 1))
        self.next.clicked.connect(lambda: self.go(self.i + 1))
        close.clicked.connect(self.closed.emit)
        row.addWidget(self.back)
        row.addWidget(self.next)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)

    def go(self, i):
        self.i = max(0, min(len(self.steps) - 1, i))
        s = self.steps[self.i]
        self.title.setText(f"{s['title']}   ({self.i + 1}/{len(self.steps)})")
        self.text.setText(s["text"])
        self.back.setEnabled(self.i > 0)
        self.next.setEnabled(self.i < len(self.steps) - 1)
        self.stepChanged.emit(self.i)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Λ-Lab — passive reconfigurable device limits")
        QtWidgets.QApplication.setFont(QtGui.QFont("Segoe UI", 9))
        self.resize(1560, 980)
        self.setAcceptDrops(True)
        self.theme = LIGHT
        self.state = A.default_state("phase")
        self.sources = None
        self.analysis = None
        self.history, self.hpos = [], -1
        self._restoring = False
        self.project_path = None

        self.stack = QtWidgets.QStackedWidget()
        self.setCentralWidget(self.stack)
        self.start = StartPage()
        self.start.chosen.connect(self.open_template)
        self.start.tutorial.connect(self.start_tutorial)
        self.start.openProject.connect(self.open_project)
        self.start.importData.connect(lambda: self.import_data(None, None))
        self.stack.addWidget(self.start)
        self.stack.addWidget(self._workspace())
        self._menus()
        self.setStatusBar(QtWidgets.QStatusBar())
        self.apply_theme(LIGHT)

    # ------------------------------------------------------------------ layout
    def _workspace(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(6, 6, 0, 6)
        home = QtWidgets.QPushButton("◀ All devices")
        home.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        ll.addWidget(home)
        self.inputs = InputPanel()
        self.inputs.stateChanged.connect(self.on_state)
        self.inputs.importRequested.connect(lambda role: self.import_data(None, role))
        ll.addWidget(self.inputs, 1)
        left.setMinimumWidth(390)
        split.addWidget(left)

        self.center_tabs = QtWidgets.QTabWidget()
        center = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(center)
        cl.setContentsMargins(6, 6, 6, 6)
        bar = QtWidgets.QHBoxLayout()
        self.plotted_lbl = QtWidgets.QLabel()
        self.plotted_lbl.setObjectName("muted")
        bar.addWidget(self.plotted_lbl)
        bar.addStretch(1)
        for text, slot, tip in (("Reset view", lambda: self.chart.reset_view(), "Zoom with the wheel, pan by dragging"),
                                ("Re-center ⟲", lambda: self.chart.toggle_recenter(),
                                 "Animate the Möbius map γ ↦ (γ−γ1)/(1−γ1*γ) taking the selected state to the centre "
                                 "(what a lossless matching network does; Paper §VI)"),
                                ("Clear selection", lambda: self.chart.clear_selection(), "Or double-click the chart")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            bar.addWidget(b)
        bar.addWidget(QtWidgets.QLabel("contrast d:"))
        self.cd_edit = QtWidgets.QLineEdit("0.5, 1, 1.5")
        self.cd_edit.setMinimumWidth(110)
        self.cd_edit.setToolTip("Hyperbolic circles drawn about the clicked state (SI eq. (S2.7))")
        self.cd_edit.editingFinished.connect(self._contrast_ds)
        bar.addWidget(self.cd_edit)
        cl.addLayout(bar)
        self.chart = ChartWidget(self.theme)
        self.chart.message.connect(lambda t: self.statusBar().showMessage(t, 5000))
        self.chart.stateSelected.connect(self._selected)
        cl.addWidget(self.chart, 1)
        self.rulers = RulersWidget(self.theme)
        self.chart.radiusChanged.connect(self.rulers.set_geometry)
        self.rulers.dividerChanged.connect(self.chart.set_divider)
        self.rulers.setToolTip("Drag on the left rulers to transfer a radius (dividers); drag on the right rulers to set "
                               "a distance d. Double-click clears. On the chart: click a state for contrast circles.")
        cl.addWidget(self.rulers)
        self.tutorial = TutorialPanel()
        self.tutorial.setVisible(False)
        self.tutorial.stepChanged.connect(self._tutorial_step)
        self.tutorial.closed.connect(self.stop_tutorial)
        cl.addWidget(self.tutorial)
        self.band_view = BandView(self.theme)
        self.center_tabs.addTab(center, "Λ-chart")
        self.center_tabs.addTab(self.band_view, "Band")
        split.addWidget(self.center_tabs)

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.card = VerdictCard(self.theme)
        self.card.showBand.connect(lambda: self.center_tabs.setCurrentIndex(1))
        right.addWidget(self.card)
        self.tabs = QtWidgets.QTabWidget()
        self.data_tab = DataTab(self.theme)
        self.guide_lbl = QtWidgets.QLabel()
        self.guide_lbl.setWordWrap(True)
        self.guide_lbl.setAlignment(QtCore.Qt.AlignTop)
        gs = QtWidgets.QScrollArea()
        gs.setWidgetResizable(True)
        gs.setWidget(self.guide_lbl)
        self.tabs.addTab(self.data_tab, "Imported data")
        self.tabs.addTab(gs, "Guide")
        right.addWidget(self.tabs)
        right.setSizes([640, 300])
        right.setMinimumWidth(440)
        split.addWidget(right)
        split.setSizes([380, 760, 460])
        split.setStretchFactor(1, 1)
        return split

    def _menus(self):
        mb = self.menuBar()
        f = mb.addMenu("&File")
        self._act(f, "New (choose device)…", lambda: self.stack.setCurrentIndex(0), "Ctrl+N")
        self._act(f, "Open project…", self.open_project, "Ctrl+O")
        self._act(f, "Save project", self.save_project, "Ctrl+S")
        self._act(f, "Save project as…", lambda: self.save_project(True), "Ctrl+Shift+S")
        f.addSeparator()
        self._act(f, "Import Touchstone / MDIF / CSV…", lambda: self.import_data(), "Ctrl+I")
        f.addSeparator()
        self._act(f, "Export chart (PDF / SVG / PNG 600 dpi)…", self.export_chart, "Ctrl+E")
        self._act(f, "Export analysis (PDF)…", self.export_report, "Ctrl+R")
        self._act(f, "Export results and trajectory (CSV)…", self.export_csv)
        f.addSeparator()
        self._act(f, "Quit", self.close, "Ctrl+Q")
        e = mb.addMenu("&Edit")
        self._act(e, "Undo", self.undo, "Ctrl+Z")
        self._act(e, "Redo", self.redo, "Ctrl+Y")
        self._act(e, "Copy results as table", lambda: self.card.copy_table(), "Ctrl+Shift+C")
        v = mb.addMenu("&View")
        self._act(v, "Light theme", lambda: self.apply_theme(LIGHT))
        self._act(v, "Dark theme", lambda: self.apply_theme(DARK))
        self._act(v, "Reset chart view", lambda: self.chart.reset_view(), "Ctrl+0")
        ex = mb.addMenu("E&xamples")
        for key, label in (("E1", "E1 — analog reflection-type phase shifter (Burdin et al.)"),
                           ("E2", "E2 — single-varactor cell (Abeywickrama et al.)"),
                           ("E3", "E3 — one-bit varactor RIS (Pei et al.)"),
                           ("E4", "E4 — two-bit PIN RIS (Dai et al.)"),
                           ("E6", "E6 — antenna tuner (parametric)"),
                           ("E7", "E7 — tunable-dielectric phase shifter (parametric)")):
            self._act(ex, label, lambda _=False, k=key: self.load_example(k))
        h = mb.addMenu("&Help")
        self._act(h, "Tutorial (SI Figs. S2–S5)", self.start_tutorial, "F1")
        self._act(h, "Keyboard shortcuts", self.show_shortcuts)
        self._act(h, "About / How to cite", self.about)

    def _act(self, menu, text, slot, shortcut=None):
        a = QtGui.QAction(text, self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    # ------------------------------------------------------------------ theme
    def apply_theme(self, theme):
        self.theme = theme
        self.setStyleSheet(qss(theme))
        for w in (self.card, self.band_view, self.data_tab):
            w.theme = theme
        self.chart.apply_theme(theme)
        self.rulers.set_theme(theme)
        if self.analysis:
            self._show(self.analysis)

    # ------------------------------------------------------------------ state flow
    def open_template(self, key):
        self.stop_tutorial()
        st = A.default_state(key)
        if self.state.get("data") is not None and "data" in A.TEMPLATES[key]["elements"]:
            st["element"] = "data"
            st["data"] = self.state["data"]
            st["_sources"] = self.state.get("_sources")
        self.set_state(st)
        self.stack.setCurrentIndex(1)

    def load_example(self, key):
        self.stop_tutorial()
        st = A.apply_example(A.default_state(A.EXAMPLES[key]["template"]), key)
        self.set_state(st)
        self.stack.setCurrentIndex(1)

    def set_state(self, st):
        st = dict(st)
        if st.get("data") is None:
            self.sources = None
            st.pop("_sources", None)
        elif "_sources" in st:
            self.sources = st["_sources"]
        else:
            st["_sources"] = self.sources
        self.inputs.set_state(st)
        self.on_state(self.inputs.state)

    def on_state(self, st):
        self.state = st
        try:
            an = A.analyze(st)
        except Exception as exc:
            log.exception("analysis failed")
            self.statusBar().showMessage(f"Analysis error: {exc}", 8000)
            from .. import scene as sc
            from ..analysis.result import Analysis
            an = Analysis(None, lambda pt: sc.base_scene(pt), errors=[str(exc)])
        self.analysis = an
        self.inputs.show_errors(an.errors)
        self._show(an)
        self._push_history(st)

    def _show(self, an):
        def reading(key, scale=1):
            x = self.state.get(key)
            return f"{x / scale:g}" if isinstance(x, (int, float)) and np.isfinite(x) else "—"
        z0 = self.state.get("z0")
        z0 = z0 if isinstance(z0, (int, float)) and np.isfinite(z0) and z0 > 0 else 50.0
        self.plotted_lbl.setText(f"plotted: {an.plotted}  ·  Z0 = {reading('z0')} Ω  ·  f = {reading('f', 1e9)} GHz")
        self.rulers.set_quantity(an.plotted)
        self.chart.set_analysis(an.build_scene, z0, an.plotted)
        if an.two is not None and not self.tutorial.isVisible():
            self.rulers.set_distance(an.two.d, "element end states")
        elif not self.tutorial.isVisible():
            self.rulers.set_distance(None)
        self.card.show_analysis(an)
        self.band_view.show_analysis(an, no_element=not A.TEMPLATES[self.state["template"]]["elements"])
        dev = self.state.get("device")
        self.data_tab.show_sweeps(self.state.get("data") if self.state.get("element") == "data" else None,
                                  self.state.get("coef", (0, 0)), dev,
                                  A.device_coef(dev, self.state) if dev is not None else (1, 0))
        self.guide_lbl.setText(guide.procedure_html(self.state["template"]))

    def _selected(self, g):
        if g is None:
            self.statusBar().clearMessage()
            return
        self.statusBar().showMessage(f"selected state γ1 = {abs(g):.4f} ∠ {np.degrees(np.angle(g)):.2f}° — "
                                     "contrast circles drawn; press Re-center to move it to the centre", 8000)

    def _contrast_ds(self):
        try:
            ds = tuple(float(x) for x in self.cd_edit.text().replace(";", ",").split(",") if x.strip())
            if not ds or any(d <= 0 for d in ds):
                raise ValueError
            self.chart.contrast_ds = ds
            self.chart.redraw()
        except ValueError:
            self.statusBar().showMessage("contrast distances: positive numbers separated by commas, e.g. 0.5, 1, 1.5", 6000)

    # ------------------------------------------------------------------ undo / redo
    @staticmethod
    def _snapshot(st):
        return {k: v if k in ("data", "device") else copy.deepcopy(v) for k, v in st.items()}

    @staticmethod
    def _same(a, b):
        if any(a.get(k) is not b.get(k) for k in ("data", "device")):
            return False
        return {k: v for k, v in a.items() if k not in ("data", "device")} == \
               {k: v for k, v in b.items() if k not in ("data", "device")}

    def _push_history(self, st):
        if self._restoring:
            return
        snap = self._snapshot(st)
        if self.hpos >= 0 and self._same(self.history[self.hpos], snap):
            return
        self.history = self.history[: self.hpos + 1] + [snap]
        self.hpos = len(self.history) - 1

    def _restore(self, i):
        self.hpos = i
        st = self._snapshot(self.history[i])
        self._restoring = True
        try:
            self.set_state(st)
        finally:
            self._restoring = False

    def undo(self):
        if self.hpos > 0:
            self._restore(self.hpos - 1)

    def redo(self):
        if self.hpos < len(self.history) - 1:
            self._restore(self.hpos + 1)

    # ------------------------------------------------------------------ tutorial
    def start_tutorial(self):
        st = A.apply_example(A.default_state("cell"), "E2")
        st["values"]["line2"] = A.tutorial_line2()        # Fig. S5: rotation +168.56° (line 5.51°, SI S18 E2)
        st["step"] = 1
        self.set_state(st)
        self.stack.setCurrentIndex(1)
        self.tutorial.setVisible(True)
        self.tutorial.go(0)

    def _tutorial_step(self, i):
        s = self.tutorial.steps[i]
        st = dict(self.state)
        st["step"] = s["step"]
        self.state = st
        self.inputs.state["step"] = s["step"]
        self.chart.divider_angle = s["angle"]
        self.chart.divider_circle = s["circle"]
        self.on_state(st)
        self.chart.set_divider(s["divider"])
        self.rulers.set_divider(s["divider"], s["keys"])
        self.rulers.set_distance(None)

    def stop_tutorial(self):
        if self.tutorial.isVisible():
            self.tutorial.setVisible(False)
            self.state.pop("step", None)
            self.inputs.state.pop("step", None)
            self.chart.divider_angle, self.chart.divider_circle = -55.0, True
            self.chart.set_divider(None)
            self.rulers.set_divider(None)
            self.on_state(self.state)

    # ------------------------------------------------------------------ data
    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        paths = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        if len(paths) == 1 and paths[0].lower().endswith(".lambdalab.json"):
            self.open_project(paths[0])
        elif paths:
            self.import_data(paths, None)

    def import_data(self, paths=None, role=None):
        """Import S-parameters as the tuning element (one file per bias, at its own ports) or as the
        whole device (its response at each bias)."""
        if role is None:
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("What are these S-parameters?")
            box.setText("What do the files describe?")
            box.setInformativeText("Tuning element: the varactor / switch alone, at its own ports.\n"
                                   "Whole device: your phase shifter, cell, switch… measured or simulated at each bias.")
            be = box.addButton("Tuning element", QtWidgets.QMessageBox.AcceptRole)
            bd = box.addButton("Whole device", QtWidgets.QMessageBox.AcceptRole)
            box.addButton(QtWidgets.QMessageBox.Cancel)
            box.exec()
            if box.clickedButton() not in (be, bd):
                self.inputs._rebuild()
                return
            role = "element" if box.clickedButton() is be else "device"
        if not paths:
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
                self, f"Import {role} states (one file per bias, or one MDIF / CSV)", "",
                "Network data (*.s*p *.mdf *.mdif *.csv);;All files (*)")
            if not paths:
                self.inputs._rebuild()
                return
        try:
            dlg = ImportDialog(paths, self)
        except Exception as exc:
            log.exception("import failed")
            QtWidgets.QMessageBox.warning(self, "Import", f"Cannot read the data:\n{exc}")
            self.inputs._rebuild()
            return
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            self.inputs._rebuild()
            return
        sw = dlg.sweep
        in_ws = self.stack.currentIndex() == 1
        if role == "device":
            st = dict(self.state) if in_ws else A.default_state("phase")
            st["device"] = sw
            st["dcoef"] = (1, 0) if sw.nports >= 2 else (0, 0)
            self.device_sources = dlg.sources
            if not (sw.f.min() <= st.get("f", 0) <= sw.f.max()):
                st["f"] = float(sw.f[len(sw.f) // 2])
            st["band"] = [float(max(sw.f.min(), A.operating_band(st)[0])), float(min(sw.f.max(), A.operating_band(st)[1]))]
            if not st["band"][0] < st["band"][1]:
                st["band"] = [float(sw.f.min()), float(sw.f.max())]
            msg = f"device imported: {len(sw.states)} states; its trajectory is drawn in yellow and checked against the element"
        else:
            self.sources = dlg.sources
            key = self.state["template"] if in_ws and "data" in A.TEMPLATES[self.state["template"]]["elements"] else "element"
            st = A.default_state(key)
            st.pop("example", None)
            if in_ws and key == self.state["template"]:
                st["values"] = dict(self.state["values"])
                st["device"] = self.state.get("device")
            else:
                st["values"] = {fld.key: fld.default for fld in A.TEMPLATES[key]["fields"]}
                if key == "phase":
                    st["values"].update(fom=None, nel=None)
            st.update(element="data", data=sw, f=float(sw.f[len(sw.f) // 2]),
                      band=[float(sw.f.min()), float(sw.f.max())], coef=(0, 0), z0=50.0, _sources=dlg.sources)
            msg = (f"element imported: {len(sw.states)} states; sampled budgets are lower estimates — tick "
                   "'Monotone between points' for an upper bound")
        self.set_state(st)
        self.stack.setCurrentIndex(1)
        self.statusBar().showMessage(msg, 10000)

    # ------------------------------------------------------------------ projects
    def save_project(self, as_new=False):
        path = self.project_path
        if as_new or not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save project", "design.lambdalab.json",
                                                            "Λ-Lab project (*.lambdalab.json)")
            if not path:
                return
        try:
            project.save(path, self.state, self.sources, embed=True)
            self.project_path = path
            self.statusBar().showMessage(f"saved {path}", 5000)
        except Exception as exc:
            log.exception("save failed")
            QtWidgets.QMessageBox.warning(self, "Save project", str(exc))

    def open_project(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open project", "", "Λ-Lab project (*.lambdalab.json *.json)")
            if not path:
                return
        try:
            st, src, sw = project.load(path)
            st["data"] = sw
            st["_sources"] = src or None
            self.sources = src or None
            self.project_path = path
            self.set_state(st)
            self.stack.setCurrentIndex(1)
        except Exception as exc:
            log.exception("open failed")
            QtWidgets.QMessageBox.warning(self, "Open project", f"Cannot open the project:\n{exc}")

    # ------------------------------------------------------------------ exports
    def _input_lines(self):
        st = self.state
        t = A.TEMPLATES[st["template"]]
        lines = [f"Device: {t['name']}"]
        if st.get("element"):
            lines.append(f"Element: {A.ELEMENTS[st['element']]['name']}")
            for fld in A.ELEMENTS[st["element"]]["fields"]:
                lines.append(f"  {fld.label}: {self._fmt(fld, st['values'].get(fld.key))}")
        lines.append(f"Frequency: {st['f']/1e9:g} GHz   Chart reference Z0: {st['z0']:g} Ω")
        for fld in t["fields"]:
            lines.append(f"  {fld.label}: {self._fmt(fld, st['values'].get(fld.key))}")
        return lines

    @staticmethod
    def _fmt(fld, v):
        if v is None:
            return "—"
        u, s = A.UNITS[fld.unit][0]
        return f"{v / s:g} {u}".strip()

    def export_chart(self):
        if not self.analysis:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export chart", "lambda_chart.pdf",
                                                        "PDF (*.pdf);;SVG (*.svg);;PNG 600 dpi (*.png)")
        if not path:
            return
        from . import export as X
        try:
            X.export_chart(path, self.analysis.build_scene, self.analysis.plotted, self.chart._transform(),
                           self.chart._extras, self.rulers.u, self.rulers.keys_read, self.rulers.d)
            self.statusBar().showMessage(f"exported {path}", 5000)
        except Exception as exc:
            log.exception("export failed")
            QtWidgets.QMessageBox.warning(self, "Export", str(exc))

    def export_report(self):
        if not self.analysis or self.analysis.errors:
            QtWidgets.QMessageBox.information(self, "Analysis", "Fix the inputs first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export analysis", "lambda_lab_analysis.pdf", "PDF (*.pdf)")
        if not path:
            return
        from . import export as X
        try:
            X.export_report(path, self.state, self.analysis, self._input_lines(), self.analysis.build_scene,
                            self.analysis.plotted, self.chart._transform(), self.chart._extras, self.rulers.u, self.rulers.d)
            self.statusBar().showMessage(f"analysis written to {path}", 5000)
        except Exception as exc:
            log.exception("analysis export failed")
            QtWidgets.QMessageBox.warning(self, "Analysis", str(exc))

    def export_csv(self):
        if not self.analysis or not self.chart.scene_obj:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export CSV", "lambda_lab_results.csv", "CSV (*.csv)")
        if not path:
            return
        from ..core import geometry as geo
        import csv
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["# Λ-Lab", __version__, CITATION])
            for ln in self.card.table_text().splitlines():
                w.writerow(ln.split("\t"))
            for c in self.chart.scene_obj.curves:
                if c.data and c.name:
                    w.writerow([])
                    w.writerow([f"trajectory: {c.name}", f"Z0 = {self.state['z0']:g} ohm"])
                    w.writerow(["re_gamma", "im_gamma", "cumulative_lambda"])
                    cum = geo.cumulative_length_gamma(c.pts)
                    for g, L in zip(c.pts, cum):
                        w.writerow([f"{g.real:.10g}", f"{g.imag:.10g}", f"{L:.10g}"])
        self.statusBar().showMessage(f"exported {path}", 5000)

    # ------------------------------------------------------------------ help
    def show_shortcuts(self):
        QtWidgets.QMessageBox.information(self, "Keyboard shortcuts",
                                          "Ctrl+N new · Ctrl+O open · Ctrl+S save · Ctrl+I import · Ctrl+E export chart · "
                                          "Ctrl+R analysis PDF · Ctrl+Z / Ctrl+Y undo / redo · Ctrl+Shift+C copy results · "
                                          "Ctrl+0 reset view · F1 tutorial")

    def about(self):
        QtWidgets.QMessageBox.about(self, "About Λ-Lab",
                                    f"<h3>Λ-Lab {__version__}</h3>"
                                    f"<p>App made by {APP_AUTHOR}</p>"
                                    "<p>Design tool for passive reconfigurable microwave devices.</p>"
                                    f"<p><b>How to cite:</b> {CITATION}</p>"
                                    "<p>Every rule is a necessary condition for a fixed, linear, time-invariant passive "
                                    "network in the small-signal regime. “Not excluded” does not promise that a circuit "
                                    "exists; “excluded” holds for the stated element model in any passive topology.</p>"
                                    "<p>© 2026 Ali Nadarloo. MIT License. Uses PySide6 (LGPL), pyqtgraph, NumPy, SciPy, scikit-rf, Matplotlib.</p>")
