"""Render screenshots of the running app off-screen (docs/screenshots).

Usage:  python tools/screenshots.py [outdir]
"""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"))
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from lambdalab.core import elements as el, geometry as geo, touchstone as ts  # noqa: E402
from lambdalab.gui.main_window import MainWindow  # noqa: E402


def pump(app, n=6):
    for _ in range(n):
        app.processEvents()
        QtCore.QThread.msleep(30)


def shot(app, win, path):
    pump(app)
    win.grab().save(path)
    print("saved", path)


def main(out):
    os.makedirs(out, exist_ok=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.resize(1600, 1000)
    win.show()
    shot(app, win, os.path.join(out, "00_start.png"))
    for key in ("E1", "E2", "E3", "E4", "E6", "E7"):
        win.load_example(key)
        shot(app, win, os.path.join(out, f"10_example_{key}.png"))
    win.start_tutorial()
    for i in range(4):
        win.tutorial.go(i)
        shot(app, win, os.path.join(out, f"20_tutorial_step{i+1}.png"))
    win.stop_tutorial()
    for key in ("spst", "spdt", "filter", "atten", "vecmod", "pattern", "element"):
        win.open_template(key)
        shot(app, win, os.path.join(out, f"30_template_{key}.png"))
    # Touchstone import: synthetic varactor sweep, one .s1p per bias
    d = os.path.join(out, "_sweep")
    os.makedirs(d, exist_ok=True)
    v = el.Varactor(1.2, 0.3e-12, 1.8e-12, 2e9)
    f = np.linspace(1e9, 10e9, 46)
    paths = []
    for k, c in enumerate(np.geomspace(v.cmin, v.cmax, 9)):
        p = os.path.join(d, f"varactor_{20 - 2.5*k:g}V.s1p".replace(".", "p", 1).replace("ps1p", ".s1p"))
        ts.write_touchstone(p, f, geo.z_to_gamma(v.z(c, f), 50.0), 50.0, "MA", "GHZ", 2)
        paths.append(p)
    sw = ts.load_sweep(paths)
    win.sources = {"kind": "files", "paths": paths, "biases": list(sw.bias), "keep": [0], "terminations": {}}
    from lambdalab import analysis as A
    st = A.default_state("phase")
    st.update(element="data", data=sw, f=float(sw.f[10]), band=[float(f.min()), float(f.max())], coef=(0, 0))
    st["values"].update(phi=180.0, ilmax=1.0, nel=1)
    win.set_state(st)
    win.stack.setCurrentIndex(1)
    win.tabs.setCurrentIndex(0)
    shot(app, win, os.path.join(out, "40_touchstone_phase.png"))
    win.tabs.setCurrentIndex(1)
    shot(app, win, os.path.join(out, "41_touchstone_data.png"))
    # band checks, multiport and a measured device
    from lambdalab import analysis as A2
    st = A2.apply_example(A2.default_state("phase"), "E1")
    st["band"] = [1e9, 10e9]
    win.set_state(st)
    win.center_tabs.setCurrentIndex(1)
    shot(app, win, os.path.join(out, "60_band_E1_1-10GHz.png"))
    st = A2.apply_example(A2.default_state("phase"), "E7")
    st["band"] = [1e9, 100e9]
    st["values"]["alpha"] = 1.0
    win.set_state(st)
    shot(app, win, os.path.join(out, "61_band_E7_alpha1.png"))
    win.center_tabs.setCurrentIndex(0)
    win.open_template("multiport")
    shot(app, win, os.path.join(out, "62_multiport.png"))
    win.center_tabs.setCurrentIndex(1)
    shot(app, win, os.path.join(out, "63_multiport_band.png"))
    win.center_tabs.setCurrentIndex(0)
    ex = os.path.join(os.path.dirname(__file__), "..", "examples", "varactor_sweep.mdf")
    if os.path.exists(ex):
        st = A2.apply_example(A2.default_state("phase"), "E1")
        st["device"] = ts.read_mdif(ex)
        st["band"] = [1e9, 6e9]
        win.set_state(st)
        shot(app, win, os.path.join(out, "64_device_overlay.png"))
        win.center_tabs.setCurrentIndex(1)
        shot(app, win, os.path.join(out, "65_device_band.png"))
        win.center_tabs.setCurrentIndex(0)
    win.apply_theme(__import__("lambdalab.gui.theme", fromlist=["DARK"]).DARK)
    win.load_example("E2")
    shot(app, win, os.path.join(out, "50_dark_E2.png"))
    win.apply_theme(__import__("lambdalab.gui.theme", fromlist=["LIGHT"]).LIGHT)
    shot(app, win, os.path.join(out, "50_light_E2.png"))
    win.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "docs", "screenshots"))
