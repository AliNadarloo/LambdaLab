"""Entry point: logging to a file, crash-safe exception hook, high-DPI."""

from __future__ import annotations

import logging
import os
import sys
import traceback


def log_path():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "LambdaLab")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "lambdalab.log")


def selftest(out_path):
    """Run every template and example, render the chart and export a PNG; write the results.
    Used to check a built application without opening a window:  LambdaLab.exe --selftest out.txt"""
    import tempfile
    lines, ok = [], True
    try:
        from .. import analysis as A, scene as sc, __version__
        from . import export as X
        lines.append(f"Lambda-Lab {__version__} selftest")
        states = [(f"template {t}", A.default_state(t)) for t in A.TEMPLATES]
        states += [(f"example {k}", A.apply_example(A.default_state("phase"), k)) for k in A.EXAMPLES]
        for name, st in states:
            an = A.analyze(st)
            s = sc.render_scene(an.build_scene, 1 / 230)
            bad = sc.check_no_label_covers_data(s)
            good = not an.errors and not bad
            ok &= good
            lines.append(f"{'OK  ' if good else 'FAIL'} {name}: {an.summary} {an.errors or ''} {bad or ''}")
        an = A.analyze(A.apply_example(A.default_state("cell"), "E2"))
        png = os.path.join(tempfile.gettempdir(), "lambdalab_selftest.png")
        X.export_chart(png, an.build_scene, an.plotted, dpi=100)
        lines.append(f"OK   export {png} ({os.path.getsize(png)} bytes)")
        from ..core import touchstone as ts
        import numpy as np
        p = os.path.join(tempfile.gettempdir(), "lambdalab_selftest.s1p")
        ts.write_touchstone(p, [1e9, 2e9], np.array([0.5 + 0.1j, 0.4 - 0.2j]), 50.0)
        lines.append(f"OK   touchstone read {ts.load(p).s.shape}")
    except Exception:
        ok = False
        lines.append("FAIL exception:\n" + traceback.format_exc())
    lines.append("SELFTEST " + ("PASSED" if ok else "FAILED"))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0 if ok else 1


def main(argv=None):
    argv = list(argv or sys.argv)
    if "--selftest" in argv:
        i = argv.index("--selftest")
        return selftest(argv[i + 1] if i + 1 < len(argv) else "lambdalab_selftest.txt")
    os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
    logging.basicConfig(filename=log_path(), level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from PySide6 import QtGui, QtWidgets
    from .main_window import MainWindow

    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(QtGui.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(argv)
    app.setApplicationName("Λ-Lab")
    icon = os.path.join(os.path.dirname(__file__), "resources", "icon.png")
    if os.path.exists(icon):
        app.setWindowIcon(QtGui.QIcon(icon))
    win = MainWindow()

    def hook(et, ev, tb):     # never crash: log and tell the user
        logging.error("unhandled exception:\n%s", "".join(traceback.format_exception(et, ev, tb)))
        try:
            QtWidgets.QMessageBox.warning(win, "Λ-Lab", f"Something went wrong: {ev}\n\nDetails were written to\n{log_path()}")
        except Exception:
            pass
    sys.excepthook = hook
    win.show()
    args = [a for a in argv[1:] if not a.startswith("-")]
    if args:
        if args[0].lower().endswith(".json"):
            win.open_project(args[0])
        else:
            win.import_data(args)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
