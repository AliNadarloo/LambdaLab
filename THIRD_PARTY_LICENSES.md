# Third-party software

Λ-Lab is MIT-licensed. It uses the following libraries at run time; all are compatible with
distribution alongside MIT code. Versions are those used to build and test 1.0.0.

| Library | Version | License | Use |
|---|---|---|---|
| PySide6 / Qt for Python (incl. shiboken6, Qt 6) | 6.8.3 | LGPL-3.0 (used as dynamically linked shared libraries, unmodified) | user interface |
| pyqtgraph | 0.13.7 | MIT | live Λ-chart and plots |
| NumPy | 1.26.4 | BSD-3-Clause | numerics |
| SciPy | 1.14.1 | BSD-3-Clause | quadrature, root finding |
| scikit-rf | 1.1.0 | BSD-3-Clause | Touchstone / MDIF parsing, network math |
| pandas (scikit-rf dependency) | 2.3.3 | BSD-3-Clause | — |
| Matplotlib | 3.8.4 | Matplotlib License (PSF-based, BSD-compatible) | vector export, analysis PDF |
| Pillow, contourpy, cycler, fonttools, kiwisolver, pyparsing, python-dateutil, packaging (Matplotlib dependencies) | — | HPND / BSD / MIT / Apache-2.0 / PSF | — |

**LGPL note (PySide6 / Qt).** The Windows build ships the unmodified Qt and PySide6 shared
libraries in the application folder (PyInstaller one-folder mode). You may replace them with
other compatible versions; the source code of Qt and PySide6 is available from
https://download.qt.io and https://code.qt.io. The Windows archive includes the LGPL-3.0 and
GPL-3.0 texts, the Python license and license notices from bundled Python distributions in its
`licenses/` folder. See https://doc.qt.io/qtforpython-6/licenses.html for Qt for Python licensing.

**Development tools (not distributed):** pytest (MIT), PyInstaller (GPL-2.0 with bootloader
exception, which permits distributing the built application under any license), PyMuPDF
(AGPL-3.0; used only by `tools/compare_tutorial.py` to render the paper's figures for comparison — it
is not imported by the application and not included in the build).
