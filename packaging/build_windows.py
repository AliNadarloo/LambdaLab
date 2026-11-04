"""Build the Windows application (PyInstaller one-folder) and a zipped release.

Usage:  python packaging/build_windows.py
Output: dist/LambdaLab/LambdaLab.exe  and  dist/LambdaLab-<version>-windows.zip
"""

import os
import importlib.metadata
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from lambdalab import __version__  # noqa: E402


# Large optional packages that SciPy / pandas / pyqtgraph / Matplotlib may reference but Λ-Lab
# never uses.  Excluding them keeps the build small when building from a full Python install.
EXCLUDE = [
    "tkinter", "pymupdf", "fitz", "PyQt5", "PyQt6", "PySide2", "IPython", "ipykernel", "ipywidgets",
    "torch", "torchvision", "torchaudio", "tensorflow", "keras", "jax", "jaxlib", "cupy", "cupyx",
    "numba", "llvmlite", "vtk", "vtkmodules", "pyvista", "panel", "bokeh", "holoviews", "plotly",
    "dash", "googleapiclient", "google", "pyarrow", "notebook", "jupyter", "jupyterlab", "jupyter_server",
    "nbformat", "nbconvert", "babel", "botocore", "boto3", "sklearn", "grpc", "cryptography", "h5py",
    "lxml", "dask", "distributed", "sympy", "pytest", "sphinx", "docutils", "zmq", "tornado",
    "openpyxl", "xlrd", "sqlalchemy", "jedi", "numexpr", "bottleneck", "tables", "xarray", "statsmodels",
    "seaborn", "cv2", "skimage", "imageio", "transformers", "onnx", "onnxruntime",
    "pyqtgraph.opengl", "pyqtgraph.jupyter", "pyqtgraph.examples", "pythonwin", "win32com",
]


def copy_licenses(app_dir):
    """Ship license texts for the Python runtime and bundled distributions."""
    from PyInstaller.archive.readers import CArchiveReader
    destination = Path(app_dir) / "licenses"
    destination.mkdir(exist_ok=True)
    for source in (Path(ROOT) / "packaging" / "licenses").glob("*.txt"):
        shutil.copy2(source, destination / source.name)
    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if python_license.exists():
        shutil.copy2(python_license, destination / "Python-LICENSE.txt")
    archive = CArchiveReader(str(Path(app_dir) / "LambdaLab.exe")).open_embedded_archive("PYZ.pyz")
    owners = importlib.metadata.packages_distributions()
    distributions = {name for module in archive.toc for name in owners.get(module.split(".")[0], [])}
    distributions.update(("PySide6", "PySide6-Essentials", "PySide6-Addons", "shiboken6", "PyInstaller"))
    for name in sorted(distributions):
        if name.lower() == "lambdalab":
            continue
        dist = importlib.metadata.distribution(name)
        for relative in dist.files or []:
            if relative.is_absolute() or ".." in relative.parts:
                continue
            filename = relative.name.lower()
            if "license" not in filename and "copying" not in filename:
                continue
            source = Path(dist.locate_file(relative))
            if source.is_file():
                target = destination / name / Path(str(relative))
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)


def main():
    pk = os.path.join(ROOT, "packaging")
    if not os.path.exists(os.path.join(pk, "lambdalab.ico")):
        subprocess.check_call([sys.executable, os.path.join(pk, "make_icon.py")])
    entry = os.path.join(pk, "run_lambdalab.py")
    with open(entry, "w", encoding="utf-8") as fh:
        fh.write("import sys\nfrom lambdalab.gui.app import main\nsys.exit(main())\n")
    sep = ";"
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir", "--windowed",
           "--name", "LambdaLab",
           "--icon", os.path.join(pk, "lambdalab.ico"),
           "--version-file", os.path.join(pk, "version_info.txt"),
           "--paths", ROOT,
           "--collect-submodules", "lambdalab",
           "--collect-data", "skrf",
           "--collect-data", "lambdalab",
           "--hidden-import", "pyqtgraph",
           *sum((["--exclude-module", m] for m in EXCLUDE), []),
           "--add-data", f"{os.path.join(ROOT, 'examples')}{sep}examples",
           "--add-data", f"{os.path.join(ROOT, 'LICENSE')}{sep}.",
           "--add-data", f"{os.path.join(ROOT, 'THIRD_PARTY_LICENSES.md')}{sep}.",
           "--add-data", f"{os.path.join(ROOT, 'THEORY.md')}{sep}.",
           "--distpath", os.path.join(ROOT, "dist"), "--workpath", os.path.join(ROOT, "build"),
           "--specpath", os.path.join(ROOT, "build"),
           entry]
    subprocess.check_call(cmd, cwd=ROOT)
    app_dir = os.path.join(ROOT, "dist", "LambdaLab")
    for f in ("README.md", "CITATION.cff", "CHANGELOG.md", "LICENSE", "THIRD_PARTY_LICENSES.md"):
        shutil.copy(os.path.join(ROOT, f), app_dir)
    copy_licenses(app_dir)
    zip_base = os.path.join(ROOT, "dist", f"LambdaLab-{__version__}-windows")
    shutil.make_archive(zip_base, "zip", os.path.join(ROOT, "dist"), "LambdaLab")
    print("built", app_dir, "and", zip_base + ".zip")


if __name__ == "__main__":
    main()
