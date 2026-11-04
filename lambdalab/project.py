"""Project files (JSON): the analysis state plus linked or embedded data files."""

from __future__ import annotations

import base64
import json
import os
import tempfile

import numpy as np

from . import __version__
from .core import touchstone as ts

FORMAT = "lambdalab-project"


def save(path, state, sources=None, embed=True):
    """Save ``state`` (without the loaded data object) and the data sources.

    ``sources``: dict(kind='files'|'mdif'|'csv', paths=[…], biases=[…], keep=[…], terminations={…}).
    With ``embed`` the files' bytes are stored in the project so it opens on another PC.
    Paths are stored relative to the project file.
    """
    st = {k: v for k, v in state.items() if k not in ("data", "device", "_sources")}
    if "coef" in st and st["coef"] is not None:
        st["coef"] = list(st["coef"])
    src = dict(sources or {})
    if src.get("paths"):
        src["paths"] = [_relative(p, os.path.dirname(os.path.abspath(path))) for p in src["paths"]]
    if src and embed:
        src["embedded"] = {}
        src["embedded_names"] = []
        for i, p in enumerate((sources or {}).get("paths", [])):
            name = f"{i:04d}-{os.path.basename(p)}"
            src["embedded_names"].append(name)
            with open(p, "rb") as fh:
                src["embedded"][name] = base64.b64encode(fh.read()).decode("ascii")
    doc = {"format": FORMAT, "version": __version__, "state": st, "sources": src}
    if state.get("device") is not None:
        doc["device"] = _sweep_to_json(state["device"])
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, default=float)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load(path):
    """Return (state, sources, sweep or None).  Embedded files are restored to a temp folder
    when the linked paths no longer exist."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("format") != FORMAT:
        raise ValueError("not a Λ-Lab project file")
    st = doc["state"]
    if st.get("coef") is not None:
        st["coef"] = tuple(st["coef"])
    if doc.get("device"):
        st["device"] = _sweep_from_json(doc["device"])
    src = doc.get("sources") or {}
    sweep = None
    if src.get("paths"):
        base = os.path.dirname(os.path.abspath(path))
        src["paths"] = [os.path.normpath(os.path.join(base, p)) for p in src["paths"]]
        paths = list(src["paths"])
        if not all(os.path.exists(p) for p in paths) and src.get("embedded"):
            d = tempfile.mkdtemp(prefix="lambdalab_")
            paths = []
            names = src.get("embedded_names") or [os.path.basename(p) for p in src["paths"]]
            if len(names) != len(src["paths"]) or len(set(names)) != len(names):
                raise ValueError("embedded source files are incomplete or have duplicate names")
            for name in names:
                if name != os.path.basename(name) or name in (".", ".."):
                    raise ValueError("invalid embedded source filename")
                b64 = src["embedded"][name]
                q = os.path.join(d, name)
                with open(q, "wb") as fh:
                    fh.write(base64.b64decode(b64))
                paths.append(q)
            src["paths"] = paths
        sweep = load_sources(src, paths)
    return st, src, sweep


def _sweep_to_json(sw):
    return {"bias": [float(b) for b in sw.bias], "f": [float(x) for x in sw.f],
            "states": [{"name": d.name, "s_re": d.s.real.tolist(), "s_im": d.s.imag.tolist(), "z0": d.z0.tolist()}
                       for d in sw.states]}


def _sweep_from_json(doc):
    f = np.asarray(doc["f"], dtype=float)
    states = [ts.Dataset(f.copy(), np.asarray(d["s_re"]) + 1j * np.asarray(d["s_im"]), np.asarray(d["z0"], dtype=float),
                         d.get("name", "")) for d in doc["states"]]
    return ts.Sweep(np.asarray(doc["bias"], dtype=float), states)


def _relative(p, base):
    try:
        return os.path.relpath(os.path.abspath(p), base).replace(os.sep, "/")
    except ValueError:
        return os.path.abspath(p)


def load_sources(src, paths=None):
    paths = paths or src["paths"]
    kind = src.get("kind", "files")
    if kind == "mdif":
        sw = ts.read_mdif(paths[0], src.get("var"))
    elif kind == "csv":
        sw = ts.read_states_csv(paths[0], src.get("z0", 50.0))
    else:
        sw = ts.load_sweep(paths, src.get("biases"))
    keep = src.get("keep")
    if keep is not None and len(keep) < sw.nports:
        terms = {int(k): (complex(v[0], v[1]) if isinstance(v, (list, tuple)) else v)
                 for k, v in (src.get("terminations") or {}).items()}
        sw = sw.reduce(keep, terms)
    return sw
