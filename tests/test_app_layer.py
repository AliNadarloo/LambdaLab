"""Application layer: every template/example/tutorial step analyses and renders cleanly."""

import math
import os

import numpy as np
import pytest

from lambdalab import analysis as A, project, scene as sc
from lambdalab.core import elements as el, geometry as geo, touchstone as ts, rules as R

PTS = (1 / 120, 1 / 230, 1 / 400)        # small, normal and large chart radius (points)


def all_states():
    for t in A.TEMPLATES:
        yield f"template:{t}", A.default_state(t)
    for k in A.EXAMPLES:
        yield f"example:{k}", A.apply_example(A.default_state("phase"), k)
    for step in (1, 2, 3, 4):
        st = A.apply_example(A.default_state("cell"), "E2")
        st["values"]["line2"] = A.tutorial_line2()
        st["step"] = step
        yield f"tutorial:{step}", st


@pytest.mark.parametrize("name,state", list(all_states()))
def test_analysis_and_no_label_on_data(name, state):
    an = A.analyze(state)
    assert not an.errors, (name, an.errors)
    assert an.report is not None and an.summary
    for pt in PTS:
        s = sc.render_scene(an.build_scene, pt)
        assert sc.check_no_label_covers_data(s) == [], (name, pt)
        # every curve stays inside the passive disk (labels may sit outside)
        for c in s.curves:
            if c.data:
                assert np.max(np.abs(c.pts)) <= 1 + 1e-9, (name, c.name)


def test_recentered_scene_is_clean():
    an = A.analyze(A.apply_example(A.default_state("phase"), "E3"))
    s0 = sc.render_scene(an.build_scene, 1 / 230)
    g1 = next(m.pos for m in s0.markers if m.tooltip == "state 1")
    fn = lambda g: (g - g1) / (1 - np.conj(g1) * g)
    s = sc.render_scene(an.build_scene, 1 / 230, fn)
    assert sc.check_no_label_covers_data(s) == []
    st1 = next(m.pos for m in s.markers if m.tooltip == "state 1")
    st2 = next(m.pos for m in s.markers if m.tooltip == "state 2")
    assert abs(st1) < 1e-12
    assert abs(st2) == pytest.approx(0.992834, abs=2e-6)          # contrast r_c (E3)


def test_e2_tutorial_numbers_on_chart():
    st = A.apply_example(A.default_state("cell"), "E2")
    st["values"]["line2"] = A.tutorial_line2()
    assert round(st["values"]["line2"], 2) == 5.51                  # SI S18 E2: 5.51° line
    an = A.analyze(st)
    assert an.readouts["ceiling"] == pytest.approx(0.8791, abs=1e-4)
    assert an.readouts["|t|min (symmetric)"] == pytest.approx(0.4371, abs=1e-4)
    assert any("+168.56" in n for n in an.report.notes)            # 2(89.79… − 5.51) = 168.56°
    st["values"]["line2"] = None
    an = A.analyze(st)
    assert any("+168.5" in n for n in an.report.notes)             # worst-amplitude alignment (SI E2)


def test_validation_messages():
    st = A.default_state("phase")
    st["values"]["cmax"] = 0.1e-12
    an = A.analyze(st)
    assert any("C max" in e for e in an.errors)
    st = A.default_state("phase")
    st["values"]["ilmax"] = 0.0
    assert any("Max IL must be > 0" in e for e in A.analyze(st).errors)


def test_lower_budget_never_excludes_in_app(tmp_path):
    v = el.Varactor(1.2, 0.3e-12, 1.8e-12, 2e9)
    f = np.linspace(1e9, 10e9, 10)
    paths = []
    for k, c in enumerate(np.geomspace(v.cmin, v.cmax, 4)):
        p = tmp_path / f"v_{k}V.s1p"
        ts.write_touchstone(p, f, geo.z_to_gamma(v.z(c, f), 50.0), 50.0)
        paths.append(str(p))
    sw = ts.load_sweep(paths)
    st = A.default_state("phase")
    st.update(element="data", data=sw, f=float(f[3]), band=[1e9, 10e9], coef=(0, 0))
    st["values"].update(phi=720.0, ilmax=0.1, nel=None, fom=None)
    an = A.analyze(st)
    assert an.budget.kind == el.LOWER
    assert an.report.verdict == R.INCONCLUSIVE                    # never "excluded" from a lower estimate
    st["monotone"] = True
    an = A.analyze(st)
    assert an.budget.kind == el.UPPER
    assert an.budget.value == pytest.approx(v.budget(float(f[3])).value, rel=1e-9)   # constant R: bound is exact


def test_project_round_trip(tmp_path):
    v = el.Varactor(1.2, 0.3e-12, 1.8e-12, 2e9)
    f = np.linspace(1e9, 5e9, 5)
    paths = []
    for k, c in enumerate(np.geomspace(v.cmin, v.cmax, 3)):
        p = tmp_path / f"v_{k}V.s1p"
        ts.write_touchstone(p, f, geo.z_to_gamma(v.z(c, f), 50.0), 50.0)
        paths.append(str(p))
    st = A.apply_example(A.default_state("phase"), "E1")
    src = {"kind": "files", "paths": paths, "biases": [0, 1, 2], "keep": [0], "terminations": {}}
    pj = tmp_path / "p.lambdalab.json"
    project.save(pj, st, src, embed=True)
    for p in paths:
        os.remove(p)                                  # embedded copy must be used
    st2, src2, sw = project.load(pj)
    assert st2["values"] == {k: v for k, v in st["values"].items()}
    assert sw is not None and len(sw.states) == 3
    assert A.analyze({**st2, "data": None}).report.verdict == R.NOT_EXCLUDED


def test_project_paths_relative(tmp_path):
    import json
    import shutil
    v = el.Varactor(1.2, 0.3e-12, 1.8e-12, 2e9)
    f = np.linspace(1e9, 5e9, 5)
    (tmp_path / "a" / "data").mkdir(parents=True)
    paths = []
    for k, c in enumerate(np.geomspace(v.cmin, v.cmax, 3)):
        p = tmp_path / "a" / "data" / f"v_{k}V.s1p"
        ts.write_touchstone(p, f, geo.z_to_gamma(v.z(c, f), 50.0), 50.0)
        paths.append(str(p))
    src = {"kind": "files", "paths": paths, "biases": [0, 1, 2], "keep": [0], "terminations": {}}
    project.save(tmp_path / "a" / "p.lambdalab.json", A.default_state("phase"), src, embed=False)
    doc = json.loads((tmp_path / "a" / "p.lambdalab.json").read_text(encoding="utf-8"))
    assert doc["sources"]["paths"] == [f"data/v_{k}V.s1p" for k in range(3)]
    shutil.move(str(tmp_path / "a"), str(tmp_path / "b"))
    _, src2, sw = project.load(tmp_path / "b" / "p.lambdalab.json")
    assert sw is not None and len(sw.states) == 3
    assert all(os.path.isabs(p) and os.path.exists(p) for p in src2["paths"])


def test_exports(tmp_path):
    from lambdalab.gui import export as X
    an = A.analyze(A.apply_example(A.default_state("phase"), "E2"))
    for ext in ("pdf", "svg", "png"):
        p = tmp_path / f"chart.{ext}"
        X.export_chart(str(p), an.build_scene, an.plotted, divider=0.879, keys=["l360", "loss"], dpi=100)
        assert p.stat().st_size > 5000
    rp = tmp_path / "report.pdf"
    X.export_report(str(rp), {}, an, ["test"], an.build_scene, an.plotted)
    assert rp.stat().st_size > 5000


def test_selftest_entry_point(tmp_path):
    from lambdalab.gui.app import selftest
    out = tmp_path / "st.txt"
    assert selftest(str(out)) == 0
    assert "SELFTEST PASSED" in out.read_text(encoding="utf-8")
