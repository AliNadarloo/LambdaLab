"""Scientific validity, input handling and project persistence regressions."""

import os

import numpy as np
import pytest

from lambdalab import analysis as A, project
from lambdalab.core import rules as R, templates as T, touchstone as ts
from lambdalab.core.elements import Budget

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def test_tuner_allowance_met_by_fixed_match():
    # SI S12: VSWR 3 within 2 dB needs no tuning (a fixed match loses about 1.25 dB)
    rep = T.impedance_tuner(3, 2.0, None, 1.0, 1.0)
    assert rep.verdict == R.NOT_EXCLUDED
    assert R.tolerance_vanishes(3, 2.0) and not R.tolerance_vanishes(3, 1.0)


def test_tuner_exact_coverage_not_applied_with_allowance():
    # Λ1Λ2 = 25 < 32.4 (exact coverage at S = 10) but the 0.1 dB allowance is met (SI S12.1)
    ok, _, _ = R.finite_tolerance_check(5, 5, 10, 0.1)
    assert ok
    assert T.impedance_tuner(10, 0.1, None, 5, 5).verdict == R.NOT_EXCLUDED
    assert T.impedance_tuner(10, 0.1, None, 1, 1).verdict == R.EXCLUDED


@pytest.mark.parametrize("kind, verdict", [("lower", R.INCONCLUSIVE), ("estimate", R.INCONCLUSIVE),
                                           ("exact", R.EXCLUDED), ("upper", R.EXCLUDED)])
def test_fom_keeps_budget_kind(kind, verdict):
    rep = T.phase_shifter(Budget(10.0, kind), 180, 1.0, reported_fom=300)
    fom = next(r for r in rep.results if r.rule == "FoM bound")
    assert fom.verdict == verdict
    assert ("true floor may be lower" in rep.notes[0]) == (kind in ("lower", "estimate"))


def _two_files(tmp_path, s_b, z_b):
    f = [1e9, 2e9]
    a, b = tmp_path / "x_0V.s1p", tmp_path / "x_1V.s1p"
    ts.write_touchstone(a, f, np.array([0j, 0j]), 50.0)
    ts.write_touchstone(b, f, np.array([s_b, s_b]), z_b)
    return ts.load_sweep([str(a), str(b)])


def test_states_with_different_references_compare_physically(tmp_path):
    sw = _two_files(tmp_path, -1 / 3 + 0j, 100.0)       # 50 Ω referenced to 100 Ω
    assert sw.state_distance(0, 1, 0) == pytest.approx(0, abs=1e-12)
    assert sw.lower_budget(0) == pytest.approx(0, abs=1e-12)
    assert np.allclose(sw.impedances(0), 50)
    sw = _two_files(tmp_path, 0j, 100.0)                 # 100 Ω vs 50 Ω: d = ln 2
    assert sw.state_distance(0, 1, 0) == pytest.approx(np.log(2), rel=1e-12)


def test_project_with_device_saves_and_reopens(tmp_path):
    st = A.apply_example(A.default_state("phase"), "E1")
    st["device"] = ts.read_mdif(os.path.join(EXAMPLES, "varactor_sweep.mdf"))
    st["band"] = [1e9, 6e9]
    p = tmp_path / "d.lambdalab.json"
    project.save(p, st, None)
    st2, _, _ = project.load(p)
    assert np.allclose(st2["device"].states[-1].s, st["device"].states[-1].s)
    assert A.analyze(st2).summary == A.analyze(st).summary
    assert sorted(os.listdir(tmp_path)) == ["d.lambdalab.json"]


def test_failed_save_keeps_existing_project(tmp_path):
    p = tmp_path / "keep.lambdalab.json"
    st = A.apply_example(A.default_state("phase"), "E1")
    project.save(p, st, None)
    before = p.read_bytes()
    with pytest.raises(TypeError):
        project.save(p, {**st, "bad": object()}, None)
    assert p.read_bytes() == before
    assert sorted(os.listdir(tmp_path)) == ["keep.lambdalab.json"]


def test_text_that_is_not_a_number_blocks_the_result():
    st = A.apply_example(A.default_state("phase"), "E1")
    st["values"]["phi"] = float("nan")
    assert A.analyze(st).errors == ["Phase travel Φ: not a number"]
    for key, val in (("f", float("nan")), ("band", [1e9, float("nan")]), ("valid", [float("nan"), None])):
        st = A.apply_example(A.default_state("phase"), "E1")
        st[key] = val
        assert A.analyze(st).report is None and "not a number" in A.analyze(st).errors[-1]


@pytest.fixture
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    from lambdalab.gui.main_window import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = MainWindow()
    yield win
    win.close()
    app.processEvents()


def test_history_with_device(window):
    st = A.apply_example(A.default_state("phase"), "E1")
    st["device"] = ts.read_mdif(os.path.join(EXAMPLES, "varactor_sweep.mdf"))
    window.set_state(st)
    n = len(window.history)
    window.set_state(dict(window.state))                 # same state: no new entry
    assert len(window.history) == n
    st = dict(window.state)
    st["values"] = {**st["values"], "phi": 200.0}
    window.set_state(st)
    assert len(window.history) == n + 1
    window.undo()
    assert window.state["values"]["phi"] != 200.0 and window.state["device"] is st["device"]


def test_invalid_text_in_field(window):
    window.load_example("E1")
    vf = window.inputs.fields["phi"]
    vf.edit.setText("12x")
    vf.edit.textEdited.emit("12x")
    window.inputs._timer.timeout.emit()
    assert window.analysis.report is None
    assert "not a number" in window.analysis.errors[0]
    vf.edit.setText("90")
    vf.edit.textEdited.emit("90")
    window.inputs._timer.timeout.emit()
    assert window.analysis.report is not None


def _sweep(gs, f=(2e9,), z0=50):
    f = np.asarray(f, dtype=float)
    return ts.Sweep(np.arange(len(gs)), [ts.Dataset(f, np.full((len(f), 1, 1), complex(g)),
                    np.full((len(f), 1), float(z0))) for g in gs])


def test_general_phase_trajectory_is_not_subject_to_element_count():
    from lambdalab.core import geometry as geo
    q = np.linspace(0, 1, 81)
    z = geo.gamma_to_z(.8 * np.exp(4j * np.pi * q), 50)
    st = A.default_state("phase")
    st.update(element="table", table={"q": q.tolist(), "r": z.real.tolist(), "x": z.imag.tolist()})
    st["values"].update(phi=720, ilmax=2, nel=1, fom=None)
    an = A.analyze(st)
    assert not an.errors and an.report.verdict == R.NOT_EXCLUDED
    assert not any(r.unit == "elements" for r in an.report.results)


def test_pattern_switching_does_not_require_continuous_steering():
    st = A.default_state("pattern")
    st["element"] = "constq"
    st["values"].update(q=.01, cmin=1e-12, cmax=np.exp(6) * 1e-12, alpha=0, lamb=None)
    an = A.analyze(st)
    assert not an.errors and an.report.verdict == R.NOT_EXCLUDED
    st["values"]["lamb"] = 6
    an = A.analyze(st)
    assert an.report.verdict == R.EXCLUDED and an.summary.startswith("Excluded")


def test_active_data_cannot_produce_a_passive_verdict():
    st = A.default_state("bit")
    st.update(element="data", data=_sweep([1.1, 1.2]), coef=(0, 0), f=2e9)
    st["values"]["il"] = 30
    an = A.analyze(st)
    assert an.report is None and "not passive" in an.errors[0]


def test_data_inspection_does_not_describe_active_data_as_passive(window):
    window.data_tab.show_sweeps(element=_sweep([1.1, 1.2]), ecoef=(0, 0))
    assert "not passive" in window.data_tab.info.text()
    assert "All states passive" not in window.data_tab.info.text()


def test_imported_impedances_use_chart_reference():
    from lambdalab.core import geometry as geo
    st = A.default_state("element")
    st.update(element="data", data=_sweep([geo.z_to_gamma(z, 75) for z in (50, 60)], z0=75), coef=(0, 0), z0=50)
    an = A.analyze(st)
    curve = next(c for c in an.build_scene(1 / 230).curves if c.role == "traj")
    assert geo.gamma_to_z(curve.pts[0], 50) == pytest.approx(50)


def test_device_and_element_are_compared_at_the_same_frequency():
    st = A.default_state("phase")
    st["device"] = _sweep([-.9, .9], f=(1.98e9,))
    an = A.analyze(st)
    assert not an.errors and an.device is None
    assert not any(r.rule.startswith("Theorem 1") for r in an.report.results)
    assert "different frequencies" in an.warnings[0]


def test_design_point_outside_model_validity_has_no_verdict():
    st = A.default_state("phase")
    st.update(f=20e9, valid=[None, 1e9])
    assert A.analyze(st).report is None
    assert "validity" in A.analyze(st).errors[0]


def test_sampled_band_does_not_claim_unsampled_frequencies():
    from lambdalab import band as B
    bc = B.check((1e9, 20e9), lambda f: np.ones_like(f) * 100, lambda f: np.ones_like(f),
                 "exact", "d", f_samples=[2e9, 8e9])
    assert "2 sampled frequencies" in bc.headline() and "not judged" in bc.headline()
    assert not bc.covers_band and all(iv.f1 == iv.f2 for iv in bc.intervals)
    bc = B.check((1e9, 20e9), lambda f: np.ones_like(f) * 100, lambda f: np.ones_like(f),
                 "exact", "d", valid=(None, 8e9))
    assert not bc.covers_band and "rest of the requested band is not judged" in bc.headline()


@pytest.mark.parametrize("monotone,verdict", [(False, R.INCONCLUSIVE), (True, R.EXCLUDED)])
def test_identical_samples_have_zero_budget(monotone, verdict):
    st = A.default_state("phase")
    st.update(element="table", table={"q": [0, 1], "r": [50, 50], "x": [0, 0]}, monotone=monotone)
    st["values"].update(nel=None, fom=None)
    an = A.analyze(st)
    assert not an.errors and an.budget.value == 0 and an.report.verdict == verdict
    an.build_scene(1 / 230)


def test_zero_contrast_excludes_a_nonzero_phase_bit():
    rep = T.two_state(0, "bit", step_deg=180, il_db=30)
    assert rep.verdict == R.EXCLUDED and np.isinf(rep.results[0].required)


def test_symmetric_cell_construction_is_not_a_general_exclusion_bound():
    from lambdalab.core.elements import Varactor
    rep = T.single_element_cell(Varactor(2.5, .47e-12, 2.35e-12, 2.4e9), 334.2433,
                                required_min_amplitude=.5)
    assert rep.results[0].available is None
    assert rep.verdict == R.NOT_EXCLUDED
    assert "does not meet" in " ".join(rep.results[0].notes)


def test_lossless_boundary_pair_has_no_positive_switch_loss_floor():
    assert R.spst_ideal_isolation_floor_db(float("inf")) == 0
    assert R.spdt_loss_floor(float("inf")) == (0, 0)


@pytest.mark.parametrize("key", ["f", "z0", "dlam"])
def test_blank_required_design_input_clears_verdict(window, key):
    window.load_example("E1")
    vf = window.inputs.fields[key]
    vf.edit.setText("")
    vf.edit.textEdited.emit("")
    window.inputs._timer.timeout.emit()
    assert window.analysis.report is None and window.analysis.errors
    assert "CHECK INPUTS" in window.card.badge.text()


def test_reach_respects_selected_matching_criterion():
    st = A.default_state("tuner")
    st["values"].update(vswr=3, ml=2, lam1=.01, lam2=.01, ra=50, xa=0, lamr=.01, rl=150, xl=0)
    assert A.analyze(st).report.verdict == R.NOT_EXCLUDED
    st["values"]["reachmode"] = 1
    assert A.analyze(st).report.verdict == R.EXCLUDED


def test_portable_project_preserves_duplicate_basenames_and_can_be_saved_again(tmp_path):
    paths = []
    for folder, g in (("a", .1), ("b", .5)):
        d = tmp_path / folder
        d.mkdir()
        p = d / "state.s1p"
        ts.write_touchstone(p, [2e9], np.array([g + 0j]), 50)
        paths.append(str(p))
    src = {"paths": paths, "biases": [0, 1], "kind": "files"}
    p = tmp_path / "portable.json"
    st = A.default_state("element")
    project.save(p, st, src)
    for path in paths:
        os.remove(path)
    st2, src2, sw = project.load(p)
    assert sw.coefficient(0, 0, 0) == pytest.approx([.1, .5])
    project.save(tmp_path / "again.json", st2, src2)
    assert project.load(tmp_path / "again.json")[2].coefficient(0, 0, 0) == pytest.approx([.1, .5])


def test_undo_restores_replaced_element_data_and_sources(window):
    a, b = _sweep([.1, .2]), _sweep([.3, .4])
    st = A.default_state("element")
    st.update(element="data", data=a, coef=(0, 0), _sources={"paths": ["a"]})
    window.set_state(st)
    st = dict(window.state)
    st.update(data=b, _sources={"paths": ["b"]})
    window.set_state(st)
    assert len(window.history) == 2
    window.undo()
    assert window.state["data"] is a and window.sources["paths"] == ["a"]
    window.redo()
    assert window.state["data"] is b and window.sources["paths"] == ["b"]


def test_invalid_table_text_clears_verdict_and_can_be_corrected(window):
    from PySide6 import QtWidgets
    st = A.default_state("phase")
    st["element"] = "table"
    st["values"].update(nel=None, fom=None)
    window.set_state(st)
    ed = window.inputs.findChild(QtWidgets.QPlainTextEdit)
    ed.setPlainText("0, invalid, 1")
    window.inputs._timer.timeout.emit()
    assert window.analysis.report is None and "three numbers" in window.analysis.errors[0]
    ed.setPlainText("0, 50, 0\n1, 50, 1")
    window.inputs._timer.timeout.emit()
    assert window.analysis.report is not None and not window.analysis.errors


def test_improved_cell_includes_absorbed_fixed_series_loss():
    from lambdalab.core import elements as el, geometry as geo
    var = el.Varactor(1, .45e-12, 2.72e-12, 2e9, rp=1)
    rep = T.single_element_cell(var, 300, z0=50)
    cell = rep.overlays["improved_cell"]
    g = cell.response(geo.z_to_gamma(var.z(var.sweep_c(20001)), 50))
    assert np.min(abs(g)) == pytest.approx(cell.horocycle.t_min, abs=2e-5)
    assert geo.path_length_gamma(g) == pytest.approx(var.budget().value, rel=2e-4)


def test_folder_import_includes_networks_with_ten_or_more_ports(tmp_path):
    from lambdalab.gui.import_dialog import expand_paths
    for name in ("state_0V.s10p", "state_1V.S16P", "unrelated.txt"):
        (tmp_path / name).write_text("")
    assert sorted(os.path.basename(p) for p in expand_paths([str(tmp_path)])) == ["state_0V.s10p", "state_1V.S16P"]
