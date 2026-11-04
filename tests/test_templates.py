import math

from conftest import printed
from lambdalab.core import elements as el, rules as R, templates as T


def test_rtps_template_e1():
    v = el.Varactor(1.0, 0.45e-12, 2.72e-12, 2e9)
    rep = T.phase_shifter(v.budget(), 385, 1.56, n_elements=6, reported_fom=246.8, varactor=v)
    assert rep.verdict == R.NOT_EXCLUDED
    assert printed(rep.results[0].utilization * 100, 25, 0)
    assert "frequency ceiling 7.93" in " ".join(rep.notes)     # 7.9 GHz (Paper §VIII)
    assert printed(rep.overlays["price_ring"]["lambda360"], 34.8, 1)


def test_rtps_excluded_beyond_ceiling():
    v = el.Varactor(1.0, 0.45e-12, 2.72e-12, 10e9)
    rep = T.phase_shifter(v.budget(), 385, 1.56)
    assert rep.verdict == R.EXCLUDED and rep.deciding.rule.startswith("Rule 1")


def test_cell_template_e2():
    v = el.Varactor(2.5, 0.47e-12, 2.35e-12, 2.4e9)
    rep = T.single_element_cell(v, 334.2433, 377.0, required_min_amplitude=0.4)
    assert rep.verdict == R.NOT_EXCLUDED
    assert printed(rep.results[0].extra["t_min"], 0.437, 3)
    assert printed(rep.overlays["ceiling_rho"], 0.879, 3)
    rep2 = T.single_element_cell(v, 334.2433, 377.0, required_min_amplitude=0.9)
    assert rep2.verdict == R.EXCLUDED


def test_two_state_templates():
    assert T.two_state(50 ** 2, "bit", step_deg=180, il_db=0.3).verdict == R.EXCLUDED
    assert T.two_state(50 ** 2, "bit", step_deg=180, il_db=0.4).verdict == R.NOT_EXCLUDED
    assert T.two_state(14.4, "filter", passband_db=1, stopband_db=30).verdict == R.NOT_EXCLUDED
    assert T.two_state(14.3, "filter", passband_db=1, stopband_db=30).verdict == R.EXCLUDED
    k2 = 395.0
    assert T.two_state(k2, "polarization", eta=0.9).verdict == R.EXCLUDED
    assert T.two_state(397.0, "polarization", eta=0.9).verdict == R.NOT_EXCLUDED


def test_tuner_template():
    rep = T.impedance_tuner(10, 0.1, n_states=128)
    assert rep.verdict == R.NOT_EXCLUDED
    assert T.impedance_tuner(10, 0.1, n_states=64).verdict == R.EXCLUDED
