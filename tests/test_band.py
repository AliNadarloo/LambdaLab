"""Band check: per-frequency necessary conditions (Paper §X)."""

import math

import numpy as np
import pytest

from lambdalab import analysis as A, band as B
from lambdalab.core import touchstone as ts


def test_e1_band_boundary_is_the_paper_ceiling():
    st = A.apply_example(A.default_state("phase"), "E1")
    st["band"] = [1e9, 10e9]
    bc = A.analyze(st).band
    ok, ex = bc.intervals
    assert ok.status == B.OK and ex.status == B.EXCLUDED
    assert ok.f2 / 1e9 == pytest.approx(7.93, abs=0.01)          # Paper §VIII: ceiling 7.9 GHz
    assert "excluded 7.932 GHz" in bc.headline()


def test_pass_wording_never_says_possible():
    st = A.apply_example(A.default_state("phase"), "E1")
    h = A.analyze(st).band.headline().lower()
    assert "not excluded" in h and "possible" not in h and "achievable" not in h
    assert "fixed network" in B.CAVEAT


def test_frequency_laws_and_warnings():
    st = A.apply_example(A.default_state("phase"), "E7")
    st["band"] = [1e9, 100e9]
    bc0 = A.analyze(st).band
    assert set(bc0.status) == {B.OK}
    assert any("independent of frequency" in n for n in bc0.notes)
    st["values"]["alpha"] = 1.0
    bc1 = A.analyze(st).band
    assert B.EXCLUDED in set(bc1.status)
    ex = next(iv for iv in bc1.intervals if iv.status == B.EXCLUDED)
    # Λ(f) = √(1 + Q(f)²)·ln[1/(1−τ)] with Q(f) = 1/(tanδ·f/f0) meets Φ/sinh ℓ at 3 dB (Paper eq. (14), (15))
    req = 2 * math.pi / math.sinh(3 / (20 / math.log(10)))
    q_cross = math.sqrt((req / math.log(1 / 0.76)) ** 2 - 1)
    f_cross = 20e9 / (0.0143 * q_cross)
    assert ex.f1 == pytest.approx(f_cross, rel=1e-4)


def test_switch_floor_warning_and_validity_limit():
    st = A.apply_example(A.default_state("bit"), "E4")
    st["values"]["il"] = 0.3
    st["band"] = [1e9, 1000e9]
    bc = A.analyze(st).band
    assert any("never falls below" in n for n in bc.notes)
    st["valid"] = [None, 20e9]
    bc2 = A.analyze(st).band
    assert bc2.f.max() <= 20e9 and any("validity" in n for n in bc2.notes)


def test_multiport_rank_excludes_every_frequency():
    st = A.default_state("multiport")
    st["values"].update(preset=1, ports=2)
    an = A.analyze(st)
    assert an.band.other_failures and an.band.headline().startswith("Excluded at every frequency")
    st["values"]["ports"] = 4
    assert not A.analyze(st).band.other_failures


def test_measured_device_is_checked_against_the_element(tmp_path):
    from lambdalab.core import elements as el, geometry as geo
    v = el.Varactor(1.0, 0.45e-12, 2.72e-12, 2e9)
    f = np.linspace(1e9, 4e9, 7)
    paths = []
    for k, c in enumerate(np.geomspace(v.cmax, v.cmin, 6)):
        p = tmp_path / f"dev_{k}V.s1p"
        ts.write_touchstone(p, f, geo.z_to_gamma(v.z(c, f), 50.0), 50.0)
        paths.append(str(p))
    st = A.apply_example(A.default_state("phase"), "E1")
    st["device"] = ts.load_sweep(paths)
    an = A.analyze(st)
    r = next(r for r in an.report.results if r.rule.startswith("Theorem 1"))
    assert r.passed and r.required <= v.budget().value
    assert an.band.device is not None and len(an.band.device["f"]) > 0


def test_data_band_only_at_file_frequencies(tmp_path):
    from lambdalab.core import elements as el, geometry as geo
    sw_ = el.Switch(1.0, 1.0, 30e-15, 5e9)
    f = np.linspace(2e9, 8e9, 4)
    paths = []
    for k, z in enumerate(sw_.states_z(f)):
        p = tmp_path / f"s_{k}V.s1p"
        ts.write_touchstone(p, f, geo.z_to_gamma(np.broadcast_to(z, f.shape), 50.0), 50.0)
        paths.append(str(p))
    st = A.default_state("bit")
    st.update(element="data", data=ts.load_sweep(paths), f=float(f[1]), band=[1e9, 20e9], coef=(0, 0))
    st["values"]["il"] = 0.5
    bc = A.analyze(st).band
    assert set(np.round(bc.f / 1e9, 6)) <= set(np.round(f / 1e9, 6))
    assert any("not judged" in n for n in bc.notes)
