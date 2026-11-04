"""Every printed number of the paper and SI, reproduced to its printed precision.

Each test identifies the source of its reference values.
"""

import math

import numpy as np
import pytest

from conftest import printed, sig
from lambdalab.core import cells, elements as el, geometry as geo, matrix as mx, metrics as m, rules as R

DB = geo.NEPER_TO_DB
W24 = 2 * math.pi * 2.4e9


# ======================================================================= E2 cell (SI S18 E2, Figs. S2–S5)
@pytest.fixture(scope="module")
def e2():
    c = np.geomspace(0.47e-12, 2.35e-12, 400001)
    g = cells.e2_cell_gamma(c)
    ph = np.unwrap(np.angle(g))
    return {"c": c, "g": g, "phi": abs(ph[-1] - ph[0])}


def test_e2_budget():
    v = el.Varactor(2.5, 0.47e-12, 2.35e-12, 2.4e9)
    assert printed(v.qmax(), 56.44, 2)
    assert v.n == pytest.approx(5)
    assert printed(v.budget().value, 45.15, 2)


def test_e2_cell_trajectory(e2):
    assert printed(geo.path_length_gamma(e2["g"]), 45.150, 3)          # S18 E2, S21 item 7
    assert printed(math.degrees(e2["phi"]), 334.2, 1)                   # S18 E2
    amin = np.abs(e2["g"]).min()
    assert printed(amin, 0.198, 3)                                      # S18 E2
    assert printed(-DB * math.log(amin), 14.1, 1)                       # Fig. S4
    assert printed(2 * ((1 + amin) / 2) - 1, 0.198, 3)                  # s = 0.60
    assert printed((1 + amin) / 2, 0.60, 2)
    assert printed(math.degrees(np.angle(e2["g"][0])), 164, 0)          # Fig. S2: starts at 164°
    assert printed(math.degrees(np.angle(e2["g"][-1])), -170, 0)        # ends at −170°


def test_e2_ceiling(e2):
    lam = el.Varactor(2.5, 0.47e-12, 2.35e-12, 2.4e9).budget().value
    phi = e2["phi"]
    ell = R.min_peak_loss(phi, lam)
    assert printed(R.ceiling_amplitude(phi, lam), 0.879, 3)
    assert printed(DB * ell, 1.12, 2)
    assert printed(R.ceiling_ring_price(phi, lam), 48.6, 1)             # Fig. S3
    assert printed(360 * 45.15 / 334.2, 48.6, 1)                        # Fig. S3 caption arithmetic
    assert printed(m.rho_from_lambda360(48.6), 0.879, 3)                # Fig. S3 dashed circle
    assert printed(math.radians(334.24), 5.834, 3)                    # 334.24° (E2 exact travel)
    assert printed(phi, 5.834, 3)


def test_e2_ceiling_loss_exact_inputs(e2):
    lam = el.Varactor(2.5, 0.47e-12, 2.35e-12, 2.4e9).budget().value
    assert printed(R.min_peak_loss(e2["phi"], lam), 0.1288, 4)          # SI S18 E2 ceiling
    assert printed(math.asinh(5.8336 / 45.150), 0.1288, 4)


def test_e2_symmetric_horocycle(e2):
    lam = el.Varactor(2.5, 0.47e-12, 2.35e-12, 2.4e9).budget().value
    h = R.solve_symmetric_horocycle(lam, e2["phi"])
    assert printed(h.s, 0.7185, 4)
    assert printed(math.degrees(h.theta1), 17.9, 1)
    assert printed(h.t_min, 0.437, 3)
    assert printed(-DB * math.log(h.t_min), 7.2, 1)                     # Fig. S5
    assert printed(h.t_end, 0.990, 3)
    pts = h.points(400001)
    assert printed(geo.path_length_gamma(pts), 45.150, 3)               # S21 item 7
    ph = np.unwrap(np.angle(pts))
    assert printed(math.degrees(abs(ph[-1] - ph[0])), 334.2, 1)


def test_e2_improved_cell(e2):
    xs, xe = -1 / (W24 * 0.47e-12), -1 / (W24 * 2.35e-12)
    cell = cells.improved_horocycle_cell(2.5, xs, xe, 377.0, e2["phi"])
    assert printed(cell.a.real, -0.8753, 4) and printed(cell.a.imag, -0.4141, 4)
    assert printed(abs(cell.a), 0.9683, 4)
    assert printed(math.degrees(np.angle(cell.a)), -154.68, 2)
    assert printed(math.degrees(cell.theta), 335.10, 2)
    assert printed(cell.line1_deg, 102.66, 2)
    assert printed(cell.impedance_ratio, 62.05, 2)
    assert printed(cell.turns_ratio, 7.877, 3)
    assert printed(cell.line2_deg, 89.79, 2)
    c = e2["c"]
    ge = geo.z_to_gamma(2.5 - 1j / (W24 * c), 377.0)
    r = cell.response(ge)
    assert np.max(np.abs(r - cell.automorphism(ge))) < 1e-12              # S21 item 11
    assert printed(np.abs(r).min(), 0.4371, 4)
    ph = np.unwrap(np.angle(r))
    assert printed(math.degrees(abs(ph[-1] - ph[0])), 334.24, 2)
    assert printed(geo.path_length_gamma(r), 45.150, 3)
    assert printed(abs(r[0]), 0.990, 3) and printed(math.degrees(np.angle(r[0])), -12.88, 2)
    assert printed(abs(r[-1]), 0.990, 3) and printed(math.degrees(np.angle(r[-1])), 12.88, 2)
    i = np.argmin(np.abs(r))
    assert printed(c[i] * 1e12, 0.783, 3)
    assert printed(abs(math.degrees(np.angle(r[i]))), 180.0, 1)
    # output line 89.79° → 5.51° rotates by +168.56°
    assert printed(cells.output_rotation_deg(89.79, 5.51), 168.56, 2)
    assert printed(cell.line2_deg - 168.56 / 2, 5.51, 2)


# ======================================================================= E1 RTPS (SI S18 E1, §VIII)
def test_e1_rtps():
    v = el.Varactor(1.0, 0.45e-12, 2.72e-12, 2e9)
    assert printed(v.qmax(), 176.8, 1)
    assert printed(v.n, 6.04, 2)
    lam = v.budget().value
    assert printed(lam, 147.6, 1)
    phi = math.radians(385)
    assert printed(phi, 6.720, 3)
    ell = 1.56 / DB
    assert printed(ell, 0.1796, 4)
    assert printed(math.sinh(ell), 0.1806, 4)
    res = R.phase_rule(phi, ell, v.budget())
    assert printed(res.required, 37.2, 1)
    assert res.verdict == R.NOT_EXCLUDED
    assert printed(res.utilization * 100, 25, 0)
    rho = m.r_from_db(1.56)
    assert printed(rho, 0.8356, 4)
    assert printed(m.lambda360(rho), 34.8, 1)
    assert printed(34.8 * 385 / 360, 37.2, 1)
    assert printed(res.required / 10, 3.7, 1) and printed(lam / 10, 14.8, 1)
    assert printed(385 / 1.56, 246.8, 1)
    assert printed(R.fom_bound(lam, ell).required, 979, 0)
    assert R.element_count_rule(phi, 6).required == 2
    assert printed(v.fcv / 1e9, 353.7, 1)
    assert printed(R.varactor_frequency_ceiling(v.fcv, v.n, ell, phi) / 1e9, 7.9, 1)
    assert printed(R.rs_tolerance(1.0, lam, res.required), 3.97, 2)
    assert printed(R.varactor_loss_floor_db(phi, v.qmax(), v.n), 0.40, 2)
    assert printed(math.sqrt(37.2 * 147.6), 74.1, 1)                    # Fig. 3c geometric mean


# ======================================================================= E3 Pei (SI S18 E3)
PEI_C = np.array([2.31, 0.55, 0.27, 0.24]) * 1e-12
PEI_R = np.array([4.51, 3.66, 2.65, 2.38])
WP = 2 * math.pi * 5.8e9


def test_e3_pei_contrast():
    assert printed(WP / 1e10, 3.644, 3)
    z = PEI_R - 1j / (WP * PEI_C)
    assert printed(z[1].real, 3.66, 2) and printed(z[1].imag, -49.9, 1)
    assert printed(z[2].real, 2.65, 2) and printed(z[2].imag, -101.6, 1)
    st = el.TwoStateElement(z[1], z[2]).two_state()
    assert printed(st.kappa2, 276, 0)
    assert printed(st.kappa, 16.6, 1)
    assert printed(st.d, 5.63, 2)
    assert printed(st.K, 278, 0)
    assert printed(st.rc, 0.993, 3)
    ell = R.phase_bit_loss_floor(st.kappa, math.pi)
    assert printed(math.sinh(ell), 0.120, 3)
    assert printed(DB * ell, 1.04, 2)


def test_e3_pei_sweep_bounds():
    z = PEI_R[:3] - 1j / (WP * PEI_C[:3])
    x = -z.imag
    assert printed(x[0], 11.88, 2) and printed(x[1], 49.89, 2) and printed(x[2], 101.63, 2)
    t = el.TableTrajectory([0, 7, 16], z, monotone=True)
    up = t.upper()
    assert up.kind == el.UPPER
    assert printed(geo.monotone_upper_bound_z(z[:2]), 10.59, 2)
    assert printed(up.value, 30.4, 1)
    assert printed(up.value, 30.44, 2)                                  # S21 item 12
    phi = math.radians(250)
    assert printed(phi, 4.363, 3)
    assert printed(DB * R.mean_loss_floor(phi, up.value), 1.24, 2)
    est = t.interpolated()
    assert est.kind == el.ESTIMATE
    assert printed(est.value, 25.9, 1)
    assert printed(DB * R.mean_loss_floor(phi, est.value), 1.46, 2)


def test_e3_pei_interval_7_16():
    z = PEI_R[1:3] - 1j / (WP * PEI_C[1:3])
    assert printed(geo.monotone_upper_bound_z(z), 19.85, 2)            # SI S18 E3 (corrected, D2)


# ======================================================================= E4 Dai (SI S18 E4)
def test_e4_dai():
    w = 2 * math.pi * 2.3e9
    xoff = -1 / (w * 202e-15)
    assert printed(xoff, -342.6, 1)
    sw = el.TwoStateElement(0.8, 10 + 1j * xoff).two_state()
    assert sig(sw.kappa2, 1.47e4, 3)
    assert printed(sw.kappa, 121.2, 1)
    assert sig(sw.K, 1.47e4, 3)                                          # K ≈ κ²
    assert printed(DB * R.phase_bit_loss_floor(sw.kappa, math.pi), 0.14, 2)
    assert printed(DB * R.phase_bit_loss_floor(sw.kappa, math.pi / 2), 0.10, 2)


# ======================================================================= E5 phase-change switch
def test_e5_pcm():
    ron, coff = 1.2, 18.1e-15
    fc = 1 / (2 * math.pi * ron * coff)
    assert printed(fc / 1e12, 7.3, 1)
    for f, k in ((30e9, 244), (100e9, 73)):
        assert printed(el.Switch(ron, ron, coff, f).two_state().kappa, k, 0)
        xo = 1 / (2 * math.pi * f * coff)
        rser = xo ** 2 / 112e3
        kap = m.kappa_z(ron, rser - 1j * xo)
        assert abs(kap - 306) <= 1.0                                     # "κ ≈ 306 at both frequencies"


# ======================================================================= E6–E8 parametric
def test_e6_antenna_tuner():
    assert printed((10 - 1) ** 2 / (4 * 10), 2.025, 3)
    assert printed(10 ** 0.01 - 1, 0.02329, 5)
    assert printed(R.switched_states_required(10, 0.1), 86.9, 1)
    assert R.switched_tuner_rule(10, 0.1).required == 87
    assert printed(R.exact_coverage_required(10), 32.4, 1)


def test_e7_tunable_dielectric():
    td = el.TunableDielectric(0.76, 1.0, 0.0143)
    assert printed(td.tau, 0.24, 2)
    assert printed(td.budget().value, 19.2, 1)                          # S6.6
    assert printed(td.material_fom(), 16.8, 1)
    ell = math.asinh(2 * math.pi / 19.2)
    assert printed(ell, 0.322, 3) and printed(DB * ell, 2.79, 2)
    assert printed(6.6 * 19.2, 127, 0)
    q = el.ConstantQ(50, 1, 2)
    assert printed(q.budget().value, 34.7, 1)
    assert printed(DB * math.asinh(2 * math.pi / q.budget().value), 1.57, 2)


def test_e8_ttd():
    assert printed(1 / DB, 0.1151, 4)
    t = R.ttd_max_delay(350e9, 6, 1 / DB, 10e9)
    assert printed(t * 1e12, 53.6, 1)
    assert R.ttd_max_delay(350e9, 6, 1 / DB, 20e9) == pytest.approx(t / 4)
    r = R.ttd_rule(60e-12, 10e9, 1 / DB, 350e9, 6)
    assert r.verdict == R.EXCLUDED


# ======================================================================= Section V numbers
def test_constant_q_fullturn():
    lam = el.ConstantQ(50, 1, 2).budget().value
    assert printed(lam, 34.7, 1)
    ell = R.min_peak_loss(2 * math.pi, lam)
    assert printed(DB * ell, 1.57, 2)
    assert printed(R.fom_bound(lam, ell).required, 230, 0)


def test_fom_factor():
    for db, val in ((1.56, 1.005), (10, 1.24)):
        ell = db / DB
        assert printed(math.sinh(ell) / ell, val, 3 if val < 1.1 else 2)
    assert printed(R.FOM_CONST, 6.596, 3)


def test_switch_floors_fc_over_f_50():
    sw = el.Switch(1.0, 1.0, 1 / (2 * math.pi * 50 * 1e9), 1e9)          # R_off = R_on ⇒ κ = f_c/f = 50
    assert sw.two_state().kappa == pytest.approx(50)
    k = 50
    assert printed(DB * R.phase_bit_loss_floor(k, math.pi), 0.35, 2)
    assert printed(DB * R.phase_bit_loss_floor(k, math.pi / 2), 0.25, 2)
    assert printed(DB * R.phase_bit_loss_floor(k, math.pi / 4), 0.13, 2)
    K = float(m.K_from_kappa(k))
    assert printed(R.spst_ideal_isolation_floor_db(K), 0.007, 3)
    assert R.spst_ideal_isolation_floor_db(K) == pytest.approx(10 * math.log10(1 + 4 / k ** 2))
    assert printed(R.spdt_loss_floor(K)[1], 0.18, 2)
    assert printed(2 * DB, 17.4, 1)                                      # 180° bit ≳ 17.4 f/f_c dB


def test_filter_1db_30db():
    r = R.filter_rule(1, 30)
    assert printed(10 ** 0.1, 1.259, 3)
    assert printed(r.required, 14.4, 1)
    assert printed(r.extra["kappa_required"], 3.79, 2)
    assert printed(r.extra["K_required"], 16.3, 1)


def test_polarization_and_patterns():
    d = R.routing_separation(0.9, 0.0)
    assert printed(d, 5.99, 2)
    assert printed(m.K_from_d(d), 398, 0)
    assert printed(m.kappa2_from_K(m.K_from_d(d)), 396, 0)
    assert printed(R.routing_separation(0.9, 1 / math.sqrt(2)), 3.93, 2)
    assert printed(R.routing_separation(0.8, 0.3), 4.02, 2)
    assert printed(2 * math.acosh(3.8), 4.02, 2)
    assert printed(R.steering_required(0.8, c=0.3), 5.06, 2)


def test_attenuator():
    assert printed(0.5 / DB, 0.0576, 4) and printed(30 / DB, 3.454, 3)
    r = R.attenuator_rule(0.5, 30)
    assert printed(r.required, 3.49, 2)


def test_tuners():
    assert R.switched_tuner_rule(10, 0.1).required == 87
    assert R.switched_tuner_rule(3, 0.5).required == 3
    assert printed(R.switched_states_required(3, 0.5), 2.73, 2)
    assert printed(R.exact_coverage_required(10), 32.4, 1)
    assert printed(R.vector_modulator_required(0.8), 28.4, 1)
    assert printed(R.fixed_match_worst_efficiency(3), 0.75, 2)
    assert printed(-10 * math.log10(0.75), 1.25, 2)
    ok, worst, _ = R.finite_tolerance_check(0.01, 0.01, 3, 2.0)        # 2 dB allowance needs no tuning
    assert ok


def test_meaning_numbers():
    assert printed(m.mutual_mismatch_loss_db(1.0), 1.04, 2)            # §III
    assert printed(m.vswr_from_r(np.tanh(0.5)), math.e, 2)
    for dd, v in ((1, 2.7), (2, 7.4), (3, 20)):                         # Fig. 1a rings
        assert printed(m.vswr_from_r(np.tanh(dd / 2)), v, 1 if v < 10 else 0)


def test_fig1_lengths_and_energy_balance():
    th = np.linspace(0, 2 * np.pi, 200001)
    g = 0.72 * np.exp(1j * th)
    assert printed(geo.path_length_gamma(g), 18.79, 2)
    assert printed(geo.path_length_gamma(0.58 * g), 6.36, 2)
    a, r = 0.72, 0.58
    assert printed(4 * math.pi * a / (1 - a * a) * r * (1 - a * a) / (1 - r * r * a * a), 6.36, 2)   # SI S16.2
    # Fig. 1d: S_et = S_te = √0.58, S_ee = S_tt = 0
    s = np.array([[0, math.sqrt(0.58)], [math.sqrt(0.58), 0]], dtype=complex)
    gam = 0.72 * np.exp(0.3j)
    fac = mx.factorization(s, gam, 1e-7j * gam, [0], [1])
    f = fac["F"][0, 0]
    dev = 1 - abs(f) ** 2
    tuner = 0.58 * (1 - 0.72 ** 2)
    assert printed(dev, 0.83, 2) and printed(tuner, 0.28, 2) and printed(dev - tuner, 0.55, 2)
    assert fac["normP"] <= 1 + 1e-12 and fac["normQ"] <= 1 + 1e-12


def test_price_ring_labels_fig2():
    for il, l360 in ((0.5, 109), (1, 54), (2, 27), (3, 18), (6, 8), (10, 4)):
        assert printed(m.lambda360(m.r_from_db(il)), l360, 0)


def test_fig2_ruler_marks_pei_dai():
    pei = el.TwoStateElement(PEI_R[1] - 1j / (WP * PEI_C[1]), PEI_R[2] - 1j / (WP * PEI_C[2])).two_state()
    assert 5.5 < pei.d < 5.7
    w = 2 * math.pi * 2.3e9
    dai = el.TwoStateElement(0.8, 10 - 1j / (w * 202e-15)).two_state()
    assert 9.5 < dai.d < 9.7


def test_fig4_requirements_are_formulas():
    # Fig. 4(a): 360° at 1 and 3 dB; 4(b): 180° bit 0.5 dB and SPDT 0.3 dB, as distances
    for db in (1, 3):
        assert R.phase_rule(2 * math.pi, db / DB).required == pytest.approx(2 * math.pi / math.sinh(db / DB))
    k_req = 2 / math.sinh(0.5 / DB)
    assert R.phase_bit_loss_floor(k_req, math.pi) == pytest.approx(0.5 / DB)


# ======================================================================= SI S6, S14, S19, S21
def test_s6_bias_dependent_tand():
    tand = lambda c: 0.01 + 0.02 * (c - 1) ** 2
    b = el.budget_bias_dependent_tand(tand, 1.0, 3.0, dtand=lambda c: 0.04 * (c - 1))
    assert printed(b.value, 58.2256, 4)                                  # S21 item 10
    from scipy.integrate import quad
    wo = quad(lambda c: math.sqrt(1 + (1 / tand(c)) ** 2) / c, 1, 3, limit=400)[0]
    assert printed(wo, 58.04, 2)
    # direct integration of the admittance trajectory Y = ωCt + jωC (ω = 1)
    cs = np.linspace(1, 3, 400001)
    y = cs * tand(cs) + 1j * cs
    ym = 0.5 * (y[1:] + y[:-1])
    assert printed(float(np.sum(np.abs(np.diff(y)) / ym.real)), 58.2256, 4)


def test_s14_endpoints():
    lg, lc = R.efficient_endpoints_lengths(0.9)
    assert printed(lg, 5.986, 3) and printed(lc, 9.425, 3)
    assert printed(lg, 5.98645, 5)                                       # S21 item 9
    # chord y(q) = √η[(1−q)e0 + q e1] has length 2 arcosh[1/(1−η)] (vector metric)
    q = np.linspace(0, 1, 200001)
    ys = [math.sqrt(0.9) * np.array([1 - qq, qq]) for qq in q]
    tot = sum(mx.matrix_line_element(0.5 * (a + b).reshape(2, 1), (b - a).reshape(2, 1)) for a, b in zip(ys[:-1], ys[1:]))
    assert printed(tot, 5.98645, 5)


def test_s19_other_platforms():
    assert printed((math.pi / 2) / math.sinh(-math.log(0.9)), 14.88, 2)
    assert printed(2 * math.asinh(math.sin(math.pi / 4) / math.sinh(-math.log(0.9))), 5.20, 2)
    u0 = np.eye(2)
    rot = np.array([[0, -1], [1, 0]], dtype=complex)
    assert printed(mx.endpoint_distance_unitary(u0, rot, -math.log(0.9)), 5.20, 2)
    assert printed(el.budget_model(lambda x: 0.2 + 1j * x, -1, 1).value, 10, 6)
    assert printed(R.phase_rule(math.pi / 2, -math.log(0.75)).required, 5.39, 2)
    assert printed(2 * math.acosh(10), 5.99, 2)


def test_s21_attainment_kappa8():
    kap = 8.0
    d = float(m.d_from_kappa(kap))
    g1, g2 = 0.3 + 0.1j, complex(geo.automorphism(np.tanh(d / 2), -(0.3 + 0.1j)))
    assert geo.distance(g1, g2) == pytest.approx(d)
    a = math.tanh(d / 4)
    arm = cells.two_state_arm(g1, g2, a, -a)
    assert printed(abs(arm(g1)), 0.78078, 5)
    assert arm(g1) == pytest.approx(a) and arm(g2) == pytest.approx(-a)
    assert printed(a, 0.78078, 5)
    # SPST at the bound: |S21|² = 1/(1 + 4/κ²) with off-state 0
    t_on = math.tanh(d / 2)
    arm2 = cells.two_state_arm(g1, g2, 0.0, t_on)
    assert abs(arm2(g1)) < 1e-14
    assert abs(arm2(g2)) ** 2 == pytest.approx(1 / (1 + 4 / kap ** 2))


def test_paper_rounded_forms_and_intermediates(e2):
    """Paper §VIII / Fig. 2(b) rounded forms of E2, and SI E3/E4 intermediate values."""
    lam = el.Varactor(2.5, 0.47e-12, 2.35e-12, 2.4e9).budget().value
    h = R.solve_symmetric_horocycle(lam, e2["phi"])
    assert printed(h.t_min, 0.44, 2)                                     # Paper §VIII, Fig. 2(b)
    assert printed(R.ceiling_amplitude(e2["phi"], lam), 0.88, 2)         # Paper §VIII, Fig. 2(b)
    xs, xe = -1 / (W24 * 0.47e-12), -1 / (W24 * 2.35e-12)
    cell = cells.improved_horocycle_cell(2.5, xs, xe, 377.0, e2["phi"])
    assert printed(cell.line1_deg, 102.7, 1) and printed(cell.line2_deg, 89.8, 1)   # Paper §VIII
    assert printed(DB, 8.686, 3)                                         # Paper §V
    z7 = PEI_R[1] - 1j / (WP * PEI_C[1])
    z16 = PEI_R[2] - 1j / (WP * PEI_C[2])
    assert printed(z16.real - z7.real, -1.01, 2) and printed(abs(z16.imag - z7.imag), 51.7, 1)   # SI E3
    assert printed(10 - 0.8, 9.2, 1)                                     # SI E4: R_off − R_on
