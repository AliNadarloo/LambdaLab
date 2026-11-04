"""Property tests: invariances, Theorem 1, exact chart geometry, ruler calibration."""

import math

import numpy as np
import pytest

from lambdalab.core import cells, elements as el, geometry as geo, matrix as mx, metrics as m, rules as R, rulers as ru

RNG = np.random.default_rng(2026)


def rand_disk(n, rmax=0.98):
    r = np.sqrt(RNG.uniform(0, rmax ** 2, n))
    return r * np.exp(1j * RNG.uniform(0, 2 * np.pi, n))


def rand_contraction(n, k, lo, hi):
    a = RNG.normal(size=(n, k)) + 1j * RNG.normal(size=(n, k))
    return a / np.linalg.norm(a, 2) * RNG.uniform(lo, hi)


def rand_unitary(n):
    q, r = np.linalg.qr(RNG.normal(size=(n, n)) + 1j * RNG.normal(size=(n, n)))
    return q * (np.diag(r) / abs(np.diag(r)))


# ---------------------------------------------------------------- invariances
def test_budget_independent_of_reference_impedance():
    v = el.Varactor(1.3, 0.3e-12, 1.9e-12, 3e9)
    z = v.z(v.sweep_c(200001))
    lams = [geo.path_length_gamma(geo.z_to_gamma(z, z0)) for z0 in (5, 50, 75, 377, 1000)]
    assert np.ptp(lams) < 1e-6 * lams[0]
    assert lams[0] == pytest.approx(v.budget().value, rel=1e-7)


def test_contrast_invariant_under_automorphisms():
    for _ in range(300):
        g1, g2, a = rand_disk(3)
        th = RNG.uniform(0, 2 * np.pi)
        before = geo.pseudo_distance(g1, g2)
        after = geo.pseudo_distance(geo.automorphism(g1, a, th), geo.automorphism(g2, a, th))
        assert after == pytest.approx(before, abs=1e-12)


def test_lossless_embedding_preserves_length():
    th = np.linspace(0, 1.7 * np.pi, 100001)
    g = 0.6 * np.exp(1j * th) + 0.1
    lam = geo.path_length_gamma(g)
    for _ in range(20):
        a = rand_disk(1, 0.95)[0]
        g2 = geo.automorphism(g, a, RNG.uniform(0, 6.28))
        assert geo.path_length_gamma(g2) == pytest.approx(lam, rel=1e-6)


def test_lossy_embedding_never_increases_length_theorem1():
    th = np.linspace(0, 2 * np.pi, 20001)
    g = 0.7 * np.exp(1j * th)
    lam = geo.path_length_gamma(g)
    for _ in range(200):
        s = rand_contraction(2, 2, 0.2, 0.999)
        f = np.array([mx.terminated_response(s, gi, [0], [1])[0, 0] for gi in g[::10]])
        assert geo.path_length_gamma(f) <= geo.path_length_gamma(g[::10]) + 1e-9
    assert lam > 0


def test_theorem1_factorization_random_multiports():
    """SI S21 item 1: random passive 5×5 networks, 3×3 tuners, local intrinsic gain < 1."""
    worst = 0.0
    for _ in range(500):
        s = rand_contraction(5, 5, 0.2, 0.999)
        gam = rand_contraction(3, 3, 0.2, 0.98)
        dg = (RNG.normal(size=(3, 3)) + 1j * RNG.normal(size=(3, 3))) * 1e-7
        fac = mx.factorization(s, gam, dg, [0, 1], [2, 3, 4])
        assert fac["normP"] <= 1 + 1e-9 and fac["normQ"] <= 1 + 1e-9
        assert np.allclose(fac["V_F"], fac["P"] @ fac["V_gamma"] @ fac["Q"], atol=1e-12)
        gain = mx.matrix_line_element(fac["F"], fac["dF"]) / mx.matrix_line_element(gam, dg)
        worst = max(worst, gain)
        assert gain <= 1 + 1e-6
        f2 = mx.terminated_response(s, gam + dg, [0, 1], [2, 3, 4])
        assert np.allclose(f2 - fac["F"], fac["dF"], atol=1e-12)
    assert worst < 1


def test_matrix_distance_contracts():
    for _ in range(200):
        s = rand_contraction(4, 4, 0.2, 0.999)
        x = rand_contraction(2, 2, 0.1, 0.95)
        y = rand_contraction(2, 2, 0.1, 0.95)
        fx = mx.terminated_response(s, x, [0, 1], [2, 3])
        fy = mx.terminated_response(s, y, [0, 1], [2, 3])
        assert mx.matrix_distance(fx, fy) <= mx.matrix_distance(x, y) + 1e-9


def test_matrix_distance_reduces_to_scalar_and_vector():
    for _ in range(100):
        g1, g2 = rand_disk(2)
        assert mx.matrix_distance(g1, g2) == pytest.approx(float(geo.distance(g1, g2)), rel=1e-10)
        x = rand_contraction(3, 1, 0.1, 0.9)
        y = rand_contraction(3, 1, 0.1, 0.9)
        assert mx.matrix_distance(x, y) == pytest.approx(mx.vector_distance(x, y), rel=1e-9)


def test_matrix_metric_impedance_form():
    """SI S21 item 4: 2‖D^{-1}dΓD^{-1}‖ = ‖R^{-1/2}dZR^{-1/2}‖ for random 3×3 impedances."""
    for _ in range(100):
        a = RNG.normal(size=(3, 3)) + 1j * RNG.normal(size=(3, 3))
        b = RNG.normal(size=(3, 3)) + 1j * RNG.normal(size=(3, 3))
        z = a @ a.conj().T + np.eye(3) * 0.3 + 1j * (b + b.conj().T)   # R ≻ 0, X Hermitian
        dz = (RNG.normal(size=(3, 3)) + 1j * RNG.normal(size=(3, 3))) * 1e-7
        gam = (z - np.eye(3)) @ np.linalg.inv(z + np.eye(3))
        gam2 = (z + dz - np.eye(3)) @ np.linalg.inv(z + dz + np.eye(3))
        assert mx.matrix_line_element(gam, gam2 - gam) == pytest.approx(mx.matrix_line_element_z(z, dz), rel=1e-5)


def test_independent_elements_combine_by_max():
    g1, g2 = 0.5, 0.2 + 0.3j
    h1, h2 = -0.1, 0.6j
    d = mx.matrix_distance(mx.block_diag(g1, h1), mx.block_diag(g2, h2))
    assert d == pytest.approx(max(geo.distance(g1, g2), geo.distance(h1, h2)), rel=1e-10)
    # jointly driven identical elements count once
    assert mx.matrix_distance(g1 * np.eye(3), g2 * np.eye(3)) == pytest.approx(float(geo.distance(g1, g2)), rel=1e-10)


def test_stacking_scale_invariance():
    v = el.Varactor(1.0, 0.5e-12, 2e-12, 2e9)
    z = v.z(v.sweep_c(50001))
    for k in (0.25, 3.0):
        assert geo.path_length_gamma(geo.z_to_gamma(k * z, 50)) == pytest.approx(geo.path_length_gamma(geo.z_to_gamma(z, 50)), rel=1e-7)


def test_identities_random():
    """SI S21 item 2: mismatch, VSWR, CQF identities."""
    for _ in range(1000):
        x, y = rand_disk(2)
        d = float(geo.distance(np.conj(x), y))
        assert m.mismatch_efficiency(x, y) == pytest.approx(float(m.mismatch_efficiency_from_d(d)), abs=1e-12)
        assert float(geo.distance_from_center(y)) == pytest.approx(math.log(float(m.vswr_from_r(abs(y)))), abs=1e-12)
        z1 = RNG.uniform(0.01, 3) + 1j * RNG.normal(0, 3)
        z2 = RNG.uniform(0.01, 3) + 1j * RNG.normal(0, 3)
        rc = float(m.contrast_z(z1, z2))
        dz = float(geo.distance(geo.z_to_gamma(z1), geo.z_to_gamma(z2)))
        assert rc == pytest.approx(math.tanh(dz / 2), abs=1e-12)
        k = float(m.kappa_z(z1, z2))
        K = float(m.K_from_d(dz))
        assert k ** 2 == pytest.approx(float(m.kappa2_from_K(K)), rel=1e-9)
        assert k == pytest.approx(float(m.kappa_from_K(K)), rel=1e-9)
        assert float(m.two_output_distance(geo.z_to_gamma(z1), geo.z_to_gamma(z2))) == pytest.approx(dz, rel=1e-9)


def test_closed_forms_vs_integration():
    """SI S21 item 3."""
    v = el.Varactor(0.8, 0.2e-12, 1.5e-12, 5e9)
    assert el.budget_model(lambda c: v.z(c), v.cmin, v.cmax, 200001).value == pytest.approx(v.budget().value, rel=1e-9)
    q = el.ConstantQ(37, 1.0, 3.3)
    assert el.budget_model(lambda c: q.z(c), 1.0, 3.3, 200001).value == pytest.approx(q.budget().value, rel=1e-9)
    st = q.two_state()
    assert st.kappa2 == pytest.approx(float(m.kappa_z(q.z(1.0), q.z(3.3))) ** 2, rel=1e-12)
    assert v.two_state().kappa2 == pytest.approx(float(m.kappa_z(v.z(v.cmin), v.z(v.cmax))) ** 2, rel=1e-12)


def test_tick_closed_forms():
    v = el.Varactor(2.5, 0.47e-12, 2.35e-12, 2.4e9)
    cs, lams = v.tick_capacitances(5.0)
    assert len(cs) == 10                                                # nine full intervals and a remainder (Fig. S2)
    for c, lam in zip(cs, lams):
        cc = np.geomspace(v.cmin, c, 20001) if c > v.cmin else np.array([v.cmin, v.cmin])
        if c > v.cmin:
            assert geo.path_length_gamma(geo.z_to_gamma(v.z(cc), 377)) == pytest.approx(lam, rel=1e-6)
    q = el.ConstantQ(30, 1.0, 2.0)
    vals, lams = q.tick_values(3.0)
    for vv, lam in zip(vals[1:], lams[1:]):
        zz = q.z(np.geomspace(1.0, vv, 20001))
        assert geo.path_length_gamma(geo.z_to_gamma(zz, abs(zz[0]))) == pytest.approx(lam, rel=1e-6)


# ---------------------------------------------------------------- chart geometry
def test_hyperbolic_circle_points_at_distance():
    """SI S21 item 8; center is not γ1."""
    for _ in range(100):
        g1 = rand_disk(1, 0.95)[0]
        D = RNG.uniform(0.1, 4)
        c, rad = geo.hyperbolic_circle(g1, D)
        pts = geo.circle_points(c, rad, 361)
        assert np.max(np.abs(geo.distance(g1, pts) - D)) < 1e-9
        if abs(g1) > 1e-3:
            assert abs(c - g1) > 1e-6 and abs(c) < abs(g1)


def test_smith_grid_paths_keep_r_or_x():
    for r in (0, 0.2, 0.5, 1, 2, 5):
        g = geo.smith_resistance_circle(r)[1:-1]
        assert np.allclose(geo.gamma_to_z(g).real, r, atol=1e-8)
    for x in (-5, -2, -1, -0.5, -0.2, 0.2, 0.5, 1, 2, 5):
        g = geo.smith_reactance_arc(x)[:-1]
        assert np.allclose(geo.gamma_to_z(g).imag, x, atol=1e-8 * max(1, abs(x)))
        steps = np.abs(np.diff(geo.smith_reactance_arc(x)))
        assert steps.max() < 0.05                                       # no wrap-around chord
        assert np.all(np.abs(g) <= 1 + 1e-12)


def test_reach_disk_equals_hyperbolic_circle():
    """Paper eq. (25) vs SI (S2.7): same set."""
    for _ in range(50):
        za = RNG.uniform(0.1, 3) + 1j * RNG.normal()
        lam = RNG.uniform(0.1, 3)
        c, rad = R.reach_disk_z(za, lam)
        pts = c + rad * np.exp(1j * np.linspace(0, 2 * np.pi, 73))
        d = 2 * np.arctanh(m.contrast_z(pts, za))
        assert np.allclose(d, lam, atol=1e-8)
        assert za.real * math.exp(-lam) == pytest.approx(c.real - rad)


def test_matchable_uses_conjugate():
    za = 1.0 + 0.5j
    zl = 1.0 - 0.5j                     # conjugate equals Z_A: matchable with zero budget
    assert R.matchable(zl, za, 1e-9)
    assert not R.matchable(za, za, 0.5)  # Z_L* = 1 − 0.5j is ≈0.9 away from Z_A


def test_horocycle_formula_and_monotone_phase():
    for _ in range(50):
        s = RNG.uniform(0.55, 0.95)
        t1 = RNG.uniform(0.05, 1.5)
        h = R.horocycle_symmetric(s, t1)
        pts = h.points(200001)
        assert geo.path_length_gamma(pts) == pytest.approx(h.lam, rel=1e-6)
        ph = np.unwrap(np.angle(pts))
        assert np.all(np.diff(ph) > 0)
        assert abs(ph[-1] - ph[0]) == pytest.approx(h.phi, rel=1e-9)
        assert np.abs(pts).min() == pytest.approx(2 * s - 1, rel=1e-6)


def test_improved_cell_general_random():
    for _ in range(20):
        rs = RNG.uniform(0.5, 5)
        z0 = RNG.uniform(20, 400)
        xs = -RNG.uniform(200, 600)
        xe = xs + RNG.uniform(30, 150)
        lam = (xe - xs) / rs
        phimax = 2 * math.pi - R.theta1_for(lam, 0.5)
        phi = RNG.uniform(math.pi + 0.1, phimax - 0.05)
        cell = cells.improved_horocycle_cell(rs, xs, xe, z0, phi)
        x = np.linspace(xs, xe, 100001)
        ge = geo.z_to_gamma(rs + 1j * x, z0)
        r = cell.response(ge)
        assert np.max(np.abs(r - cell.automorphism(ge))) < 1e-10
        assert geo.path_length_gamma(r) == pytest.approx(lam, rel=1e-6)
        assert np.abs(r).min() == pytest.approx(cell.horocycle.t_min, rel=1e-6)
        ph = np.unwrap(np.angle(r))
        assert abs(ph[-1] - ph[0]) == pytest.approx(phi, rel=1e-6)


def test_element_count_random_networks():
    """SI S21 item 6 (reduced): Φ < N·360° for N varactors in Haar-random lossless networks."""
    for N in (1, 2):
        for _ in range(15):
            u = rand_unitary(2 + N)
            rs = RNG.uniform(0.002, 0.05, N)
            c = np.geomspace(RNG.uniform(0.05, 0.5), RNG.uniform(2, 40), 2500)
            t = []
            for cc in c:
                gam = np.diag(geo.z_to_gamma(rs - 1j / cc))
                t.append(mx.terminated_response(u, gam, [0, 1], list(range(2, 2 + N)))[1, 0])
            t = np.array(t)
            if np.min(np.abs(t)) < 1e-6:
                continue
            travel = np.sum(np.abs(np.diff(np.unwrap(np.angle(t)))))
            assert travel < N * 2 * math.pi


def test_endpoint_law_matches_matrix_distance():
    for _ in range(50):
        u0, u1 = rand_unitary(3), rand_unitary(3)
        ell = RNG.uniform(0.05, 1)
        rho = math.exp(-ell)
        assert mx.matrix_distance(rho * u0, rho * u1) == pytest.approx(mx.endpoint_distance_unitary(u0, u1, ell), rel=1e-8)


def test_rank_switch_matrix():
    """SI S15.3: bar→in-phase cross rank 2; bar→quadrature cross rank 4."""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)

    def s_of(t):
        z = np.zeros((2, 2))
        return np.block([[z, t], [t.T, z]])

    assert mx.numerical_rank(s_of(sx) - s_of(np.eye(2))) == 2
    assert mx.numerical_rank(s_of(1j * sx) - s_of(np.eye(2))) == 4
    assert R.rank_rule(s_of(np.eye(2)), s_of(1j * sx), 3).verdict == R.EXCLUDED


def test_two_state_attainment_random():
    for _ in range(100):
        g1, g2 = rand_disk(2, 0.9)
        d = float(geo.distance(g1, g2))
        t1 = rand_disk(1, 0.5)[0]
        ang = RNG.uniform(0, 2 * np.pi)
        t2 = complex(geo.automorphism(np.tanh(d / 2) * np.exp(1j * ang), -t1))
        arm = cells.two_state_arm(g1, g2, t1, t2)
        assert arm(g1) == pytest.approx(t1, abs=1e-12)
        assert arm(g2) == pytest.approx(t2, abs=1e-10)
        kap2 = float(m.kappa_from_d(d)) ** 2
        assert abs(t1 - t2) ** 2 == pytest.approx(kap2 / 4 * (1 - abs(t1) ** 2) * (1 - abs(t2) ** 2), rel=1e-8)


def test_quarter_wave_spdt_minimum():
    ron, roff, coff, f = 1.5, 3.0, 50e-15, 10e9
    w = 2 * math.pi * f
    zopt = math.sqrt(ron / roff) / (w * coff)
    fc = 1 / (2 * math.pi * coff * math.sqrt(ron * roff))
    assert R.quarter_wave_spdt_loss(ron, roff, coff, f, zopt) == pytest.approx(2 * f / fc)
    for z in (zopt * 0.5, zopt * 2):
        assert R.quarter_wave_spdt_loss(ron, roff, coff, f, z) > 2 * f / fc


def test_frequency_ceiling_interpolation_no_extrapolation():
    f = np.array([1, 2, 3, 4, 5.0]) * 1e9
    res = 10 / (f / 1e9)
    out = R.frequency_ceiling(f, res, 4.0)
    assert out["status"] == "ceiling-in-band" and 2e9 < out["f_ceiling"] < 3e9
    assert R.frequency_ceiling(f, res, 1.0)["status"] == "passes-whole-band"
    assert R.frequency_ceiling(f, res, 20.0)["status"] == "fails-whole-band"


def test_verdict_wording_lower_budget_never_excludes():
    lower = el.Budget(10.0, el.LOWER)
    r = R.phase_rule(2 * math.pi, 0.1, lower)
    assert not r.passed and r.verdict == R.INCONCLUSIVE
    r2 = R.phase_rule(2 * math.pi, 0.1, el.Budget(10.0, el.UPPER))
    assert r2.verdict == R.EXCLUDED
    assert R.phase_rule(2 * math.pi, 0.5, el.Budget(100.0)).verdict == R.NOT_EXCLUDED
    assert "achievable" not in (R.NOT_EXCLUDED + R.EXCLUDED + R.INCONCLUSIVE).lower()


def test_input_validation_messages():
    with pytest.raises(ValueError, match="n = C_max/C_min must be > 1"):
        el.Varactor(1, 2e-12, 1e-12, 1e9)
    with pytest.raises(ValueError, match="ℓ_max must be > 0"):
        R.phase_rule(1, 0.0)
    with pytest.raises(ValueError):
        el.TableTrajectory([0, 1], [1 + 1j, -0.1 + 1j])
    with pytest.raises(ValueError, match="monotone"):
        el.TableTrajectory([0, 1], [1 + 1j, 2 + 1j]).upper()


# ---------------------------------------------------------------- rulers (Table S1)
def test_ruler_positions_match_table_s1():
    for v in (1, 1.5, 2, 3, 5, 10, 20):
        assert ru.position("vswr", v) == pytest.approx((v - 1) / (v + 1))
    for v in (20, 10, 6, 3, 2, 1, 0.5):
        assert ru.position("loss", v) == pytest.approx(10 ** (-v / 20))
    for v in (1, 2, 5, 10, 20, 50, 100):
        r = ru.position("l360", v)
        assert 4 * math.pi * r / (1 - r * r) == pytest.approx(v)
    for v in (0.5, 1, 2, 3, 4):
        assert 2 * math.atanh(ru.position("d0", v)) == pytest.approx(v)
    for v in (1, 10, 1e2, 1e3, 1e4, 1e5):
        assert math.exp(ru.position("K", v) * 12) == pytest.approx(v)
    for v in (1, 2, 5, 10, 20, 50, 100, 300):
        assert 2 * math.sinh(ru.position("kappa", v) * 12 / 2) == pytest.approx(v)
    for v in (0.5, 0.9, 0.99, 0.999, 0.9999):
        assert math.tanh(ru.position("rc", v) * 12 / 2) == pytest.approx(v)
    for v in (1, 3, 6, 10, 20, 30, 40):
        assert 20 * math.log10(math.cosh(ru.position("ml", v) * 12 / 2)) == pytest.approx(v)
    for key in ("vswr", "loss", "l360", "d0", "d", "K", "kappa", "rc", "ml"):
        for u in (0.1, 0.37, 0.8):
            assert ru.position(key, ru.value_at(key, u)) == pytest.approx(u)


def test_ruler_applicability_and_reading_line():
    M, O = ru.PlottedQuantity.MATCH, ru.PlottedQuantity.OUTPUT
    assert set(ru.applicable(M)) == {"vswr", "loss", "d0"}
    assert set(ru.applicable(O)) == {"loss", "l360", "d0"}
    assert ru.left_label("loss", M) == "RL (dB)" and ru.left_label("loss", O) == "IL (dB)"
    assert ru.reading_line_extent(["l360", "loss"], O) == ["loss", "l360", "d0"]   # stops at the higher one
    assert "vswr" not in ru.reading_line_extent(["loss"], O)
    assert "l360" not in ru.reading_line_extent(["vswr"], M)
    with pytest.raises(ValueError):
        ru.reading_line_extent(["vswr"], O)
    with pytest.raises(ValueError):
        ru.reading_line_extent(["l360"], M)
