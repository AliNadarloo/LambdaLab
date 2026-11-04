"""Touchstone import: synthetic files must reproduce the analytic models (brief §5)."""

import itertools
import math

import numpy as np
import pytest

from lambdalab.core import elements as el, geometry as geo, matrix as mx, metrics as m, touchstone as ts

F = np.linspace(1e9, 6e9, 11)
REL = 1e-6


def s_from_z(z, z0):
    """S = (Z − Z0)(Z + Z0)^{-1} for equal real references (test helper)."""
    n = z.shape[-1]
    i = np.eye(n)
    return (z - z0 * i) @ np.linalg.inv(z + z0 * i)


def varactor_states(nstates=9, f=F):
    v = el.Varactor(1.2, 0.3e-12, 1.8e-12, 2e9)
    cs = np.geomspace(v.cmin, v.cmax, nstates)
    return v, cs, [v.z(c, f) for c in cs]       # each: Z(f)


# ---------------------------------------------------------------- one-port varactor, all formats
@pytest.mark.parametrize("fmt,unit,version", list(itertools.product(["RI", "MA", "DB"], ["HZ", "GHZ"], [1, 2])))
def test_varactor_s1p_all_formats(tmp_path, fmt, unit, version):
    v, cs, zs = varactor_states()
    z0 = 50.0
    paths = []
    for c, z in zip(cs, zs):
        p = tmp_path / f"var_{c*1e15:.3f}fF.s1p"
        ts.write_touchstone(p, F, geo.z_to_gamma(z, z0), z0, fmt, unit, version)
        paths.append(p)
    sw = ts.load_sweep(paths, biases=cs)
    fi = 3
    w = 2 * math.pi * F[fi]
    # exact budget: R constant ⇒ the monotone bound and the linear interpolant are the exact length
    exact = v.budget(F[fi]).value
    assert sw.upper_budget(fi) == pytest.approx(exact, rel=REL)
    assert geo.z_polyline_length(sw.impedances(fi)) == pytest.approx(exact, rel=REL)
    # lower estimate equals the analytic polygon of the same states
    g_an = geo.z_to_gamma(np.array([z[fi] for z in zs]), z0)
    assert sw.lower_budget(fi) == pytest.approx(geo.geodesic_polygon_length(g_an), rel=REL)
    assert sw.lower_budget(fi) <= exact
    # end-state d, K, κ
    st = v.two_state(F[fi])
    d = sw.state_distance(0, len(cs) - 1, fi)
    assert d == pytest.approx(st.d, rel=REL)
    assert float(m.K_from_d(d)) == pytest.approx(st.K, rel=REL)
    assert float(m.kappa_from_d(d)) == pytest.approx(st.kappa, rel=REL)
    assert w > 0


# ---------------------------------------------------------------- switch as a strictly passive 2-port
def switch_two_port_z(zs, zp=200.0):
    """T-network: series switch Zs on each arm with a resistive shunt Zp (strictly passive)."""
    return np.array([[zs + zp, zp], [zp, zs + zp]], dtype=complex)


@pytest.mark.parametrize("fmt,unit,version", [("RI", "GHZ", 1), ("MA", "HZ", 2), ("DB", "MHZ", 1), ("DB", "GHZ", 2)])
def test_switch_s2p_matrix_distance(tmp_path, fmt, unit, version):
    sw = el.Switch(2.0, 6.0, 40e-15, 2e9)
    z0 = 50.0
    states = []
    for k, f in enumerate(F):
        z_on, z_off = sw.states_z(f)
        states.append((s_from_z(switch_two_port_z(z_on), z0), s_from_z(switch_two_port_z(z_off), z0)))
    p_on, p_off = tmp_path / "sw_on.s2p", tmp_path / "sw_off.s2p"
    ts.write_touchstone(p_on, F, np.array([a for a, _ in states]), z0, fmt, unit, version)
    ts.write_touchstone(p_off, F, np.array([b for _, b in states]), z0, fmt, unit, version)
    swp = ts.load_sweep([p_on, p_off], biases=[0, 1])
    for fi in (0, 5, 10):
        d_file = swp.state_distance(0, 1, fi)
        d_an = mx.matrix_distance(*states[fi])
        assert d_file == pytest.approx(d_an, rel=REL)
        # impedance-form check: distance from the Z matrices (reference-free)
        z_on, z_off = sw.states_z(F[fi])
        za, zb = switch_two_port_z(z_on), switch_two_port_z(z_off)
        g_alt = [s_from_z(za, 13.0), s_from_z(zb, 13.0)]
        assert mx.matrix_distance(*g_alt) == pytest.approx(d_an, rel=1e-9)


def test_s3p_s4p_round_trip(tmp_path):
    rng = np.random.default_rng(7)
    for n in (3, 4):
        a = rng.normal(size=(len(F), n, n)) + 1j * rng.normal(size=(len(F), n, n))
        b = rng.normal(size=(len(F), n, n)) + 1j * rng.normal(size=(len(F), n, n))
        ra = np.array([x @ x.conj().T + 0.5 * np.eye(n) for x in a])
        xb = np.array([y + y.conj().T for y in b])
        zs = [ra + 1j * xb, ra * 1.7 + 1j * 0.3 * xb]
        s_states = [np.array([s_from_z(zz, 50.0) for zz in z]) for z in zs]
        for fmt, unit, version in (("RI", "HZ", 1), ("MA", "GHZ", 2), ("DB", "KHZ", 2)):
            paths = []
            for k, s in enumerate(s_states):
                p = tmp_path / f"dev{n}_{fmt}_{version}_{k}V.s{n}p"
                ts.write_touchstone(p, F, s, 50.0, fmt, unit, version)
                paths.append(p)
            swp = ts.load_sweep(paths)
            assert list(swp.bias) == [0.0, 1.0]
            for fi in (0, 7):
                assert swp.state_distance(0, 1, fi) == pytest.approx(mx.matrix_distance(s_states[0][fi], s_states[1][fi]), rel=REL)
                d_lineel = mx.matrix_line_element_z(zs[0][fi], 1e-7 * (zs[1][fi] - zs[0][fi])) / 1e-7
                g0 = s_states[0][fi]
                g1 = s_from_z(zs[0][fi] + 1e-7 * (zs[1][fi] - zs[0][fi]), 50.0)
                assert mx.matrix_line_element(g0, g1 - g0) / 1e-7 == pytest.approx(d_lineel, rel=1e-5)
            # any coefficient as a scalar trajectory
            assert swp.coefficient(0, 1, 2)[1] == pytest.approx(s_states[1][2, 0, 1], rel=REL)


def test_renormalize_50_to_75_preserves_lambda_and_d(tmp_path):
    sw = el.Switch(2.0, 6.0, 40e-15, 2e9)
    sa = np.array([s_from_z(switch_two_port_z(sw.states_z(f)[0]), 50.0) for f in F])
    sb = np.array([s_from_z(switch_two_port_z(sw.states_z(f)[1]), 50.0) for f in F])
    pa, pb = tmp_path / "a_0V.s2p", tmp_path / "b_1V.s2p"
    ts.write_touchstone(pa, F, sa, 50.0)
    ts.write_touchstone(pb, F, sb, 50.0)
    A, B = ts.load(pa), ts.load(pb)
    A75, B75 = A.renormalize(75.0), B.renormalize(75.0)
    assert np.allclose(A75.z0, 75.0)
    for fi in range(len(F)):
        assert mx.matrix_distance(A75.s[fi], B75.s[fi]) == pytest.approx(mx.matrix_distance(A.s[fi], B.s[fi]), rel=1e-9)
    # one-port varactor trajectory Λ unchanged
    v, cs, zs = varactor_states(200)
    g50 = np.array([geo.z_to_gamma(z[4], 50.0) for z in zs])
    g75 = np.array([geo.z_to_gamma(z[4], 75.0) for z in zs])
    assert geo.geodesic_polygon_length(g50) == pytest.approx(geo.geodesic_polygon_length(g75), rel=1e-9)


def test_embeddings_from_s2p(tmp_path):
    """Lossless .s2p embedding preserves Λ; lossy one never increases it (Theorem 1)."""
    v = el.Varactor(1.2, 0.3e-12, 1.8e-12, 2e9)
    cs = v.sweep_c(4001)
    f0 = 2e9
    zl = v.z(cs, f0)
    # lossless: line 37° – transformer N=2.3 – line 81°, as an S-matrix (reciprocal, unitary)
    def two_port_from_map(a, theta):
        # φ(γ) = e^{jθ}(γ − a)/(1 − a*γ) realized by S11 = −e^{jθ}a, S22 = a*, S12 = S21 = e^{jθ/2}√(1−|a|²)
        t = np.exp(1j * theta / 2) * math.sqrt(1 - abs(a) ** 2)
        return np.array([[-np.exp(1j * theta) * a, t], [t, np.conj(a)]])
    a = 0.6 * np.exp(0.7j)
    s_ll = two_port_from_map(a, 1.1)
    assert np.allclose(s_ll.conj().T @ s_ll, np.eye(2))
    s_lossy = 0.8 * s_ll
    for name, s, rel in (("lossless", s_ll, "eq"), ("lossy", s_lossy, "le")):
        p = tmp_path / f"{name}.s2p"
        ts.write_touchstone(p, [f0, f0 * 1.01], np.array([s, s]), 50.0, "MA", "GHZ", 2)
        net = ts.load(p)
        lam_in = []
        for z in zl:
            red = ts.reduce_ports(net, [0], {1: z})
            lam_in.append(red.s[0, 0, 0])
        lam_in = np.array(lam_in)
        g_el = geo.z_to_gamma(zl, 50.0)
        if name == "lossless":
            assert np.allclose(lam_in, geo.automorphism(g_el, a, 1.1), atol=1e-12)   # SI Lemma S2.1
        L_out = geo.path_length_gamma(lam_in)
        L_el = geo.path_length_gamma(g_el)
        if rel == "eq":
            assert L_out == pytest.approx(L_el, rel=1e-6)
        else:
            assert L_out < L_el


def test_port_reduction_terminations_hand_computed(tmp_path):
    s = np.array([[0.1 + 0.2j, 0.7 - 0.1j], [0.6 + 0.05j, -0.3 + 0.25j]])
    p = tmp_path / "net.s2p"
    ts.write_touchstone(p, [1e9, 2e9], np.array([s, s]), 50.0, "RI", "GHZ", 1)
    net = ts.load(p)
    for term, gl in (("matched", 0.0), ("open", 1.0), ("short", -1.0), (25 + 10j, (25 + 10j - 50) / (25 + 10j + 50))):
        red = ts.reduce_ports(net, [0], {1: term})
        hand = s[0, 0] + s[0, 1] * s[1, 0] * gl / (1 - s[1, 1] * gl)
        assert red.s[0, 0, 0] == pytest.approx(hand, abs=1e-12)
    # another file as the load
    pl = tmp_path / "load.s1p"
    ts.write_touchstone(pl, [0.5e9, 3e9], np.array([0.3 - 0.4j, 0.3 - 0.4j]), 50.0)
    red = ts.reduce_ports(net, [0], network_loads=[(ts.load(pl), [1])])
    gl = 0.3 - 0.4j
    assert red.s[0, 0, 0] == pytest.approx(s[0, 0] + s[0, 1] * s[1, 0] * gl / (1 - s[1, 1] * gl), abs=1e-12)
    with pytest.raises(ValueError, match="need a termination"):
        ts.reduce_ports(net, [0])


def test_non_passive_file_warns(tmp_path):
    p = tmp_path / "active.s1p"
    ts.write_touchstone(p, F, np.full(len(F), 1.05 + 0j), 50.0)
    ds = ts.load(p)
    assert any("not passive" in w for w in ds.warnings)
    q = tmp_path / "ok.s1p"
    ts.write_touchstone(q, F, np.full(len(F), 0.5j), 50.0)
    assert not ts.load(q).warnings


def test_y_and_z_parameter_files(tmp_path):
    z = np.array([[60 + 10j, 20], [20, 45 - 30j]])
    s = s_from_z(z, 50.0)
    pz = tmp_path / "zpar.s2p"
    ts.write_touchstone(pz, [1e9, 2e9], np.array([z, z]), 50.0, "RI", "GHZ", 1, param="Z")
    assert np.allclose(ts.load(pz).s[0], s, atol=1e-10)
    pz2 = tmp_path / "zpar2.s2p"
    ts.write_touchstone(pz2, [1e9, 2e9], np.array([z, z]), 50.0, "RI", "GHZ", 2, param="Z")
    assert np.allclose(ts.load(pz2).s[0], s, atol=1e-10)
    y = np.linalg.inv(z)
    py = tmp_path / "ypar.s2p"
    ts.write_touchstone(py, [1e9, 2e9], np.array([y, y]), 50.0, "RI", "GHZ", 1, param="Y")
    assert np.allclose(ts.load(py).s[0], s, atol=1e-10)


def test_v2_per_port_reference(tmp_path):
    z = np.array([[60 + 10j, 20], [20, 45 - 30j]])
    z0 = np.array([50.0, 75.0])
    g = np.diag(np.sqrt(z0))
    gi = np.diag(1 / np.sqrt(z0))
    s = gi @ (z - np.diag(z0)) @ np.linalg.inv(z + np.diag(z0)) @ g      # power waves, real refs
    p = tmp_path / "mixed.s2p"
    ts.write_touchstone(p, [1e9, 2e9], np.array([s, s]), z0, "RI", "GHZ", 2)
    ds = ts.load(p)
    assert np.allclose(ds.z0[0], z0)
    assert np.allclose(ds.renormalize(50.0).s[0], s_from_z(z, 50.0), atol=1e-10)


def test_noise_block_ignored(tmp_path):
    s = np.array([[0.1, 0.8], [0.8, 0.1]], dtype=complex)
    p = tmp_path / "noise.s2p"
    ts.write_touchstone(p, [1e9, 2e9], np.array([s, s]), 50.0, "MA", "GHZ", 1)
    with open(p, "a") as fh:
        fh.write("! noise parameters\n1 0.5 0.3 45 0.2\n2 0.6 0.3 50 0.2\n")
    ds = ts.load(p)
    assert ds.s.shape == (2, 2, 2) and np.allclose(ds.s[0], s, atol=1e-12)


def test_bias_parsing_and_csv(tmp_path):
    assert ts.parse_bias("varactor_3p5V.s1p") == 3.5
    assert ts.parse_bias("dev_bias=-1.25.s2p") == -1.25
    assert ts.parse_bias("state_12.s1p") == 12
    csvp = tmp_path / "states.csv"
    v, cs, zs = varactor_states(5)
    with open(csvp, "w") as fh:
        fh.write("bias,freq_hz,S11_re,S11_im\n")
        for k, z in enumerate(zs):
            g = geo.z_to_gamma(z, 50.0)
            for f, gg in zip(F, g):
                fh.write(f"{k},{float(f)!r},{float(gg.real)!r},{float(gg.imag)!r}\n")
    swp = ts.read_states_csv(csvp)
    assert swp.state_distance(0, 4, 2) == pytest.approx(float(geo.distance(geo.z_to_gamma(zs[0][2], 50), geo.z_to_gamma(zs[4][2], 50))), rel=1e-12)


def test_series_element_two_port_uses_s20_limit():
    """A series element 2-port has an exactly lossless even mode; SI S20 limit gives the odd-mode distance."""
    def series(z):
        return np.array([[z / (z + 2), 2 / (z + 2)], [2 / (z + 2), z / (z + 2)]])
    z1, z2 = 1 + 0.5j, 3 - 40j
    d, ok = mx.matrix_distance_limit(series(z1), series(z2))
    assert ok and d == pytest.approx(float(geo.distance(geo.z_to_gamma(z1, 2), geo.z_to_gamma(z2, 2))), rel=1e-6)
    d2, ok2 = mx.matrix_distance_limit(np.diag([1, 0.3]), np.diag([1j, 0.3]))
    assert not ok2 and math.isinf(d2)


# ---------------------------------------------------------------- MDIF and H-parameters
def test_mdif_acdata_via_skrf(tmp_path):
    import skrf
    from skrf.io.mdif import Mdif
    v, cs, zs = varactor_states(5)
    freq = skrf.Frequency.from_f(F, unit="Hz")
    nets = [skrf.Network(frequency=freq, s=geo.z_to_gamma(z, 50.0).reshape(-1, 1, 1), z0=50, name=f"b{k}")
            for k, z in enumerate(zs)]
    p = tmp_path / "sweep.mdf"
    Mdif.write(skrf.NetworkSet(nets), str(p), values={"Vb": list(range(4, -1, -1))}, data_types={"Vb": "double"})
    swp = ts.read_mdif(p)
    assert list(swp.bias) == [0, 1, 2, 3, 4]
    an = float(geo.distance(geo.z_to_gamma(zs[0][3], 50), geo.z_to_gamma(zs[-1][3], 50)))
    assert swp.state_distance(0, 4, 3) == pytest.approx(an, rel=REL)     # bias 0 ↔ last network


def test_mdif_vendor_style(tmp_path):
    s = np.array([[0.2 * np.exp(0.3j), 0.7 * np.exp(-1j)], [0.6 * np.exp(-1.1j), 0.3 * np.exp(2j)]])
    lines = []
    for vb, scale in ((5.0, 1.0), (3.0, 0.9)):
        lines += [f"VAR Vd(1) = {vb}", "VAR Temp(1) = 25", "BEGIN Block_AC", "DATA",
                  "% freqW(real) S11dB(real) S11Ang(real) S21dB(real) S21Ang(real) S12dB(real) S12Ang(real) S22dB(real) S22Ang(real)"]
        for f in (1e9, 2e9):
            vals = []
            for (r, c) in ((0, 0), (1, 0), (0, 1), (1, 1)):
                x = s[r, c] * scale
                vals += [20 * math.log10(abs(x)), math.degrees(np.angle(x))]
            lines.append(f"{f:.0f} " + " ".join(f"{q:.12g}" for q in vals))
        lines += ["END", "BEGIN Block_NF", "% freqW(real) NF(real)", "1000000000 4.9", "END"]
    p = tmp_path / "vendor.mdf"
    p.write_text("\n".join(lines))
    swp = ts.read_mdif(p)
    assert list(swp.bias) == [3.0, 5.0]
    assert np.allclose(swp.states[1].s[0], s, atol=1e-9)
    assert np.allclose(swp.states[0].s[1], 0.9 * s, atol=1e-9)


def h_from_z(z):
    det = z[0, 0] * z[1, 1] - z[0, 1] * z[1, 0]
    return np.array([[det / z[1, 1], z[0, 1] / z[1, 1]], [-z[1, 0] / z[1, 1], 1 / z[1, 1]]])


def test_h_parameter_files(tmp_path):
    z = np.array([[60 + 10j, 20], [25, 45 - 30j]])
    s = s_from_z(z, 50.0)
    h = h_from_z(z)
    p2 = tmp_path / "h2.s2p"
    ts.write_touchstone(p2, [1e9, 2e9], np.array([h, h]), 50.0, "MA", "GHZ", 2, param="H")
    assert np.allclose(ts.load(p2).renormalize(50.0).s[0], s, atol=1e-9)
    p1 = tmp_path / "h1.s2p"
    ts.write_touchstone(p1, [1e9, 2e9], np.array([h, h]), 1.0, "RI", "GHZ", 1, param="H")
    assert np.allclose(ts.load(p1).renormalize(50.0).s[0], s, atol=1e-9)
    p3 = tmp_path / "h3.s2p"
    ts.write_touchstone(p3, [1e9, 2e9], np.array([h, h]), 50.0, "RI", "GHZ", 1, param="H")
    with pytest.raises(ValueError, match="H/G"):
        ts.load(p3)
