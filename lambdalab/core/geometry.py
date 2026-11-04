"""Hyperbolic geometry of the reflection disk (SI Notes S2, S5, S9; Paper §II, §VI)."""

from __future__ import annotations

import numpy as np

NEPER_TO_DB = 20.0 / np.log(10.0)  # 8.686 (Paper §V: IL = 8.686 ℓ dB)


# ---------------------------------------------------------------- impedance maps
def z_to_gamma(z, z0=1.0):
    """γ = (Z − Z0)/(Z + Z0).  SI S2.3 (Smith grid), S3.4, S5."""
    z = np.asarray(z, dtype=complex)
    return (z - z0) / (z + z0)


def gamma_to_z(g, z0=1.0):
    """Cayley map Z = Z0(1 + γ)/(1 − γ).  SI S2.4."""
    g = np.asarray(g, dtype=complex)
    return z0 * (1 + g) / (1 - g)


# ---------------------------------------------------------------- automorphisms
def automorphism(g, a, theta=0.0):
    """Disk automorphism φ(γ) = e^{jθ}(γ − a)/(1 − a*γ).  SI eq. (S2.1).  |a| < 1."""
    g = np.asarray(g, dtype=complex)
    if abs(a) >= 1:
        raise ValueError("automorphism requires |a| < 1")
    return np.exp(1j * theta) * (g - a) / (1 - np.conj(a) * g)


def recenter(g, g1):
    """Re-centering γ ↦ (γ − γ1)/(1 − γ1*γ): γ1 goes to 0.  Paper §VI, SI S17.3."""
    return automorphism(g, g1, 0.0)


def line_map(g, beta_l):
    """Lossless line of electrical length βl (rad): γ ↦ e^{−2jβl}γ.  SI Lemma S2.1 proof."""
    return np.exp(-2j * beta_l) * np.asarray(g, dtype=complex)


def transformer_a(n_ratio):
    """Real automorphism parameter of an ideal transformer with Z_in = Z_L/N².

    a = (N² − 1)/(N² + 1).  SI Lemma S2.1 proof.  ``n_ratio`` is N (turns ratio).
    """
    n2 = float(n_ratio) ** 2
    return (n2 - 1.0) / (n2 + 1.0)


def transformer_map(g, n_ratio):
    """Ideal transformer, Z_in = Z_L/N²: γ ↦ (γ − a)/(1 − aγ), a = (N²−1)/(N²+1).  SI Lemma S2.1."""
    a = transformer_a(n_ratio)
    g = np.asarray(g, dtype=complex)
    return (g - a) / (1 - a * g)


def decompose_automorphism(a, theta):
    """Line–transformer–line realization of φ(γ) = e^{jθ}(γ−a)/(1−a*γ).  SI Lemma S2.1 proof.

    Writing a = |a|e^{jα}, φ = rotation e^{j(θ+α)} ∘ real map (·−|a|)/(1−|a|·) ∘ rotation e^{−jα}.
    With a line multiplying γ by e^{−2jβl} (e^{jωt}):

    * line 1 (from the element): e^{−2jβl1} = e^{−jα}  →  βl1 = α/2 (mod π)
    * transformer: real map with |a| = (N²−1)/(N²+1)  →  Z divided by N² = (1+|a|)/(1−|a|)
      toward the port
    * line 2 (to the port): e^{−2jβl2} = e^{j(θ+α)}  →  βl2 = −(θ+α)/2 (mod π)

    Returns dict with electrical lengths in degrees in [0, 180), the impedance ratio N²
    and the turns ratio N.
    """
    ma = abs(a)
    alpha = np.angle(a) if ma > 0 else 0.0
    bl1 = np.mod(np.degrees(alpha / 2.0), 180.0)
    bl2 = np.mod(np.degrees(-(theta + alpha) / 2.0), 180.0)
    ratio = (1 + ma) / (1 - ma)
    return {"line1_deg": bl1, "impedance_ratio": ratio, "turns_ratio": np.sqrt(ratio), "line2_deg": bl2}


def compose_line_transformer_line(g, line1_deg, impedance_ratio, line2_deg):
    """Apply line1 → transformer (Z divided by ``impedance_ratio`` toward port) → line2.  SI Lemma S2.1."""
    g1 = line_map(g, np.radians(line1_deg))
    g2 = transformer_map(g1, np.sqrt(impedance_ratio))
    return line_map(g2, np.radians(line2_deg))


# ---------------------------------------------------------------- distances
def pseudo_distance(g1, g2):
    """ρ(γ1, γ2) = |(γ2 − γ1)/(1 − γ1*γ2)|.  SI eq. (S2.4); contrast r_c, Paper eq. (3)."""
    g1 = np.asarray(g1, dtype=complex)
    g2 = np.asarray(g2, dtype=complex)
    return np.abs((g2 - g1) / (1 - np.conj(g1) * g2))


def distance(g1, g2):
    """Hyperbolic distance d = 2 atanh ρ.  SI eq. (S2.6)."""
    return 2.0 * np.arctanh(pseudo_distance(g1, g2))


def distance_from_center(g):
    """d(0, γ) = 2 atanh|γ| = ln VSWR.  Paper Prop. 1.1, SI S3.2."""
    return 2.0 * np.arctanh(np.abs(np.asarray(g, dtype=complex)))


def line_element(g, dg):
    """dΛ = 2|dγ|/(1 − |γ|²).  Paper eq. (4), SI eq. (S2.6)."""
    g = np.asarray(g, dtype=complex)
    return 2.0 * np.abs(dg) / (1.0 - np.abs(g) ** 2)


def line_element_z(z, dz):
    """dΛ = |dZ|/Re Z (reference impedance cancels).  Paper eq. (4), SI eqs. (S2.8), (S5.1)."""
    z = np.asarray(z, dtype=complex)
    return np.abs(dz) / z.real


# ---------------------------------------------------------------- trajectory length
def path_length_gamma(g):
    """Length of a densely sampled reflection trajectory by eq. (4).  Paper (4) [numerics].

    Midpoint rule on the Poincaré line element; second-order accurate. Use a fine
    sampling of a smooth trajectory. For sparse *measured* samples use
    :func:`geodesic_polygon_length` instead (SI S6.7).
    """
    g = np.asarray(g, dtype=complex)
    if np.any(np.abs(g) >= 1):
        raise ValueError("trajectory touches or leaves the unit disk (lossless or active state)")
    dg = np.diff(g)
    gm = 0.5 * (g[1:] + g[:-1])
    return float(np.sum(2.0 * np.abs(dg) / (1.0 - np.abs(gm) ** 2)))


def cumulative_length_gamma(g):
    """Cumulative Λ from the first sample (start of sweep), midpoint rule.  Paper (4) [numerics]."""
    g = np.asarray(g, dtype=complex)
    dg = np.diff(g)
    gm = 0.5 * (g[1:] + g[:-1])
    return np.concatenate([[0.0], np.cumsum(2.0 * np.abs(dg) / (1.0 - np.abs(gm) ** 2))])


def geodesic_polygon_length(g):
    """Σ d(γ_i, γ_{i+1}) over samples — a LOWER estimate of the path length.  SI S6.7 item 2."""
    g = np.asarray(g, dtype=complex)
    return float(np.sum(distance(g[:-1], g[1:])))


def z_polyline_segment_length(za, zb):
    """Exact length of the straight segment Za→Zb in the impedance half-plane.

    ∫|dZ|/Re Z along Z(t) = Za + t(Zb − Za) = |ΔZ| ln(R_b/R_a)/(R_b − R_a) (|ΔZ|/R_a if R_a = R_b).
    Eq. (4) evaluated on the linear interpolant (SI S6.7 item 3; E3 'linear interpolation').
    """
    za = complex(za)
    zb = complex(zb)
    dz = abs(zb - za)
    ra, rb = za.real, zb.real
    if ra <= 0 or rb <= 0:
        raise ValueError("Re Z must be positive")
    x = (rb - ra) / ra
    if abs(x) < 1e-4:   # log(1+x)/x by its series, avoids cancellation when R_a ≈ R_b [numerics]
        return dz / ra * (1 - x / 2 + x * x / 3 - x ** 3 / 4)
    return dz * np.log1p(x) / (rb - ra)


def z_polyline_length(z):
    """Length of the linear interpolant of impedance samples (an ESTIMATE).  SI S18 E3."""
    z = np.asarray(z, dtype=complex)
    return float(sum(z_polyline_segment_length(z[i], z[i + 1]) for i in range(len(z) - 1)))


def monotone_upper_bound_z(z):
    """Rigorous upper bound on Λ when R(q) and X(q) are monotone between samples.

    Λ_ab ≤ |X_b − X_a|/min(R_a, R_b) + |ln(R_a/R_b)|, summed over intervals.  SI S18 E3.
    """
    z = np.asarray(z, dtype=complex)
    r, x = z.real, z.imag
    if np.any(r <= 0):
        raise ValueError("Re Z must be positive")
    tot = 0.0
    for i in range(len(z) - 1):
        tot += abs(x[i + 1] - x[i]) / min(r[i], r[i + 1]) + abs(np.log(r[i] / r[i + 1]))
    return float(tot)


# ---------------------------------------------------------------- circles
def hyperbolic_circle(g1, D):
    """Euclidean center and radius of {γ : d(γ, γ1) ≤ D}.  SI eq. (S2.7), Paper §VI.

    r = tanh(D/2); c_D = (1 − r²)γ1/(1 − r²|γ1|²); R_D = r(1 − |γ1|²)/(1 − r²|γ1|²).
    The center is NOT γ1: it lies between γ1 and the chart center.
    """
    g1 = complex(g1)
    r = np.tanh(D / 2.0)
    den = 1 - r * r * abs(g1) ** 2
    return (1 - r * r) * g1 / den, r * (1 - abs(g1) ** 2) / den


def circle_points(center, radius, n=721):
    """Points on a Euclidean circle (for drawing) [numerics]."""
    t = np.linspace(0, 2 * np.pi, n)
    return center + radius * np.exp(1j * t)


def hyperbolic_circle_area(D):
    """Hyperbolic area 4π sinh²(D/2), independent of the center.  SI S2.3."""
    return 4 * np.pi * np.sinh(D / 2) ** 2


# ---------------------------------------------------------------- horocycles
def horocycle_point(s, vartheta, tangent_angle=0.0):
    """Horocycle of Euclidean radius s tangent at e^{j·tangent_angle}: e^{jα}(1 − s + s e^{jϑ}).  SI S9.1 Step 3."""
    return np.exp(1j * tangent_angle) * (1 - s + s * np.exp(1j * np.asarray(vartheta, dtype=float)))


def horocycle_length(s, va, vb):
    """Λ(ϑa, ϑb) = [cot(ϑa/2) − cot(ϑb/2)]/(1 − s).  SI eq. (S9.2)."""
    return (1 / np.tan(va / 2) - 1 / np.tan(vb / 2)) / (1 - s)


def horocycle_of_resistance(r_norm):
    """Constant-resistance circle r = R/Z0: center r/(1+r), radius 1/(1+r) (a horocycle at γ=1).  SI S2.3."""
    return r_norm / (1 + r_norm), 1 / (1 + r_norm)


# ---------------------------------------------------------------- Smith grid
def smith_resistance_circle(r, n=721):
    """Constant-resistance circle as points (keeps Re z = r exactly).  SI S2.3.

    Parametrized through z = r + jx with x = tan(t) mapped by γ = (z−1)/(z+1); the point
    γ = 1 (x → ±∞) closes the circle.
    """
    t = np.linspace(-np.pi / 2, np.pi / 2, n)[1:-1]
    x = np.tan(t)
    g = z_to_gamma(r + 1j * x)
    return np.concatenate([[1.0 + 0j], g, [1.0 + 0j]])


def smith_reactance_arc(x, r_max=1e4, n=721):
    """Constant-reactance arc inside the disk, from the rim (r=0) to γ=1, no wrap-around chord.

    Points are generated along z = r + jx with r from 0 to ∞ (monotone), so Im z = x holds
    on the whole path and consecutive points are adjacent on the arc.  SI S2.3.
    """
    u = np.linspace(0, 1, n)
    rr = np.concatenate([[0.0], np.tan(u[1:-1] * np.pi / 2)])
    g = z_to_gamma(rr + 1j * x)
    return np.concatenate([g, [1.0 + 0j]])
