"""Explicit constructions that attain the bounds (SI Notes S9, S10.4, S18 E2; Lemma S2.1)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import geometry as geo
from .rules import solve_symmetric_horocycle, Horocycle


# ---------------------------------------------------------------- E2 cell model
def e2_cell_impedance(c, f=2.4e9, l1=2.5e-9, l2=0.7e-9, r=2.5):
    """Z_cell = jωL1(jωL2 + 1/(jωC) + R)/(jωL1 + jωL2 + 1/(jωC) + R).  SI eq. (S18.1)."""
    w = 2 * math.pi * f
    c = np.asarray(c, dtype=float)
    zb = 1j * w * l2 + 1 / (1j * w * c) + r
    return 1j * w * l1 * zb / (1j * w * l1 + zb)


def e2_cell_gamma(c, f=2.4e9, z0=377.0, **kw):
    """Γ = (Z_cell − Z0)/(Z_cell + Z0).  SI eq. (S18.1)."""
    return geo.z_to_gamma(e2_cell_impedance(c, f, **kw), z0)


# ---------------------------------------------------------------- improved horocycle cell
@dataclass
class ImprovedCell:
    """Line–transformer–line lossless cell carrying a constant-R_s element onto the symmetric
    horocycle segment of the same length and phase travel.  SI S9 Step 5, S18 E2, Lemma S2.1."""

    a: complex
    theta: float              # rad
    line1_deg: float          # from the element
    impedance_ratio: float    # impedance divided by this toward the port
    turns_ratio: float
    line2_deg: float          # to the port
    horocycle: Horocycle
    z0: float

    def response(self, gamma_element, line2_deg=None):
        """Cell reflection for element reflections; optionally with a different output line.

        Changing the output line from θ1 to θ2 rotates the response by 2(θ1 − θ2) (e^{jωt}).
        """
        l2 = self.line2_deg if line2_deg is None else line2_deg
        return geo.compose_line_transformer_line(gamma_element, self.line1_deg, self.impedance_ratio, l2)

    def automorphism(self, gamma_element):
        return geo.automorphism(gamma_element, self.a, self.theta)


def output_rotation_deg(line_from_deg, line_to_deg):
    """Changing the output line from θ1 to θ2 rotates Γ by 2(θ1 − θ2).  SI S18 E2 (5.51° → +168.56°)."""
    return 2 * (line_from_deg - line_to_deg)


def improved_horocycle_cell(rs, x_start, x_end, z0, phi_rad) -> ImprovedCell:
    """General improved single-element cell (Rule 3 construction).

    Element: constant resistance ``rs`` with reactance swept from ``x_start`` to ``x_end``
    (Ω, sweep start first), described in reference ``z0`` so its trajectory is the horocycle
    Re z = rs/z0 tangent at γ = 1.  Target: the symmetric segment 1 − s + s e^{jϑ} of the same
    length Λ = |x_end − x_start|/rs and phase travel ``phi_rad`` (Paper eq. (20)), tangent point
    kept at 1.

    Construction [numerics on top of SI S9 Step 5]: in the half-plane w = jZ/Z0 both horocycles
    are horizontal lines; the orientation-preserving map that carries one onto the other with
    equal arc length is the affine map z' = k z + jβ (k = r_t/r_e > 0, β real), i.e. an
    automorphism fixing γ = 1.  The midpoint of the element's reactance range goes to the
    symmetric point ϑ = π.  The automorphism is then written as e^{jθ}(γ − a)/(1 − a*γ) and
    decomposed as line–transformer–line (SI Lemma S2.1).
    """
    if rs <= 0:
        raise ValueError("R_s must be > 0")
    lam = abs(x_end - x_start) / rs
    h = solve_symmetric_horocycle(lam, phi_rad)
    r_e = rs / z0
    r_t = (1 - h.s) / h.s                      # constant-r circle: center r/(1+r) = 1 − s
    k = r_t / r_e
    x_mid = 0.5 * (x_start + x_end) / z0       # normalized
    beta = -k * x_mid                          # midpoint → x' = 0 (ϑ = π)
    # a = φ^{-1}(0): the element point whose image is the match z' = 1
    z_pre = (1 - 1j * beta) / k
    a = complex(geo.z_to_gamma(z_pre, 1.0))
    theta = float(np.angle((1 - np.conj(a)) / (1 - a)))   # φ(1) = 1
    dec = geo.decompose_automorphism(a, theta)
    return ImprovedCell(a, theta % (2 * math.pi), dec["line1_deg"], dec["impedance_ratio"], dec["turns_ratio"],
                        dec["line2_deg"], h, z0)


def map_element_affine(z_norm, rs, x_start, x_end, z0, s):
    """Image z' = k z + jβ of normalized element impedances (same map as above, for checks)."""
    r_e = rs / z0
    k = ((1 - s) / s) / r_e
    beta = -k * 0.5 * (x_start + x_end) / z0
    return k * np.asarray(z_norm) + 1j * beta


# ---------------------------------------------------------------- two-state attainment (90° hybrid)
def two_state_arm(g1, g2, t1, t2):
    """Automorphism φ with φ(γ1) = t1, φ(γ2) = t2 when d(t1, t2) = d(γ1, γ2).  SI S10.4.

    Map γ1 → 0, rotate so γ2 lands on the ray of the recentred target, map 0 → t1.
    Returns a callable arm reflection Γ_a(γ).  With an ideal 90° hybrid and identical arms,
    the input is matched and S21 = e^{jθ_h} Γ_a (θ_h fixed by the hybrid convention).
    """
    p = complex(geo.recenter(g2, g1))
    q = complex(geo.recenter(t2, t1))
    if not math.isclose(abs(p), abs(q), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("target pair must be at the same distance as the element states")
    rot = np.angle(q) - np.angle(p)

    def arm(g):
        u = np.exp(1j * rot) * geo.recenter(g, g1)
        return geo.automorphism(u, -t1, 0.0)  # inverse of recenter by t1

    return arm
