"""Guided procedures (SI Note S17.4, Procedures A–H) and the built-in E2 tutorial (Figs. S2–S5)."""

from __future__ import annotations

import math

PROCEDURES = {
    "phase": ("A. Continuous phase specification", [
        "Plot the element trajectory; ticks every ΔΛ give its budget Λ (counted from the start ●).",
        "Find the price ring of the allowed peak loss and read Λ360 on it (or on the Λ360 ruler).",
        "Required budget = Λ360·Φ/2π. If it exceeds an upper bound on Λ, the specification is excluded for "
        "this element model in every passive circuit; otherwise it is not excluded.",
        "Utilization = required/Λ — the share of the budget the topology must deliver."]),
    "bit": ("B. Two-state specification", [
        "Compute r_c or d from the two element impedances, or click state 1 and re-center on it.",
        "Read d, K and κ on the right rulers (dashed marker).",
        "Apply the rule: 180° bit |t| ≤ (√K−1)/(√K+1); any Δφ: sinh ℓ ≥ 2 sin(Δφ/2)/κ."]),
    "spst": ("B. Two-state specification", [
        "Compute d (right rulers) for the two states.",
        "Ideal isolation: |t_on| ≤ r_c; otherwise κ² ≥ 4(√L2−√L1)²/[(L1−1)(L2−1)]."]),
    "spdt": ("B. Two-state specification", ["Read K on the right rulers; SPDT/SPnT: 1−η ≥ 2√K/(K+1)."]),
    "filter": ("B. Two-state specification", ["Passband/rejection at f0: κ(f0)² ≥ 4(√Ls−√Lp)²/[(Lp−1)(Ls−1)], "
                                              "at every f0 of the tuning range (see the sweep tab)."]),
    "pattern": ("B. Two-state specification", ["Settings must be δ = 2 arcosh[(1−ηc)/(1−η)] apart; compare with d."]),
    "cell": ("C. Single-element cell design (horocycle)", [
        "Plot the cell and tick it: the varactor's circle is a horocycle; Λ and Φ follow from the ticks.",
        "Draw the ceiling: the price ring of price 2πΛ/Φ. No passive cell keeps its amplitude above it.",
        "Read the worst amplitude of the given cell (triangle) on the loss ruler.",
        "Place the segment symmetrically with the same Λ and Φ (eq. (20)); its minimum is attained by an "
        "explicit line–transformer–line cell (notes)."]),
    "tuner": ("D/G. Impedance tuner coverage and reach", [
        "Draw the VSWR-S circle (radius (S−1)/(S+1), hyperbolic radius ln S).",
        "One tolerance disk of mismatch loss ML has hyperbolic radius 2 arcosh 10^(ML/20).",
        "States needed ≥ (S−1)²/[4S(10^(ML/10)−1)]; continuous tuners: Λ1Λ2 ≥ 4(S−1)²/S.",
        "Reach: impedances within d ≤ Λ of Z_A (circle centre is between γ_A and the chart centre). "
        "A load is matchable only if its conjugate Z_L* lies inside."]),
    "atten": ("F. Variable attenuator", [
        "Mark the rings of the smallest and largest loss.",
        "Read both radii on the d(0,γ) ruler; the shortest path is radial, so Λ_req = ln[tanh(ℓ2/2)/tanh(ℓ1/2)].",
        "Compare with the element budget."]),
    "element": ("H. Budget of any tuning element", [
        "Plot the element's impedance over its control range in any reference Z0 (the budget does not depend on it).",
        "Ticks integrate |dZ|/Re Z; constant-R elements run on an r-circle, constant-Q on an arc through short and open; "
        "a switch is a pair of points (Procedure B)."]),
    "vecmod": ("Vector modulator", ["Two continuous controls must cover the target disk: Λ1Λ2 ≥ 16ρ²/(1−ρ²)."]),
}

FREQ_NOTE = ("E. Frequency ceiling: varactor budgets scale with 1/f. The Band tab marks every frequency where "
             "the budget still reaches the requirement.")


def procedure_html(template):
    title, steps = PROCEDURES.get(template, ("", []))
    if not steps:
        return ""
    items = "".join(f"<li style='margin-bottom:6px'>{s}</li>" for s in steps)
    return f"<b>{title}</b> (SI Note S17.4)<ol>{items}</ol><p style='color:gray'>{FREQ_NOTE}</p>"


# ------------------------------------------------------------------ E2 tutorial (Figs. S2–S5)
def tutorial_steps():
    """Each step: text, state overrides, divider radius, ruler keys read."""
    lam, phi = 45.15034, math.radians(334.2433)
    rho_ceil = math.exp(-math.asinh(phi / lam))
    return [
        dict(title="Step 1 — plot the element (Fig. S2)",
             text="Reflection of the single-varactor cell model at 2.4 GHz (Z0 = 377 Ω), from C = 0.47 pF (●) to "
                  "2.35 pF (■), with a tick every ΔΛ = 5. The ticks crowd near the rim, where the varactor is nearly "
                  "lossless. Nine full intervals and a remainder: Λ = 45.15 by integration. The phase travel is "
                  "164° + 170° ≈ 334°.",
             step=1, divider=None, keys=None, angle=-55.0, circle=False),
        dict(title="Step 2 — draw the ceiling (Fig. S3)",
             text=f"A full turn may cost at most Λ360 = 360° × Λ/Φ = 360 × 45.15/334.2 = 48.6. Set the dividers from "
                  f"the left end of the Λ360 ruler to 48.6 and swing them onto the chart: the dashed circle of radius "
                  f"{rho_ceil:.3f}. No passive cell built with this varactor keeps its amplitude above it over 334°; the "
                  f"same line crosses the loss ruler at 1.12 dB.",
             step=2, divider=rho_ceil, keys=["l360", "loss"], angle=-62.0, circle=False),
        dict(title="Step 3 — read the worst amplitude (Fig. S4)",
             text="The point of the trajectory nearest the centre (▲) is at radius 0.198. Transferred to the loss "
                  "ruler it reads 14.1 dB, far below the ceiling of step 2.",
             step=3, divider=0.19775, keys=["loss"], angle=-11.41, circle=False),
        dict(title="Step 4 — place the same varactor better (Fig. S5)",
             text="A lossless cell carries the varactor's horocycle onto any other segment of the same length. The "
                  "symmetric segment, with the same nine intervals and the same 334°, comes no closer to the centre "
                  "than 0.437 (▲) = 7.2 dB. The cell: from the varactor, a 102.66° line, an ideal transformer dividing "
                  "the impedance by 62.05, and a line (shown with 5.51°, which rotates the response by +168.56°), all at 377 Ω.",
             step=4, divider=0.43706, keys=["loss"], angle=-11.44, circle=False),
    ]
