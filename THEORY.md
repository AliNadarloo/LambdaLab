# Λ-Lab — Theory reference

Every formula implemented in `lambdalab/core` is listed here with its source in

* **Paper**: *A Design Rule for Passive Reconfigurable Microwave Devices* —
  Ali Nadarloo, Mohammad Javad Hajiahmadi, and Mohammad Soleimani.
* **SI**: the Supplementary Information of the same paper (Notes S1–S21, Table S1).

Nothing outside these two documents is implemented, apart from purely numerical
machinery (quadrature, root finding, Touchstone parsing, matrix square roots), which is
marked **[numerics]**.

## 0. Conventions (Paper §II, SI S1–S2)

| Item | Convention | Source |
|---|---|---|
| Time dependence | e^{jωt}; a line of electrical length βl multiplies Γ by e^{−2jβl} | SI Lemma S2.1 proof, S18 E2 |
| Waves | power waves, real reference resistance R_r > 0; `a=(V+R_r I)/(2√R_r)`, `b=(V−R_r I)/(2√R_r)` | SI (S1.1) |
| Passive / lossless / strictly passive | ‖S‖₂ ≤ 1 / S†S = I / ‖S‖₂ < 1 | SI S1 |
| Reflection ↔ impedance | γ = (Z−Z0)/(Z+Z0), Z = Z0(1+γ)/(1−γ) | SI S2.3, S2.4 |
| Loss | ℓ = −ln\|t\| (neper) internally; IL = 8.686·ℓ dB (exactly 20/ln10) | Paper §V |
| Loss counts | power absorbed, reflected or routed to unobserved ports | Paper §V |
| Phase travel Φ | total variation of the unwrapped phase, ∫\|dφ\| (≥ phase range) | Paper Rule 1, SI S7.2 |
| Norm | ‖·‖₂ = largest singular value | Paper (5) |
| Defects | D_X = (I−X†X)^{1/2}, D_{X†} = (I−XX†)^{1/2} | SI (S1.3) |

**Wording.** Every rule is a *necessary* condition for a fixed, linear, time-invariant,
small-signal passive network (Paper §V, §X; SI S20). A passing spec is reported as
**"not excluded"**; a failing spec as **"excluded for this element model in any passive
topology"**. "Attained" is shown only where the paper gives an attaining construction:
two-state bounds (90° hybrid, SI S10.4), attenuator radial path (SI S12.1), horocycle cell
(SI S9 Step 5, S18 E2), and the phase bound by a constant-loss trajectory (SI S7.2,
circulator example), which is *not* attainable by a generic element (Paper Rule 1).

## 1. Geometry of the reflection disk — `core/geometry.py`

| Function | Formula | Source | Validity |
|---|---|---|---|
| `automorphism(γ; a, θ)` | φ(γ) = e^{jθ}(γ−a)/(1−a*γ) | SI (S2.1) | \|a\|<1 |
| `recenter(γ, γ1)` | (γ−γ1)/(1−γ1*γ) | Paper §VI, SI S17.3 | \|γ1\|<1 |
| `pseudo_distance(γ1, γ2)` | ρ = \|(γ2−γ1)/(1−γ1*γ2)\| | SI (S2.4), Paper (3) | in disk |
| `distance(γ1, γ2)` | d = 2 atanh ρ | SI (S2.6) | in disk |
| `distance_from_center(γ)` | d(0,γ) = 2 atanh\|γ\| = ln VSWR | SI S3.2, Prop. 1.1 | |
| `line_element(γ, dγ)` | dΛ = 2\|dγ\|/(1−\|γ\|²) | Paper (4), SI (S2.6) | |
| `line_element_z(Z, dZ)` | dΛ = \|dZ\|/Re Z | Paper (4), SI (S2.8), (S5.1) | Re Z > 0; Z0 cancels |
| `hyperbolic_circle(γ1, D)` | c_D = (1−r²)γ1/(1−r²\|γ1\|²), R_D = r(1−\|γ1\|²)/(1−r²\|γ1\|²), r = tanh(D/2) | SI (S2.7), Paper §VI | center ≠ γ1 |
| `horocycle(s, ϑ)` | z(ϑ) = 1−s+s e^{jϑ} (tangent at 1) | SI S9.1 Step 3 | 0<s<1 |
| `horocycle_length(s, ϑa, ϑb)` | Λ = [cot(ϑa/2) − cot(ϑb/2)]/(1−s) | SI (S9.2) | 0<ϑa<ϑb<2π |
| Smith grid | r-circles: center r/(1+r), radius 1/(1+r); x-arcs: center 1+j/x, radius 1/\|x\| | SI S2.3 | arcs clipped to the disk |
| `transformer_map(N)` | γ ↦ (γ−a)/(1−aγ), a = (N²−1)/(N²+1), Z_in = Z_L/N² | SI Lemma S2.1 | N > 0 |
| `line_map(βl)` | γ ↦ e^{−2jβl} γ | SI Lemma S2.1 | |
| `decompose_automorphism(a, θ)` | line–transformer–line, see §6 | SI Lemma S2.1 proof | \|a\|<1 |

Trajectory length (**[numerics]** on top of eq. (4)): for a sampled smooth trajectory the
length is integrated with the midpoint/trapezoid rule on the line element, refined until
the change is below tolerance. For a *polyline in Z* (linear interpolation between
samples) each segment is integrated in closed form, ∫|ΔZ|/Re Z dt = |ΔZ|·ln(R_b/R_a)/(R_b−R_a)
(|ΔZ|/R_a if R_a=R_b) — this is eq. (4) along the interpolant (SI S6.7 item 3; used for
the E3 "linear interpolation" estimate).

## 2. Two-state quantities and rulers — `core/metrics.py`, `core/rulers.py`

| Function | Formula | Source |
|---|---|---|
| `contrast_z(Z1, Z2)` | r_c = \|(Z1−Z2)/(Z1+Z2*)\| | Prop. 1.3, SI (S3.6) |
| `kappa_z(Z1, Z2)` | κ = \|Z1−Z2\|/√(R1R2) | Paper (12), SI (S3.5) |
| `d_from_kappa` / `kappa_from_d` | d = 2 asinh(κ/2), κ = 2 sinh(d/2) | Paper §VI, SI S17.2 |
| `K_from_d` | K = e^d = (1+r_c)/(1−r_c) | Paper (12), SI (S3.7) |
| `kappa2_from_K` | κ² = K + 1/K − 2 = 4 sinh²(d/2) | Paper (12) |
| `kappa_from_K` | κ = √K − 1/√K | Paper (12), SI (S3.7) |
| `cosh_half_d` | cosh(d/2) = √(1+κ²/4) = (K+1)/(2√K) | SI S3.4 |
| `mismatch_efficiency(Γs, ΓL)` | η_m = (1−\|Γs\|²)(1−\|ΓL\|²)/\|1−ΓsΓL\|² = sech²(d(Γs*,ΓL)/2) | Paper (11), SI (S3.3) |
| `mutual_mismatch_loss_db(d)` | 20 log10 cosh(d/2) | Paper (11), Table S1 |
| `two_output_distance(t1, t2)` | sinh²(d/2) = \|t1−t2\|²/[(1−\|t1\|²)(1−\|t2\|²)] | Paper (13), SI (S3.2) |
| `vswr(r)`, `return_loss_db(r)` | (1+r)/(1−r), −20 log10 r | Table S1 |
| `insertion_loss_db(r)` | −20 log10 r | Table S1 |
| `lambda360(ρ)` | Λ360 = 4πρ/(1−ρ²) = 2π/sinh(−ln ρ) | Paper §VI, SI S7.2, Table S1 |

**Wording rule.** K = e^d is Vendik's CQF (ratio of the two real input resistances after a
lossless transformation, SI S3.4). κ² is *not* the CQF; the ferroelectric form
(n−1)²/(n tanδ1 tanδ2) approximates κ², and κ² ≈ K only when κ ≫ 1 (Paper Prop. 1.3,
SI S3.4, example κ² = 14.4 vs K = 16.3).

**Rulers (Table S1, SI S17.2).** Left set, linear in radius r ∈ [0, 1], same length as the
chart radius: VSWR, RL/IL, Λ360, d(0,γ); a value v sits at x = r(v)·R_chart with
r = (v−1)/(v+1) (VSWR), 10^{−v/20} (dB), the positive root of Λ360 ρ² + 4πρ − Λ360 = 0
(Λ360), tanh(d/2) (distance). Right set, linear in d ∈ [0, 12]: d, K (d = ln K),
κ (d = 2 asinh(κ/2)), r_c (d = 2 atanh r_c), mutual mismatch loss (d = 2 arcosh 10^{ML/20}).
Applicability: VSWR & RL apply to a reflection read as a match; IL & Λ360
apply to a transmission or a desired output (incl. metasurface-cell reflection); d(0,γ)
always applies. SI S17.2: above r_c ≈ 0.95 compute d = 2 asinh(κ/2) from the impedances.

## 3. Matrix (multiport) geometry — `core/matrix.py`

| Function | Formula | Source | Validity |
|---|---|---|---|
| `defect(X)` | D_X = (I−X†X)^{1/2} (Hermitian sqrt **[numerics]**) | SI (S1.3) | ‖X‖₂<1 for inverse |
| `matrix_line_element(X, dX)` | dΛ = 2‖D_{X†}^{-1} dX D_X^{-1}‖₂ | Paper (5) | strict X |
| `matrix_line_element_z(Z, dZ)` | dΛ = ‖R^{-1/2} dZ R^{-1/2}‖₂, R = ½(Z+Z†) | Paper (5), SI (S5.3) | R ≻ 0 |
| `matrix_distance(X, Y)` | d = 2 atanh‖D_{X†}^{-1}(Y−X)(I−X†Y)^{-1} D_X‖₂ | SI (S4.11) | strict X, Y |
| `vector_distance(x, y)` | sech²(d/2) = (1−‖x‖²)(1−‖y‖²)/\|1−⟨x,y⟩\|² | SI (S4.13) | ‖x‖,‖y‖<1 |
| `terminated_response(S, Γ, ext, tun)` | F(Γ) = S_ee + S_et Γ (I−S_tt Γ)^{-1} S_te | Paper (2), SI S4.1 | |
| `factorization(S, Γ, dΓ)` | V_F = P_Γ V_Γ Q_Γ, Q_Γ = D_Γ R_Γ S_te D_F^{-1}, P_Γ = D_{F†}^{-1} S_et L_Γ D_{Γ†} | Paper (6), SI (S4.8)–(S4.9) | S passive, Γ, F strict |
| `uniform_attenuated_line_element` | dΛ = √(dℓ² + ‖U†dU‖₂²)/sinh ℓ | SI (S15.1) | S = e^{−ℓ}U |
| `endpoint_distance_unitary(U0, U1, ℓ)` | d = 2 asinh[sin(Θ/2)/sinh ℓ], Θ = max\|Arg λ_i(U0†U1)\| | Paper Rule 9a, SI S15.2 | equal loss |
| `rank_change(S0, S1)` | rank(S1−S0) ≤ number of tuner ports | Paper (9), SI S15.3 | numerical rank with tolerance |
| independent elements | dΛ = max_k dΛ_k, d = max_k d_k | Paper §IV, SI S6.5 | block-diagonal tuner |
| jointly driven identical | Γ = γ I_k has the length of one element | Paper §IV, SI S6.5 | |

## 4. Element budgets — `core/elements.py`

ω = 2πf, n = C_max/C_min.

| Element | Λ (path budget) | κ² of end states | Source | Validity |
|---|---|---|---|---|
| Varactor/MEMS, Z = R_s − j/(ωC) | Q_max(1−1/n) = Q_max − Q_min, Q_max = 1/(ωR_s C_min) | Λ² (κ = ΔX/R_s = Λ) | Table I, SI (S6.1) | constant R_s, n > 1 |
| Varactor with series lossy R_p absorbed | Q_max(1−1/n)·R_s/(R_s+R_p) | | SI S6.4 | tighter valid budget |
| Varactor frequency scaling | Λ_var = (1−1/n) f_cv/f, f_cv = 1/(2πR_s C_min) | | SI S6.8, Paper (17) | |
| Constant-Q C or L | √(1+Q²) ln n | (1+Q²)(n−1)²/n | Table I, SI (S6.2) | constant Q |
| Constant-Q ticks | capacitance ratio e^{ΔΛ/√(1+Q²)} per tick | | SI S17.2 item 5 | |
| Constant-R_s ticks | Δx = R_s ΔΛ/Z0 of normalized reactance per tick | | SI S17.2 item 5 | |
| Bias-dependent tanδ | dΛ = (dC/C)√(Q² + (1 + d ln t/d ln C)²), Q = 1/t | | SI (S6.3) | t = tanδ(C) smooth |
| Tunable dielectric | Λ = ∫ √(Q² + (1 + d ln tanδ/d ln ε_r)²) dε_r/ε_r | | Paper (14), SI (S6.5) | fixed field direction (else matrix budget) |
| Tunable dielectric, const tanδ | √(1+Q²) ln[1/(1−τ)] ≈ τ/tanδ, τ = 1−ε_min/ε_max | | Paper (14) | approx: τ ≪ 1, Q ≫ 1 |
| Switch Z_on = R_on, Z_off = R_off − j/(ωC_off) | — | (f_c/f)² + (R_off−R_on)²/(R_on R_off), f_c = 1/(2πC_off√(R_on R_off)) | Table I, SI (S6.4) | κ ≈ f_c/f only if 1/(ωC_off) ≫ \|R_off−R_on\| |
| General two-state | — | \|Z1−Z2\|²/(R1R2) | Table I | R1,R2 > 0 |
| Modeled Z(q) | ∫\|Z'(q)\|/Re Z dq | | Table I, SI S6.7 item 3 | Re Z > 0 |
| Multiport Z(q) | ∫‖R^{-1/2} Z' R^{-1/2}‖₂ dq | | Table I, Paper (5) | R ≻ 0 |
| Measured sweep (samples) | Σ_i d(Γ(V_i), Γ(V_{i+1})) — **lower estimate**, cannot exclude | | SI S6.7 item 2, Paper §IV | |
| Measured sweep, monotone C(V), R(V) between samples | Λ_ab ≤ \|X_b−X_a\|/min(R_a,R_b) + \|ln(R_a/R_b)\| — **upper bound**, may exclude | | SI S18 E3 | user must assert monotonicity |
| Stacking k identical | unchanged | | Paper §IV, SI S6.5 | |

Budget kinds carried with every number: `exact` (closed form / model integral),
`upper` (rigorous upper bound), `lower` (sampled estimate), `estimate` (interpolation).
Only `exact` and `upper` budgets may produce "excluded" (Paper §IV, SI S6.7).

## 5. Design rules — `core/rules.py`

Each rule returns `Result(requirement, budget, margin, utilization u = req/Λ, verdict,
equation, attained_by)`. Losses in nepers internally.

| Rule | Requirement / bound | Source | Validity / notes |
|---|---|---|---|
| 1 phase (peak) | Λ ≥ Φ/sinh ℓ_max | Paper (15), SI S7.2 | Φ = total phase travel (rad) |
| 1 phase (mean) | ℓ̄_φ ≥ asinh(Φ/Λ) | Paper (15) | phase-weighted mean loss |
| 1 occupancy | Φ_{ℓ≤ℓ0} ≤ Λ sinh ℓ0 | Paper (15) | |
| 1 ceiling ring | \|t\| ≤ e^{−asinh(Φ/Λ)}; ring of price Λ360 = 2πΛ/Φ | SI S9.2, S17.4 C(2) | bounds min amplitude kept throughout |
| FoM bound | FoM ≤ 6.596 Λ sinh ℓ_max/ℓ_max (°/dB); FoM = 6.596 Φ_r/ℓ_max | Paper (16), SI S7.3 | 6.596 = (180/π)/(20/ln10) |
| Varactor loss floor | IL_max ≥ 8.686 asinh[Φ/(Q_max(1−1/n))] dB | Paper (17), SI S7.4 | |
| Varactor frequency ceiling | f ≤ f_cv(1−1/n) sinh ℓ_max/Φ | Paper (17), SI S7.4 | constant R_s, C |
| R_s tolerance | R_s ≤ R_s·Λ/Λ_req (Λ ∝ 1/R_s) | SI S18 E1 | |
| True-time delay | Δτ f_H² ≤ f_cv(1−1/n) sinh ℓ_max/(2π) | Paper (18), SI (S7.3) | phase travel 2πf_HΔτ at f_H |
| Winding | ℓ̄_φ, ℓ_max ≥ asinh(2π\|w\|/Λ) | SI S7.6 | closed trajectory |
| Noise figure | NF = IL (matched output, T0) → loss bounds are NF bounds | Paper §V-A, SI S7.7 | note only |
| 2 element count | Φ < N·360° | Paper (19), SI S8 | linear-fractional elements, one common **monotone** control, selected response nonzero |
| 3 horocycle | Λ = 2cot(ϑ1/2)/(1−s), \|t\|_min = 2s−1, Φ = 2π − 2 arg(1−s+s e^{jϑ1}) | Paper (20), SI S9 | one channel, lossless cell, constant R_s; s > ½ for phase > 180°; solve s by root finding **[numerics]** |
| 4 master | \|t1−t2\|² ≤ (κ²/4)(1−\|t1\|²)(1−\|t2\|²) | Paper (21), SI (S10.1) | |
| 4.1 SPST / step | κ² ≥ 4(√L2−√L1)²/[(L1−1)(L2−1)]; ideal isolation \|t_on\| ≤ r_c, IL_on ≥ 20 log10[(K+1)/(K−1)] = 10 log10(1+4/κ²) | Paper Rule 4.1, SI S10.2 | attained (SI S10.4) |
| 4.2 phase bit | sinh ℓ ≥ 2 sin(Δφ/2)/κ = 2√K sin(Δφ/2)/(K−1); 180°: \|t\| ≤ (√K−1)/(√K+1) | Paper Rule 4.2, SI S10.3 | equal loss; attained |
| 4.2 small-loss | \|t\| ≈ 1−2 sin(Δφ/2)/√K; dissipated ≈ 4(f/f_c) sin(Δφ/2); 180° ≈ 17.4 f/f_c dB | SI S10.3 | κ ≫ 1 (shown as notes) |
| 4.3 filter | item 4.1 with (L1,L2) = (L_p, L_s), κ at f0, every f0 | Paper Rule 4.3, SI S13 | continuous sweep: attenuator bound at f0 |
| 5 routing | δ_{η,c} = 2 arcosh[(1−ηc)/(1−η)]; η ≤ [1−sech(D/2)]/[1−c sech(D/2)] | Paper (22), SI (S11.2) | |
| 5 SPDT/SPnT/TR | 1−η ≥ 2√K/(K+1) = √(1−r_c²) ≈ 2f/f_c | Paper (23), SI (S11.3) | ideal isolation, identical switches |
| Quarter-wave shunt SPDT | 1−η ≈ R_on/Z + ω²C_off²R_off Z ≥ 2f/f_c at Z = √(R_on/R_off)/(ωC_off) | SI (S11.4) | comparison only |
| 6 attenuator | Λ ≥ ln[tanh(ℓ2/2)/tanh(ℓ1/2)] | Paper (24), SI S12.1 | attained (radial geodesic) |
| 6 vector modulator | Λ1Λ2 ≥ 16ρ²/(1−ρ²), two continuous controls | Paper Rule 6, SI S12.2 | exact coverage |
| 7a reach | (R−R_A cosh Λ)² + (X−X_A)² ≤ R_A² sinh² Λ; R_A e^{−Λ} ≤ R ≤ R_A e^{Λ} | Paper (25), SI S12.3 | load matchable only if Z_L* inside |
| 7b mismatch cost | 20 log10 cosh(ε/2) dB at distance ε from Z_L* | Paper Rule 7b | |
| 7c switched states | M ≥ (S−1)²/[4S(10^{ML/10}−1)] | Paper (26), SI S12.2 | |
| 7c exact coverage | Λ1Λ2 ≥ 4(S−1)²/S; one element cannot | Paper Rule 7c, SI S12.2 | shown as a note: the tuner spec always has ML > 0 |
| 7c finite tolerance | N1N2 ≥ sinh²(D/2)/sinh²[(ε0+ε)/2] ∀ε>0, N_k = max(1, ⌈Λ_k/2ε⌉) | SI (S12.1) | D = ln S, ε0 = 2 arcosh 10^{ML/20}; decides the two-element tuner; vanishes when ε0 ≥ D |
| Covering count | ≥ sinh²(D/2)/sinh²(ε/2) balls | SI S12.2 | |
| 8a pattern switching | d ≥ δ_{η,c} | Paper Rule 8a, SI S14.2 | c = far-field correlation |
| 8b steering | Λ ≥ 2√(η/(1−η)) L_FS ≥ 2√(η/(1−η)) arccos c | Paper (27), SI S14.3 | efficiency ≥ η throughout |
| Efficient endpoints | L_g = 2 arcosh[1/(1−η)] vs constant-power π√(η/(1−η)) | SI S14.4 | orthogonal patterns |
| 9a multiport | Λ ≥ L_U/sinh ℓ_max, L_U = ∫‖U†dU‖₂; endpoint law above | Paper Rule 9a, SI S15 | selected block e^{−ℓ}U |
| 9b rank | tuner ports ≥ rank(S1−S0) | Paper Rule 9b, SI S15.3 | |
| 9c arrays | each element obeys Rule 1 | Paper Rule 9c, SI S15.4 | |
| 10a state count | ≤ 1 + ⌊Λ/δ⌋ on one path; ∏_k(1+⌊Λ_k/δ⌋) for independent | Paper Rule 10a, SI S16.1 | |
| 10b cascade | delivered length ≤ ∏ r_j × input length | Paper Rule 10b, SI S16.2 | stage ranges within radius r_j |
| δ meaning | mismatch efficiency sech²(δ/2) (reflections only) | Paper §V-I, SI S16.1 | |
| Frequency ceiling | highest f in the band where resource ≥ requirement; interpolate between samples, never extrapolate | Paper §IV, Fig. 4, SI S17.4 E | |

## 6. Constructions — `core/cells.py`

| Item | Construction | Source |
|---|---|---|
| E2 cell | Z_cell = jωL1(jωL2 + 1/(jωC) + R)/(jωL1 + jωL2 + 1/(jωC) + R), Γ = (Z_cell−Z0)/(Z_cell+Z0) | SI (S18.1) |
| Improved single-element cell (general) | Map the element's horocycle segment onto the symmetric segment of the same Λ and Φ (Rule 3) by an automorphism φ (SI S9 Step 5); the map is built in the upper half-plane where both horocycles are horizontal lines, w ↦ (h2/h1)w + b **[numerics: construction of the automorphism]**; then decomposed as line–transformer–line (SI Lemma S2.1): line βl1 = arg(a)/2 (mod 180°) from the element, transformer N² = (1+\|a\|)/(1−\|a\|) dividing the impedance toward the port, line βl2 = −(θ+arg a)/2 (mod 180°) to the port | SI S9, S18 E2, Lemma S2.1 |
| Output rotation | changing the last line from θ1 to θ2 rotates the response by 2(θ1−θ2) | SI S18 E2 (5.51° gives +168.56°) |
| Two-state attainment | 90° hybrid, identical arms; S21 = e^{jθ_h}Γ_a; arm automorphism maps γ1→0, rotates, maps 0→t1 | SI S10.4 |
| Attenuator attainment | radial geodesic transferred without loss | SI S12.1 |
| Phase-bound attainment | constant-loss circle ρe^{jθ} behind a circulator | SI S7.2 |

## 7. Data import — `core/touchstone.py`

* Parsing and network math by scikit-rf **[numerics]**: Touchstone 1.x/2.0, RI/MA/DB,
  Hz/kHz/MHz/GHz, S/Y/Z (and H/G for 2-ports where present), per-port real references.
  All data converted to S with the file's references, then optionally renormalized
  (budgets are independent of the reference: SI S2.4, S5). States of one sweep are
  renormalized to the references of the first state before they are compared.
* Passivity check: σ_max(S(f)) ≤ 1 at every frequency (SI S1); violations are warned.
* Port reduction to the element ports (Paper (2) applied to the element network):
  Γ_elem = N_kk + N_kt Γ_L (I − N_tt Γ_L)^{-1} N_tk with Γ_L = 0 (matched), +1 (open),
  −1 (short), (Z_L−Z0)/(Z_L+Z0) (load), or the S-matrix of another file.
* One-port element → scalar trajectory; multiport element → matrix trajectory with the
  matrix metric (Paper (5), SI (S4.11)); any S_ij may also be shown as a scalar trajectory.
* Measured budgets are `lower` estimates (SI S6.7); `upper` only from the E3 monotone
  bound (one-port impedances) when the user asserts monotonicity.

### 7a. Numerical conventions

* **States with a lossless direction** (e.g. a series element seen as a 2-port, whose even
  mode is exactly lossless): the matrix distance (S4.11) needs inverse defects. Following
  SI S20 ("Boundary responses"), the distance is taken as lim_{s→1} d(sX, sY) (scaling by
  s < 1 is a passive embedding, so the sequence increases to the true distance by
  Theorem 1). It is evaluated at s = 1 − 10^{−k}, k = 3…7, with Richardson extrapolation
  **[numerics]**; a non-converging sequence is reported as "no finite distance" (no
  constraint). Verified against the exact odd-mode distance to ~10⁻⁸.
* **Touchstone 1.x Y-parameters**: per the Touchstone 2.0 specification, v1 G/H/Y/Z data
  are normalized by R and v2 data are not. scikit-rf 1.1 multiplies normalized v1 Y data
  by R (correct only for Z); Λ-Lab corrects this (Y = y_n/R). v1 H/G files are accepted
  only with R = 1 (normalization is the identity; the spec does not state the
  per-element rule otherwise).
* **MDIF**: ADS/AWR `VAR … BEGIN ACDATA … END` blocks via scikit-rf; vendor blocks with
  `% freq S11dB S11Ang …` columns via a small parser; the bias is the VAR that varies.
* **Comparison semantics**: for a loss floor the rule passes when the specified loss is at
  least the floor; for an upper bound (FoM) it passes when the claimed value is at most
  the bound. Utilization u = Λ_req/Λ is reported only for budget-type quantities
  (Λ, Λ1Λ2, d, κ²).
* **Verdict for lower estimates**: if only a sampled (lower) budget fails a requirement the
  verdict is "Not decided: only a lower estimate of the budget is available" (SI S6.7).
  The same holds for quantities derived from the budget (FoM bound, mean-loss floor).
* **Ruler layout**: left rows top→bottom are the non-applicable rows
  (greyed) followed by the applicable ones in paper order, d(0,γ) last; the shared loss
  row is labeled RL for a match and IL for an output. A reading line starts at the
  bottom row and stops at the highest ruler read, so it never crosses a greyed ruler.
  For an output response this is exactly the order of Figs. S3–S5.
* **E2 improved cell**: the paper's automorphism is reproduced only with the varactor's
  own horocycle taken as series R–C (L2 excluded): only then are a = −0.8753 − j0.4141,
  θ = 335.10° and the printed line lengths obtained.
* **Orientation of the improved cell** (a lossless output line only rotates the response,
  SI S18 E2): by default the output line is chosen so that the worst-amplitude point of the
  improved cell points in the same direction as that of the given cell. For E2 this gives
  +168.59° (line 5.50°), against the SI's +168.56° (line 5.51°); the tutorial uses exactly
  +168.56° (line 5.5126°, printed 5.51°) to reproduce Fig. S5. The rotation is always stated.
* **Frequency ceilings and budget kinds**: a crossing of an exact or upper-bound budget is a
  ceiling "for this element model in any passive topology"; a crossing of a sampled (lower)
  budget only shows that the requirement is met up to that frequency — above it the result is
  "not decided" (SI S6.7).
* **Labels on the chart** never cover data curves or markers; a label that
  cannot be placed clear of the data keeps its preferred position without a box, beneath the
  data, and a trajectory tick label that would cover data is dropped (the value stays in the
  tooltip and the readout).

## 7b. Band check, frequency laws, multiport, measured devices — `lambdalab/band.py`, `analysis/`

| Item | Implementation | Source |
|---|---|---|
| Band check | resource(f) vs requirement(f) at every frequency of the operating band, each frequency on its own; status *not excluded* / *excluded* / *not decided* (lower estimates) | Paper §X ("the rules apply at each frequency, the worst frequency decides"), SI S20 |
| What a pass means | necessary condition at that frequency only; it does **not** show that one fixed network meets the specification across the band (that needs a Bode–Fano-type bound for reconfiguration, which the paper does not derive) | Paper §VII, §X |
| Varactor | Λ(f) = (1 − 1/n) f_cv/f | SI S6.8 |
| Constant-Q, tunable dielectric | Q(f) = Q·(f0/f)^α, tanδ(f) = tanδ·(f/f0)^α; α = 0 is flagged | Paper §IV ("a constant-Q budget follows Q(f)") |
| Switch | κ²(f) = (f_c/f)² + (R_off − R_on)²/(R_on R_off); the frequency-independent floor is flagged | SI eq. (S6.4), S6.3 |
| TTD | requirement 2πfΔτ/sinh ℓ_max at each f | Paper §V-A, eq. (18) |
| Imported data | judged only at the file's frequencies; nothing beyond the data; end-state distance exact, path budget lower (or upper if monotone) | SI S6.7, S18 E3 |
| Model validity | optional frequency range; neither design points nor band frequencies outside it are judged | — (input) |
| Frequency-independent failures | rank test, element count, state count exclude the whole band | Paper eq. (9), (19), (26) |
| Multiport targets | 2×2 switch matrix bar ↔ in-phase / quadrature cross, SPDT; required distance 2 asinh[sin(Θ/2)/sinh ℓ], rank(S1 − S0) ≤ tuner ports | Paper Rule 9, SI S15.2–S15.3 |
| Independent switches | toggling N identical switches moves the tuner by the single-switch distance (d = max_k d_k) | Paper §IV, SI S6.5 |
| Multi-pole filters | identical poles driven together count once; independently tuned poles combine by maximum distance | Paper §IV |
| Measured device | trajectory of the selected S_ij over bias at one frequency: length Σ d (lower estimate), phase travel (total variation), losses; check Λ_device ≤ Λ_element and report utilization | Paper Theorem 1, eq. (7); §IX |

General table and imported trajectories do not establish the linear-fractional, common-control
assumptions of Rule 2, so their element count is not used for exclusion. Pattern switching
checks endpoints; continuous steering is checked only when its optional budget is supplied.
Imported data must be passive, and displayed coefficients are renormalized to the chart's real
reference impedance. A device trajectory is compared with an element only at the same sampled
frequency. Band statements for imported data apply only to the sampled frequencies.

The reach check offers exact conjugate matching or matching within the stated mismatch allowance.
In the latter case, the triangle inequality gives the necessary condition
`d(Z_L*, Z_A) ≤ Λ + ε0`, with `ε0 = 2 arcosh(10^{ML/20})` (Rule 7a,b).
The symmetric horocycle is an attained construction; its minimum amplitude is not used as a
general passive-cell exclusion threshold. That threshold comes from Rule 1.

## 8. Scope (SI S20) — shown in the UI

Small-signal, fixed linear passive network; lossless elements have infinite budget; active
or time-modulated circuits are outside the theorem; the rules apply at each frequency and
the worst frequency decides; Bode–Fano limits are complementary. The Λ-chart shows one
complex response at one frequency (SI S17.4).
