<div align="center">

<img src="lambdalab/gui/resources/icon.png" alt="Λ-Lab" width="96">

# Λ-Lab

### Know your element before you draw the circuit.

An interactive Λ-chart and design-rule checker for passive reconfigurable microwave devices.

**App made by Ali Nadarloo**

[![Release](https://img.shields.io/github/v/release/AliNadarloo/LambdaLab?color=176b86)](https://github.com/AliNadarloo/LambdaLab/releases/latest)
[![Tests](https://github.com/AliNadarloo/LambdaLab/actions/workflows/tests.yml/badge.svg)](https://github.com/AliNadarloo/LambdaLab/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b.svg)](LICENSE)

**[Download for Windows](https://github.com/AliNadarloo/LambdaLab/releases/download/v1.0.0/LambdaLab-1.0.0-windows.zip)** · [Get started](#quick-start) · [Theory](THEORY.md) · [Examples](examples/projects)

</div>

Before spending days on a circuit, ask what the tuning element can give you.
Enter a varactor, switch, or measured sweep and the response you need. Λ-Lab compares the
element's tuning budget with your specification and draws both on the Λ-chart.
Change a loss, a tuning range, or a target and watch the margin move.

![Λ-Lab — single-varactor cell (E2)](docs/screenshots/10_example_E2.png)

## What you can learn

Λ-Lab shows:

* whether the specification is **excluded for this element model in any passive topology**, or
  **not excluded**, or needs more data to decide (every rule is a necessary condition);
* how much of the element's tuning budget Λ the design must use (utilization u = Λ_req/Λ);
* where over a frequency band the specification is excluded or not (each frequency checked on its
  own — a pass is a necessary condition, not proof that one network covers the band);
* the solution on the **Λ-chart** — Smith grid, price rings, budget ticks, contrast circles,
  re-centering and the rulers of SI Table S1.

## Quick start

### Windows — download and run

Download [Λ-Lab 1.0.0 for Windows](https://github.com/AliNadarloo/LambdaLab/releases/download/v1.0.0/LambdaLab-1.0.0-windows.zip),
extract the whole zip, and open `LambdaLab.exe`. Keep the `_internal` folder beside it.
No Python installation is needed.

For a first look, choose **Examples → E1**, then change the series resistance from 1 Ω to 5 Ω.
Watch the budget shrink and the verdict change. **Help → Tutorial** takes you through the chart
step by step.

### Run from source

Requires Python 3.10 or newer. From a copy of this repository:

```bash
python -m pip install -e .
```

```bash
lambdalab
```

(or `python -m lambdalab`).

### Bring your own design

1. Choose a device. A worked example opens so you can get a feel for the numbers and the chart.
2. Change the element and the specification on the left; units sit next to every field and a red
   border with a one-line hint shows what to fix.
3. Read the answer on the right: the badge, one sentence, then each rule with its numbers. Hover a
   row for the deciding equation.
4. Open the **Band** tab to see the whole operating band at once.
5. Import S-parameters (`.s1p … .sNp`, one per bias, a folder, an MDIF or a CSV) either as the
   **tuning element** (its own ports) or as the **whole device** (its response at each bias): the
   device's trajectory is drawn and checked against the element budget (Theorem 1).
6. **Help → Tutorial** walks through SI Figs. S2–S5 on the single-varactor cell.

## What it covers

| Device template | Rules (paper / SI) |
|---|---|
| Analog phase shifter, true-time delay | Rule 1 (15), FoM bound (16), varactor floor and ceiling (17), TTD (18), element count (19) |
| Reflecting cell (metasurface, RIS) | horocycle law (20), Rule 1 ceiling, explicit improved line–transformer–line cell |
| Phase bit, SPST / step, SPDT / SPnT, filter | Rule 4 (21), Rule 5 (22)–(23) — attained by an ideal 90° hybrid |
| Attenuator, vector modulator | Rule 6 (24) — radial path attains the bound |
| Impedance tuner | Rule 7: reach (25), switched states (26), exact and finite-tolerance coverage |
| Pattern / polarization switching, steering | Rule 8 (22), (27) |
| Multiport / switch matrix | Rule 9: rank test, endpoint distance |
| Any element | Table I budgets, Procedure H; multiport elements with the matrix metric (5), (S4.11) |

Element models: varactor/MEMS (constant R_s), the varactor cell model of SI (S18.1),
constant-Q capacitor, tunable dielectric (14), switch (PIN, FET, MEMS, phase-change), two measured
states, a table Z(q), and imported data. Budgets carry their kind — *exact*, *upper bound*,
*lower estimate* or *estimate* — and only exact or upper-bound budgets can exclude a design
(SI S6.7).

Every implemented equation, with its source and validity conditions, is listed in
[THEORY.md](THEORY.md).

## Checks

`python -m pytest` runs the test suite, which reproduces every computed number printed in the
paper and the SI to its printed precision (Tables I–IV, Section VIII, E1–E8, S19, S21), plus
property tests (reference-impedance invariance, lossless embeddings, Theorem 1 contraction for
random passive networks, ruler calibration) and Touchstone round trips in all formats, units and
versions.
`tools/compare_tutorial.py` renders the tutorial side by side
with SI Figs. S2–S5 for a local check.

## Screenshots

| | |
|---|---|
| ![start](docs/screenshots/00_start.png) | ![E1](docs/screenshots/10_example_E1.png) |
| Start page | E1 — reflection-type phase shifter |
| ![tutorial](docs/screenshots/20_tutorial_step2.png) | ![import](docs/screenshots/40_touchstone_phase.png) |
| Tutorial step 2 (SI Fig. S3) | Imported Touchstone bias sweep |
| ![E3](docs/screenshots/10_example_E3.png) | ![tuner](docs/screenshots/10_example_E6.png) |
| E3 — one-bit RIS, two-state distance | E6 — impedance tuner reach |
| ![band](docs/screenshots/60_band_E1_1-10GHz.png) | ![multiport](docs/screenshots/63_multiport_band.png) |
| Band check — E1 from 1 to 10 GHz | Multiport — rank test excludes at every frequency |

## Build the Windows application

```bash
python packaging/build_windows.py
```

produces `dist/LambdaLab/LambdaLab.exe` (PyInstaller one-folder mode) and
`dist/LambdaLab-1.0.0-windows.zip`.

## Example data

`examples/` holds model-generated (not measured) files to try the import paths: a varactor bias
sweep as nine `.s1p` files and as one MDIF, a PIN switch as on/off `.s2p`, a 3-port switch in two
states, and project files for the worked examples.

## How to cite

Λ-Lab implements the theory in the following paper and its Supplementary Information.
If you use the app in your work, please cite the paper (see [CITATION.cff](CITATION.cff)):

> "A Design Rule for Passive Reconfigurable Microwave Devices"
> Ali Nadarloo, Mohammad Javad Hajiahmadi, and Mohammad Soleimani.
> arXiv:2611.06279 [physics.optics] (2026).
## License

MIT — see [LICENSE](LICENSE). Third-party components and their licenses are listed in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
