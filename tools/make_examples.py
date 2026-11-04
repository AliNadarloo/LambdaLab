"""Generate examples/: synthetic (model-generated) Touchstone, MDIF and project files.

All data here are computed from circuit models, not measured; they exist to try the import paths.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from lambdalab import analysis as A, project  # noqa: E402
from lambdalab.core import elements as el, geometry as geo, touchstone as ts  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "examples"))


def s_from_z(z, z0=50.0):
    i = np.eye(z.shape[-1])
    return (z - z0 * i) @ np.linalg.inv(z + z0 * i)


def main():
    f = np.linspace(0.5e9, 10e9, 96)
    # 1. varactor bias sweep: one .s1p per bias (MA, GHz, Touchstone 2.0)
    d = os.path.join(ROOT, "varactor_sweep_s1p")
    os.makedirs(d, exist_ok=True)
    v = el.Varactor(1.0, 0.45e-12, 2.72e-12, 2e9)
    biases = [0.5, 1, 2, 3, 5, 8, 12, 16, 20]
    caps = np.geomspace(v.cmax, v.cmin, len(biases))        # capacitance falls with reverse bias
    nets = []
    for b, c in zip(biases, caps):
        g = geo.z_to_gamma(v.z(c, f), 50.0)
        name = f"varactor_{str(b).replace('.', 'p')}V.s1p"
        ts.write_touchstone(os.path.join(d, name), f, g, 50.0, "MA", "GHZ", 2,
                            comment=f"Λ-Lab example (model, not measured): series Rs = 1 ohm, C = {c*1e12:.4f} pF, bias {b} V")
        nets.append(g)
    # 2. the same sweep as one MDIF file
    try:
        import skrf
        from skrf.io.mdif import Mdif
        fr = skrf.Frequency.from_f(f, unit="Hz")
        ns = skrf.NetworkSet([skrf.Network(frequency=fr, s=g.reshape(-1, 1, 1), z0=50, name=f"b{b}")
                              for b, g in zip(biases, nets)])
        Mdif.write(ns, os.path.join(ROOT, "varactor_sweep.mdf"), values={"Vbias": biases}, data_types={"Vbias": "double"})
    except Exception as exc:  # pragma: no cover
        print("MDIF skipped:", exc)
    # 3. PIN switch as a strictly passive 2-port (series switch + resistive shunt), on/off
    sw = el.Switch(0.8, 10.0, 202e-15, 2.3e9)
    for state, idx in (("on", 0), ("off", 1)):
        s = np.array([s_from_z(np.array([[zz + 400.0, 400.0], [400.0, zz + 400.0]]))
                      for zz in (sw.states_z(ff)[idx] for ff in f)])
        ts.write_touchstone(os.path.join(ROOT, f"pin_switch_{state}.s2p"), f, s, 50.0, "DB", "GHZ", 1,
                            comment=f"Λ-Lab example (model): PIN switch {state}, Ron 0.8, Roff 10, Coff 202 fF, 400-ohm shunt")
    # 4. SPDT-like 3-port in two states (common port 1)
    for k in (0, 1):
        s = []
        for ff in f:
            za, zb = sw.states_z(ff)[k], sw.states_z(ff)[1 - k]
            z = np.array([[300 + za * zb / (za + zb), 300, 300],
                          [300, 300 + za, 300],
                          [300, 300, 300 + zb]], dtype=complex)
            s.append(s_from_z(z))
        ts.write_touchstone(os.path.join(ROOT, f"spdt_state{k}.s3p"), f, np.array(s), 50.0, "RI", "GHZ", 2,
                            comment="Λ-Lab example (model): passive 3-port built from two switch states")
    # 5. projects for the worked examples
    pd = os.path.join(ROOT, "projects")
    os.makedirs(pd, exist_ok=True)
    for key in ("E1", "E2", "E3", "E4", "E6", "E7"):
        st = A.apply_example(A.default_state(A.EXAMPLES[key]["template"]), key)
        project.save(os.path.join(pd, f"{key}.lambdalab.json"), st, None)
    st = A.default_state("element")
    st.update(element="data", f=2e9, band=[0.5e9, 10e9])
    paths = sorted(os.path.join(d, n) for n in os.listdir(d))
    project.save(os.path.join(pd, "varactor_sweep.lambdalab.json"), st,
                 {"kind": "files", "paths": paths, "biases": [ts.parse_bias(p) for p in paths], "keep": [0],
                  "terminations": {}}, embed=True)
    print("examples written to", ROOT)


if __name__ == "__main__":
    main()
