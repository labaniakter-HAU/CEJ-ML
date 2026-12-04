# file: experiments/md_settings_forensics.py
"""Which MD settings of the in-house SCWO runs (MEA and HFO, 250 atm) can be recovered from their stored outputs?
The runs' input files were not kept; each run left only species counts and the total energy every 0.1 ps (1.csv) and
reaction-event totals. This script derives what those outputs determine and writes results/md_forensics/forensics.json:

  1. atoms per box from the t = 0 composition;
  2. E(0) against T for one composition: the slope equals (3N - 3)/2 k_B (kcal/mol) only if velocities were created at the
     target temperature with zero total momentum and energies are in LAMMPS 'real' units; equal intercepts mean one starting
     structure per composition;
  3. the warm-up after t = 0: the share of the energy taken up by 4-6 ps that already arrived in the first 0.1 ps frame gives
     the order of the thermostat coupling time. (Thermostat type, time step, barostat and the ReaxFF parameter set leave no
     trace in these outputs.)

  python -I -X utf8 experiments/md_settings_forensics.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT.parent  # the MEA1/ and HFO1/ folders sit next to this project
OUT = ROOT / "results" / "md_forensics"
KB = 0.0019872041  # kcal/(mol K)


def atoms(formula):
    return sum(int(n or 1) for _, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula))


def runs():
    for chem in ("MEA", "HFO"):
        base = LAB / f"{chem}1"
        for d in sorted((base / "250atm").glob("*/*")) + sorted((base / "2750K_250atm").glob("*")):
            T = 2750 if d.parent.name == "2750K_250atm" else int(d.parent.name)
            csv = d / "1.csv"
            if csv.exists():
                yield chem, T, d.name, csv


rows = []
for chem, T, name, csv in runs():
    df = pd.read_csv(csv)  # a few runs leave blank species cells in the last frame; only t, E and t = 0 are used
    t, E = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)
    species = [h.split(" / ")[0] for h in df.columns[2:]]
    first = df.iloc[0, 2:].fillna(0).to_numpy(float)
    N = int(sum(atoms(s) * c for s, c in zip(species, first)))
    o2 = int(first[species.index("O2")]) if "O2" in species else 0
    rows.append(dict(chem=chem, T=T, run=name, O2=o2, N=N, dt_out=round(float(t[1] - t[0]), 6), t_end=float(t[-1]),
                     n_frames=len(t), E0=float(E[0]), E=E.tolist()))
assert len(rows) == 40, len(rows)

res = {"runs": len(rows), "output_interval_ps": sorted({r["dt_out"] for r in rows}), "run_length_ps": sorted({r["t_end"] for r in rows}),
       "atoms": {}, "E0_vs_T": [], "relaxation": []}
for (chem, o2) in sorted({(r["chem"], r["O2"]) for r in rows}):
    g = sorted((r for r in rows if r["chem"] == chem and r["O2"] == o2), key=lambda r: r["T"])
    N = {r["N"] for r in g}
    assert len(N) == 1, (chem, o2, N)
    N = N.pop()
    res["atoms"][f"{chem}/{o2}O2"] = N
    T = np.array([r["T"] for r in g], float)
    E0 = np.array([r["E0"] for r in g])
    slope, icpt = np.polyfit(T, E0, 1)
    resid = E0 - (slope * T + icpt)
    res["E0_vs_T"].append(dict(chem=chem, O2=o2, N=N, slope=round(slope, 4), expected_3N_3=round((3 * N - 3) / 2 * KB, 4),
                               expected_3N=round(3 * N / 2 * KB, 4), ratio=round(slope / ((3 * N - 3) / 2 * KB), 5),
                               intercept=round(icpt, 1), max_resid=round(float(np.abs(resid).max()), 2)))
    for r in g:  # warm-up: energy taken up after t = 0, in units of the kinetic energy put in at t = 0
        E = np.array(r["E"])
        x = (E - E[0]) / ((3 * N - 3) / 2 * KB * r["T"])
        x5 = float(np.mean(x[40:61]))  # 4-6 ps: warm-up over, little chemistry yet
        res["relaxation"].append(dict(chem=chem, O2=o2, T=r["T"], x_0p1=round(float(x[1]), 3), x_5ps=round(x5, 3),
                                      frac_in_first_frame=round(float(x[1]) / x5, 2) if x5 > 0.1 else None))
warm = {c: [e["frac_in_first_frame"] for e in res["relaxation"] if e["chem"] == c and e["frac_in_first_frame"] is not None]
        for c in ("MEA", "HFO")}
res["warmup_summary"] = {c: dict(n=len(v), min=min(v), median=float(np.median(v)), max=max(v)) for c, v in warm.items()}
res["warmup_summary"]["HFO_2500K_x5"] = [e["x_5ps"] for e in res["relaxation"] if e["chem"] == "HFO" and e["T"] == 2500]
# a start already equilibrated at T_eq takes up only (1 - T_eq/T) of the equipartition warm-up (harmonic estimate)
teq = [(1 - e["x_5ps"]) * e["T"] for e in res["relaxation"] if e["chem"] == "HFO"]
res["warmup_summary"]["HFO_T_eq_K"] = dict(mean=round(float(np.mean(teq))), sd=round(float(np.std(teq, ddof=1))))
res["warmup_summary"]["MEA_x5"] = dict(mean=round(float(np.mean([e["x_5ps"] for e in res["relaxation"] if e["chem"] == "MEA"])), 2),
                                       sd=round(float(np.std([e["x_5ps"] for e in res["relaxation"] if e["chem"] == "MEA"], ddof=1)), 2))
assert all(abs(e["ratio"] - 1) < 1e-3 for e in res["E0_vs_T"])  # the velocity-creation finding the text relies on

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "forensics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("output interval (ps):", res["output_interval_ps"], " run length (ps):", res["run_length_ps"])
print("atoms per box:", res["atoms"])
for e in res["E0_vs_T"]:
    print(f"{e['chem']} {e['O2']:>3} O2  N={e['N']}  dE0/dT={e['slope']:.4f}  (3N-3)kB/2={e['expected_3N_3']:.4f}  ratio={e['ratio']:.5f}  "
          f"max resid {e['max_resid']} kcal/mol")
print("chem O2  T     x(0.1 ps)  x(4-6 ps)  share in first frame   [x = (E(t)-E(0)) / ((3N-3)/2 kB T)]")
for e in res["relaxation"]:
    print(f"{e['chem']} {e['O2']:>3} {e['T']}  {e['x_0p1']:8.3f}  {e['x_5ps']:8.3f}   {e['frac_in_first_frame']}")
print("warm-up summary:", res["warmup_summary"])
