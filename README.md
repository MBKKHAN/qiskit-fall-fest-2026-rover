# Qiskit Fall Fest 2026 – Challenge 1: Rover Energy

End-to-end pipeline: **BorealTC sensor data → cost predictor (with baselines) → constructed mission graphs →
Qiskit QAOA route planner → comparison with distance-based and exact classical planners.**
Costs are a *current-derived effort proxy* (|I|·|v|, proxy units) – **not battery energy (Wh)**.
Graphs and missions are *constructed scenarios*; the sensor windows inside them are real BorealTC data.

> Author: Muhammad Bilal (individual participant) · Frozen commit / release: `________` · Video (10 min): `________`

## Files
| File | Purpose |
|---|---|
| `rover_pipeline.py` | data → windows → splits → predictors → missions → QUBO/Ising → Qiskit QAOA → results CSV/JSON |
| `analyze.py` | sanity checks (QUBO ground state, tables, savings, R) and figures |
| `make_report.py` | builds the English PDF solution document from `results/` (numbers are read from files) |
| `results/` | all outputs: `config.json` (frozen config, seeds, versions, script hash), `results_missions.csv`, `routes_submission_template.csv`, `worked_example.json`, `figs/` … |
| `notebooks/01_eda_and_ml.ipynb` | exploratory notebook (superseded by the pipeline; its QAOA prototype is PyTorch, not Qiskit) |

## Reproduce (clean environment, CPU only, ≈4 min on 2 cores)
```bash
git clone https://github.com/norlab-ulaval/BorealTC.git --branch python --depth 1     # MIT licence, keep LICENSE
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && playwright install chromium
python rover_pipeline.py --data BorealTC/data/borealtc --out results     # seeds 11, 23, 37
python analyze.py results BorealTC/data/borealtc
python make_report.py results Rover_Energy_Challenge_Solution.pdf
```
`--data` may point at the folder that contains `ASPHALT/ FLOORING/ ICE/ SANDY_LOAM/ SNOW/` (the `MIXED/` folder is ignored).
Versions used: see `results/config.json` (Python 3.13, qiskit 2.6.2, qiskit-aer 0.18.4, scikit-learn 1.9.1).

## Design in one paragraph
Predictor input = 9 summary features of the *previous, non-overlapping* 5 s window (prior-sensing assumption); target = effort proxy of the
next window (Eq. 1 in the PDF). Splits are by recording (stratified by terrain), scaling is fitted on train only, hyper-parameters on validation only.
Each of the 12 graph edges is a stack of 1–3 real windows of one terrain. A mission = start, goal, optional waypoint, blocked edges, effort allowance
with 10 % reserve, time limit. QAOA (p=3, 12 qubits = one per edge) minimises a penalised QUBO; budget/time are enforced when decoding;
final route = cheapest *predicted* cost among measured, fully valid bitstrings (rule fixed before reference costs are consulted; **no classical repair**).
Ablation: same shots/selection with a uniform superposition (no optimisation).

## Benchmark scope
The organisers clarified (Discord, 28 Nov 2026) that teams may use their own dataset, route graphs and cost proxies if everything is documented. This repository uses the official BorealTC data with a documented, self-defined graph, cost proxy, missions and evaluation (see the PDF, Sections 3, 6 and 9).

## Attribution
BorealTC (norlab-ulaval/BorealTC, MIT, LaRocque et al., IROS 2024). Qiskit, Qiskit Aer, scikit-learn, NumPy, SciPy, pandas, Matplotlib.
Developed with AI assistance (Google Gemini for the early prototype; Claude for this pipeline and document). The author reviewed the work and is responsible for it.
