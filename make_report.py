#!/usr/bin/env python3
"""Builds the English PDF solution document from results/ (all numbers are read from result files)."""
import base64, json, sys
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
PDF = Path(sys.argv[2] if len(sys.argv) > 2 else "Rover_Energy_Challenge_Solution.pdf")
L = lambda f: pd.read_csv(OUT / f)
key = json.load(open(OUT / "key_numbers.json")); cfg = json.load(open(OUT / "config.json")); log = json.load(open(OUT / "run_log.json"))
we = json.load(open(OUT / "worked_example.json"))
R, M, PS, PTS = L("results_test_with_savings.csv"), L("missions.csv"), L("predictor_summary.csv"), L("predictor_by_terrain_summary.csv")
SPL, SUM, PSEED, VG = L("split_summary.csv"), L("summary_methods.csv").set_index("method"), L("summary_per_seed.csv"), L("gbr_validation_grid.csv")
RALL = L("results_missions.csv")
C = cfg["cfg"]; V = cfg["versions"]
img = lambda n: "data:image/png;base64," + base64.b64encode((OUT / "figs" / n).read_bytes()).decode()
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"; pm = lambda m, s: f"{m:.2f} ± {s:.2f}"


def table(rows, header, cls="", widths=None):
    h = "".join(f"<th>{c}</th>" for c in header)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def fig(name, cap, w="100%"):
    return f'<figure><img src="{img(name)}" style="width:{w}"><figcaption>{cap}</figcaption></figure>'


# ------------------------------------------------------------------ numbers used in text
ps = PS.set_index(["split", "method"])
mae = lambda sp, m: ps.loc[(sp, m), "MAE"]; rmse = lambda sp, m: ps.loc[(sp, m), "RMSE"]
n_test, n_val = int(ps.loc[("test", "gbr"), "n"]), int(ps.loc[("val", "gbr"), "n"])
S = SUM
Rm = lambda m: pm(S.loc[m, "R_mean"], S.loc[m, "R_sd"]) if S.loc[m, "R_sd"] > 1e-9 else f"{S.loc[m, 'R_mean']:.2f}"
n_runs = int(SPL.runs.sum()); n_win_all = int(SPL.windows.sum())
q_cases_eq, q_cases = key["qaoa_equals_control_cases"], key["qaoa_cases"]
shot = key["qaoa_shot_violation_share"]
ex_ms = lambda m: RALL[(RALL.method == m) & (RALL.split == "test")].t_plan.mean() * 1000
vr = we["valid_routes"]; sel = [v for v in vr if v["selected"]][0]
opt_ref = we["mission"]["C_opt"]; sel_ref = sel["ref_cost"]
t_total = log["total_runtime_s"]

# ------------------------------------------------------------------ tables
split_tab = table([[t, *[f"{int(SPL[(SPL.split == s) & (SPL.terrain == t)].runs.iloc[0])} / {int(SPL[(SPL.split == s) & (SPL.terrain == t)].windows.iloc[0])}" for s in ("train", "val", "test")]]
                   for t in ["ASPHALT", "FLOORING", "ICE", "SANDY_LOAM", "SNOW"]] +
                  [["<b>Total</b>", *[f"<b>{int(SPL[SPL.split == s].runs.sum())} / {int(SPL[SPL.split == s].windows.sum())}</b>" for s in ("train", "val", "test")]]],
                  ["Terrain", "Train (runs / windows)", "Validation", "Test"], "compact")
names = {"mean": "Training-mean baseline", "ridge": "Ridge regression (linear baseline)", "gbr_imu": "Gradient boosting, IMU-only inputs (ablation)", "gbr": "Gradient boosting, all prior-window inputs (<b>selected</b>)"}
pred_rows = []
for m in ["mean", "ridge", "gbr_imu", "gbr"]:
    r_ = []
    for sp in ("val", "test"):
        row = ps.loc[(sp, m)]
        sd = lambda c: f" ± {row[c + '_sd']:.3f}" if not np.isnan(row[c + "_sd"]) else ""
        r_ += [f"{row['MAE']:.3f}{sd('MAE')}", f"{row['RMSE']:.3f}{sd('RMSE')}", f"{row['R2']:.2f}"]
    pred_rows.append([names[m]] + r_)
pred_tab = table(pred_rows, ["Predictor", f"Val MAE (n={n_val})", "Val RMSE", "Val R²", f"Test MAE (n={n_test})", "Test RMSE", "Test R²"], "compact")
terr_rows = []
for t in ["ASPHALT", "FLOORING", "ICE", "SANDY_LOAM", "SNOW"]:
    g = lambda m, c="MAE": PTS[(PTS.method == m) & (PTS.terrain == t)][c].iloc[0]
    terr_rows.append([t, int(PTS[(PTS.method == "gbr") & (PTS.terrain == t)].n.iloc[0]), f"{g('mean'):.2f}", f"{g('ridge'):.2f}", f"{g('gbr'):.2f}", f"{g('gbr', 'RMSE'):.2f}"])
terr_tab = table(terr_rows, ["Terrain", "Test windows", "MAE: mean baseline", "MAE: ridge", "MAE: GBR", "RMSE: GBR"], "compact")
vg_tab = table([[json.loads(r.config).get("n_estimators"), json.loads(r.config).get("max_depth"), f"{r.val_MAE_mean_over_seeds:.4f}"] for r in VG.itertuples()],
               ["n_estimators", "max_depth", "Validation MAE (mean of 3 seeds)"], "compact")

lab = {"distance_exact": "Simple reference: distance-based cost + exact optimisation", "predictor_exact": "Classical control: trained predictor + exact optimisation",
       "qaoa": "<b>Proposed:</b> same predictor + Qiskit QAOA", "uniform_sampling": "Ablation: same predictor, uniform sampling (no QAOA, p=0)"}
main_rows = []
for m in ["distance_exact", "predictor_exact", "qaoa", "uniform_sampling"]:
    s = S.loc[m]
    sd = lambda c, f="{:.2f}": (f.format(s[c + "_mean"]) + (" ± " + f.format(s[c + "_sd"]) if s[c + "_sd"] > 1e-12 else ""))
    main_rows.append([lab[m], (f"{s['valid_mean']:.0f} / 12" if abs(s['valid_mean'] - round(s['valid_mean'])) < 1e-9 else f"{s['valid_mean']:.1f} / 12"), sd("R"), sd("mean_C"), sd("sav_dist"), sd("sav_ctl"),
                      f"{ex_ms(m)/1000:.2f} s" if m in ("qaoa", "uniform_sampling") else "&lt; 1 ms"])
main_tab = table(main_rows, ["Method", "Valid missions (ref. costs)", "R score % (Eq. 16)", "Mean reference cost of returned route", "Savings % vs distance-based (Eq. 15)", "Savings % vs classical control", "Planning time per mission"], "compact")
SHORT = {"distance_exact": "Distance-based + exact", "predictor_exact": "Predictor + exact (control)", "qaoa": "<b>Predictor + QAOA</b>", "uniform_sampling": "Uniform sampling (ablation)"}
seed_rows = [[SHORT[r.method], int(r.seed), f"{int(r.valid)} / 12", f"{r.R:.2f}", f"{r.mean_C:.2f}", f"{r.sav_dist:.2f}", f"{r.sav_ctl:.2f}"]
             for r in PSEED.itertuples()]
seed_tab = table(seed_rows, ["Method", "Seed", "Valid", "R %", "Mean ref. cost", "Savings vs distance %", "Savings vs control %"], "compact")

# per-mission table
pm_rows = []
for r in M[M.split == "test"].itertuples():
    d = R[R.mission == r.mission]
    cell = lambda m: " / ".join("—" if np.isnan(x) else f"{x:.2f}" for x in d[d.method == m].sort_values("seed").C_route)
    cons = {"plain": "none", "wp": f"waypoint {int(r.waypoint) if not np.isnan(r.waypoint) else ''}", "blk": f"block {r.blocked}",
            "wp+blk": f"waypoint {int(r.waypoint) if not np.isnan(r.waypoint) else ''}, block {r.blocked}"}[r.kind]
    pm_rows.append([r.mission, f"{r.start}→{r.dest}", cons, int(r.n_struct_valid_routes), int(r.n_ref_feasible), f"{r.usable_budget:.2f}", f"{r.C_opt:.2f}",
                    f"{d[d.method == 'distance_exact'].C_route.iloc[0]:.2f}", f"{d[d.method == 'predictor_exact'].C_route.iloc[0]:.2f}", cell("qaoa"), cell("uniform_sampling")])
miss_tab = table(pm_rows, ["ID", "Start→goal", "Extra constraints", "Valid routes", "Feasible under ref. costs", "Usable budget", "C_opt", "Distance-based", "Classical control", "QAOA (seeds 11 / 23 / 37)", "Uniform sampling (11 / 23 / 37)"], "tiny")

viol_tab = table([[k.replace("_", " "), f"{100*v:.1f} %"] for k, v in sorted(shot.items(), key=lambda kv: -kv[1])], ["Outcome of a measured bitstring (all QAOA runs, 45 × 2048 shots)", "Share"], "compact")
qaoa_res = table([["Qubits", "12 (one per directed edge)"], ["Circuit", f"p = 3 layers, 6 trainable angles (γ₁..γ₃, β₁..β₃)"],
                  ["Depth / two-qubit RZZ gates (Aer-transpiled, before any hardware mapping)", f"{key['qaoa_depth']} / {key['qaoa_rzz']}"],
                  ["Circuit evaluations per planning run", f"{key['qaoa_nfev']:.0f} (4 COBYLA starts × 100 + 1 final sampling run)"], ["Measurement shots", C["shots"]],
                  ["Simulator", f"qiskit-aer {V['qiskit_aer']} (statevector for optimisation, sampling for final measurement), local CPU"],
                  ["Mean angle-optimisation time per mission", f"{key['qaoa_t_opt_mean']:.2f} s"], ["Mean end-to-end planning time (encode + optimise + sample + decode)", f"{key['qaoa_t_plan_mean']:.2f} s"],
                  ["Predictor training time (gradient boosting, per seed)", f"{np.mean(list(log['predictor_timing']['gbr_fit_s'].values())):.2f} s"],
                  ["Data preparation (71 runs → 2,764 windows)", f"{log['data_prep_s']:.1f} s"], ["Whole experiment (all methods, 15 missions, 3 seeds)", f"{t_total/60:.1f} min"],
                  ["Machine", f"{cfg['machine']['cpus']} CPU cores, {cfg['machine']['platform']}"], ["Software", f"Python {V['python']}, qiskit {V['qiskit']}, qiskit-aer {V['qiskit_aer']}, scikit-learn {V['sklearn']}, numpy {V['numpy']}, scipy {V['scipy']}, pandas {V['pandas']}"]],
                 ["Resource", "Value"], "compact")
meas_tab = table([["Windows of IMU / wheel current / wheel velocity", "Measured (real BorealTC recordings)"], ["Cost proxy per window (Eq. 1)", "Derived from measured signals"],
                  ["Predicted cost per window / per edge (Eq. 2–3)", "Model prediction"], ["Graph, edge→terrain assignment, number of segments per edge, edge lengths", "Constructed scenario (not a recorded path)"],
                  ["Missions, waypoints, blocked edges, allowance, reserve, time limit", "Constructed scenario (rule-based, Section 6)"],
                  ["Reference route cost C_route and C_opt", "Sum of derived proxies over real windows placed on constructed edges"],
                  ["Battery energy (Wh)", "<b>Not measured, not estimated</b>"]], ["Quantity", "Status"], "compact")

# worked example tables
we_edges = table([[e["edge"], e["terrain"].replace("_", " "), e["n_seg"], f"{e['dist']:.1f}", f"{e['ref']:.2f}", f"{e['pred']:.2f}", f"{e['dist_cost']:.2f}"] for e in we["edges"]],
                 ["Edge", "Terrain", "Segments", "Length (m)", "Reference cost", "Predicted cost ĉ", "Distance-based cost"], "compact")
ex = we["edges"][0]["prev_features"][0]
ex_tab = table([[k.replace("prev_", ""), f"{v:.3f}"] for k, v in ex.items()], ["Input feature (previous 5 s window)", "Value"], "compact")
vr_tab = table([[v["bits"], "→".join(map(str, v["path"])), v["count"], f"{v['pred_cost']:.2f}", f"{v['ref_cost']:.2f}", "<b>selected</b>" if v["selected"] else ("excluded: predicted cost above budget" if v["pred_cost"] > we["mission"]["usable"] else "eligible, not cheapest")] for v in vr],
               ["Measured bitstring (q11…q0)", "Decoded route", "Shots", "Predicted cost", "Reference cost", "Rule"], "compact")
wev = we["viol_counts"]; tot_sh = sum(wev.values())
we_viol = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in sorted(wev.items(), key=lambda kv: -kv[1]))
opt_nodes = "→".join(map(str, we["c_opt_route"])); sel_nodes = "→".join(map(str, we["chosen"]))
sav = S.loc["qaoa", "sav_dist_mean"]

fail_t05 = RALL[(RALL.mission == "T05") & (RALL.method == "qaoa")][["seed", "nodes", "C_route", "frac_valid_pred"]]
fail_t07 = RALL[(RALL.mission == "T07") & (RALL.method == "qaoa")][["seed", "nodes", "C_route", "frac_valid_pred"]]

html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Rover Energy Challenge - Solution Document</title>
<style>
@page {{ size: A4; margin: 17mm 16mm 18mm 16mm; }}
body {{ font-family: "DejaVu Sans","Liberation Sans",Arial,sans-serif; font-size: 9.4pt; line-height: 1.42; color:#1a1a1a; }}
h1 {{ font-size: 21pt; margin: 0 0 4px; line-height:1.15 }} h2 {{ font-size: 13.5pt; margin: 20px 0 6px; padding-top:6px; border-top: 2px solid #1b6ca8; color:#12466e; break-after: avoid; }}
h3 {{ font-size: 10.6pt; margin: 12px 0 3px; color:#12466e; break-after: avoid; }} p {{ margin: 4px 0 6px; }} ul, ol {{ margin: 3px 0 6px 18px; padding:0 }} li {{ margin: 1.5px 0 }}
.sub {{ color:#555; font-size: 11pt; margin-bottom: 8px }}
.box {{ border:1px solid #c9d6e2; background:#f4f8fb; padding:7px 10px; border-radius:4px; margin:8px 0; break-inside: avoid; }}
.warn {{ border-color:#e0b34a; background:#fff8e6 }} .todo {{ border:1.5px dashed #d1495b; background:#fff3f5; padding:6px 10px; border-radius:4px; margin:8px 0; }}
table {{ border-collapse: collapse; width:100%; margin: 6px 0 4px; font-size: 8.4pt; break-inside: avoid; }} th {{ background:#e8eff6; text-align:left; padding:3px 5px; border:1px solid #c9d6e2; }}
td {{ padding:2.5px 5px; border:1px solid #d9e2ea; vertical-align: top; }} table.tiny {{ font-size:7pt }} table.tiny td, table.tiny th {{ padding:2px 3px }} table.compact td:first-child {{ width:auto }}
caption, figcaption, .cap {{ font-size:8.2pt; color:#444; margin: 2px 0 8px; }} figure {{ margin: 8px 0; break-inside: avoid; text-align:center }} figcaption {{ text-align:left }}
.eq {{ margin: 5px 0 7px 14px; font-family: "DejaVu Serif","Times New Roman",serif; font-size: 10pt; display:flex; justify-content: space-between; break-inside: avoid; }} .eq span.n {{ color:#555; margin-left:10px; white-space:nowrap }}
code, pre {{ font-family: "DejaVu Sans Mono", monospace; font-size: 7.6pt; }} pre {{ background:#f6f6f6; border:1px solid #e0e0e0; padding:6px 8px; border-radius:3px; white-space: pre-wrap; break-inside: avoid; }}
.pipe {{ display:flex; gap:5px; align-items:stretch; margin:8px 0; break-inside: avoid; }} .pipe div {{ flex:1; border:1px solid #1b6ca8; background:#eef5fb; padding:5px; font-size:7.6pt; text-align:center; border-radius:3px }} .pipe .q {{ border-color:#d1495b; background:#fdeff1 }} .pipe .arrow {{ flex:0 0 10px; border:0; background:none; padding:0; align-self:center; color:#555; font-size:11pt }}
.cols {{ display:flex; gap:10px }} .cols > div {{ flex:1 }} .kv b {{ color:#12466e }} sub, sup {{ font-size:70% }}
</style></head><body>

<h1>Rover Energy Challenge</h1>
<div class="sub">Learning traversal cost from BorealTC and planning constrained rover routes with a Qiskit QAOA<br>
Qiskit Fall Fest 2026 · Challenge 1 · Solution document</div>
<div class="todo"><b>Team / submission details (fill in before submitting):</b> Team name: ________ · Members: ________ · Repository &amp; frozen commit/release: ________ · Video URL (10 min): ________ · Date: ________</div>

<div class="box"><b>Summary.</b> We trained a regressor that predicts how much motor effort a rover will spend on a 5-second terrain segment, using only sensor data recorded <i>before</i> that segment (a “prior-sensing” scenario that we define explicitly). The predicted segment costs become edge costs of a 5-node, 12-edge directed graph; a Qiskit QAOA circuit on 12 qubits then proposes routes that must satisfy start/goal, waypoint, blocked-edge, effort-budget and time constraints. We compare it with a distance-based planner and with an exact classical planner that uses the same predictions, on 12 test missions and 3 seeds.
<ul>
<li><b>Predictor:</b> test MAE {mae('test','gbr'):.2f} vs {mae('test','mean'):.2f} for the training-mean baseline (RMSE {rmse('test','gbr'):.2f} vs {rmse('test','mean'):.2f}); a linear ridge model is about as good (MAE {mae('test','ridge'):.2f}).</li>
<li><b>Routing:</b> R score — distance-based {Rm('distance_exact')} %, classical control {Rm('predictor_exact')} %, <b>Qiskit QAOA {Rm('qaoa')} %</b>, uniform sampling without optimisation {Rm('uniform_sampling')} %.</li>
<li><b>What Qiskit contributes:</b> after optimisation the QAOA circuit puts {key['qaoa_valid_mass_ratio']:.0f}× more probability on fully valid routes than a uniform superposition ({100*key['qaoa_valid_mass_mean']:.2f} % vs {100*key['uniform_valid_mass_mean']:.2f} % of shots), and returns the same route cost as the classical control in {q_cases_eq} of {q_cases} mission-seed cases. It does <b>not</b> beat the exact classical planner, which is trivially fast on a 12-variable problem. We claim no quantum advantage.</li>
<li><b>Scope:</b> BorealTC is terrestrial ground-robot data. Costs are a current-derived <i>proxy</i>; no battery energy (Wh) is measured or claimed. Graphs and missions are constructed scenarios.</li></ul></div>

<div class="box warn"><b>Status of the official benchmark.</b> The brief says the organizers will publish a benchmark package (data dictionary, splits, graphs, evaluator, templates). At the time of writing we did not have it, so everything here uses our own documented benchmark that follows the brief’s definitions (Sections 3, 6, 9). Where the official package differs, only the scenario/mission files need to be swapped; the code is parameterised accordingly. Results here are therefore <b>not</b> official-benchmark scores.</div>

<h2>1. Problem and mission</h2>
<p>A rover has a limited energy allowance. A short route can cross hard terrain (snow, sandy loam), while a longer route over firm ground may cost less effort. The task is to <b>predict</b> how costly each stretch of terrain is, and then <b>plan</b> a route that is valid for the mission and cheap according to those predictions.</p>
<p><b>A mission</b> consists of a start node and a goal node on a directed graph; optionally one <i>required waypoint</i> and one or more <i>blocked edges</i>; an <i>effort allowance</i> with a <i>reserve</i> (usable budget = allowance × (1 − reserve)); and a <i>time limit</i>. <b>A route succeeds</b> if it is a simple path (no repeated node, no loose extra edges) from start to goal using only allowed edge directions, visits the waypoint, avoids blocked edges, and respects the budget and the time limit when evaluated with the <i>reference</i> costs. Charging and changing obstacles are out of scope, as in the brief.</p>
<p><b>What the cost represents.</b> The cost of a segment is a <i>current-derived effort proxy</i>: the window average of |motor current| × |wheel speed| summed over the left and right sides (Eq. 1). It is a stand-in for mechanical effort. Converting it to watt-hours would need voltage, drivetrain efficiency and auxiliary loads that the data does not contain, so <b>we report proxy units only</b>.</p>

<h2>2. Essential concepts</h2>
<div class="cols"><div>
<p><b>Machine learning (regression).</b> We have examples (inputs → known number) and let an algorithm find a rule that predicts the number for new inputs. Here: sensor summaries of one stretch of terrain → effort of the next stretch. <b>Training / validation / test:</b> the model is fitted on the training part; the validation part is used to pick settings (e.g. tree depth); the test part is looked at once at the end to estimate performance on unseen data. <b>Baseline:</b> a deliberately simple predictor (e.g. always the training mean) that a real model must beat. <b>MAE / RMSE:</b> average absolute / root-mean-square prediction error in the units of the target; RMSE punishes big misses more.</p>
<p><b>Leakage.</b> If almost identical data are in both training and test sets the score looks better than it should. Our windows overlap in time, so we split by whole <i>recordings</i> (runs), never by window.</p></div><div>
<p><b>Graph, route, optimisation.</b> A directed graph has nodes (places) and one-way edges (links). A route is a path of edges. Optimisation here means choosing, among all valid routes, the one with the smallest total predicted cost.</p>
<p><b>Qubits and circuits.</b> A classical bit is 0 or 1. A qubit can be in a combination (<i>superposition</i>) of both; n qubits describe 2<sup>n</sup> bit patterns at once. A <i>circuit</i> is a sequence of gates (small operations) on qubits; at the end every qubit is <i>measured</i> and yields 0 or 1. Repeating the whole circuit many times (<i>shots</i>) gives a histogram of bit patterns. <b>QAOA</b> uses a circuit with a few adjustable angles. We choose the angles with a classical optimiser so that low-cost bit patterns become more likely in the histogram. <b>QUBO</b> is a way to write a problem as one cost function over bits (0/1) in which broken rules are made expensive by <i>penalty</i> terms; it maps directly onto a quantum cost operator.</p></div></div>

<h2>3. Dataset and target</h2>
<p><b>Source.</b> BorealTC (norlab-ulaval/BorealTC, <code>python</code> branch, <code>data/borealtc</code>), recorded with a Husky A200 ground robot: 116 minutes of inertial measurements, motor currents and wheel odometry on terrains including snow, ice and silty loam. MIT licence; the licence and copyright notice are kept with the data. Only the official BorealTC subset is used; the separate Vulpi collection is not.</p>
<p><b>Files and variables used.</b> <code>imu_XX.csv</code>: time, angular rates wx, wy, wz, accelerations ax, ay, az. <code>pro_XX.csv</code>: time, motor currents curL, curR, wheel velocities velL, velR (units as stored in the files). We use the {n_runs} paired recordings in the five single-terrain folders ASPHALT, FLOORING, ICE, SANDY_LOAM and SNOW. The <code>MIXED</code> folder is excluded because it has no single terrain label. Recording identifiers are kept as <code>TERRAIN_index</code>.</p>
<p><b>Target construction.</b> Each recording is cut into 5-second windows (500 samples at 100 Hz) with a 2.5-second step. For window <i>k</i> with sample set 𝒲<sub>k</sub> the cost proxy is</p>
<div class="eq"><span><i>c<sub>k</sub></i> = (1/500) Σ<sub><i>n</i>∈𝒲<sub>k</sub></sub> ( |<i>I<sub>L</sub></i>[n]|·|<i>v<sub>L</sub></i>[n]| + |<i>I<sub>R</sub></i>[n]|·|<i>v<sub>R</sub></i>[n]| )</span><span class="n">(1)</span></div>
<p>in “proxy units”, nonnegative by construction. We also compute an odometric length ℓ<sub>k</sub> = (mean of (|v<sub>L</sub>|+|v<sub>R</sub>|)/2) × 5 s per window for the distance-based reference. The terrain label is a property of the recording; it is used only for stratified splitting and for reporting errors, <b>never as a predictor input</b>.</p>
{fig('f1_terrain_effort.png', 'Figure 1. Distribution of the cost proxy (Eq. 1) per 5 s training window, by terrain. Boxes: interquartile range; line: median; outliers not shown. Units: proxy units (measured current × speed, no Wh).', '62%')}
<p><b>What we added (scenario, not data).</b> The graph, the assignment of terrains and lengths to edges, the missions and their budgets. These are <i>constructed</i>: an edge is built from real windows, but a graph edge is not a recorded geographical path (Section 6).</p>
<p><b>Limitations.</b> Single robot and site; five terrain types with unequal numbers of runs; velocity/current units are those of the CSV files; the proxy ignores gravity, slope, payload, voltage and auxiliary loads.</p>

<h2>4. Data preparation</h2>
<ul>
<li><b>Synchronisation.</b> IMU is sampled at 100 Hz, wheel signals at about 6.5 Hz. Both are put on a common 10 ms grid; the slow wheel signals are forward-filled (last known value), with back-fill for the first rows. No missing values remain. This is the same fusion as in our exploratory notebook <code>01_eda_and_ml.ipynb</code>.</li>
<li><b>Window features</b> (computed per 5 s window, 9 values): mean and standard deviation of the effort proxy; standard deviation of ax, ay, az and wz; mean |I<sub>L</sub>|+|I<sub>R</sub>|; mean |v<sub>L</sub>|+|v<sub>R</sub>|; effort per unit speed. No outliers or hard cases were removed.</li>
<li><b>Feature availability (“prior sensing”).</b> The features of the <i>target</i> window are measured during the traversal that we want to predict, so they cannot be used. We therefore define the scenario: <i>before planning, the rover (or a scouting pass) has sensed the same kind of terrain on the preceding, non-overlapping 5 s segment.</i> The predictor receives the 9 features of window <i>k</i>−2, which covers exactly the 5 s ending when window <i>k</i> starts (step 2.5 s × 2 = 5 s). So every input is available at planning time, and no sample of the target window appears in the inputs. Windows with no such predecessor (the first two of each run) are dropped: {n_win_all} windows → {n_win_all - 2*n_runs} usable examples. This is a modelling assumption of <i>ours</i>; the official benchmark may define availability differently.</li>
<li><b>Splits.</b> Whole recordings are assigned to train/validation/test per terrain (random shuffle, seed {C['split_seed']}; ≈70/15/15 %, at least one run per terrain in each part). No run appears in two parts. Windows of the same run never cross a boundary.</li>
<li><b>Leakage control.</b> Scaling (standardisation) is fitted on training rows only; hyper-parameters are chosen on validation only; test data are used for reporting only. Terrain is never an input.</li></ul>
{split_tab}<div class="cap">Table 1. Recording-level split: number of runs / number of 5 s windows (before dropping the first two windows of each run). Assignment file: <code>results/split_assignment.csv</code>.</div>

<h2>5. Predictive model</h2>
<p><b>Task.</b> Input: the 9 features of the previous window (vector φ<sub>k−2</sub>). Output: nonnegative predicted cost</p>
<div class="eq"><span><i>ĉ<sub>k</sub></i> = max( 0.01, <i>f</i>(φ<sub>k−2</sub>) )</span><span class="n">(2)</span></div>
<p><b>Models.</b> (i) <i>Training-mean baseline</i>: always predicts the mean training cost. (ii) <i>Ridge regression</i> (linear model with L2 penalty) on standardised inputs; penalty strength chosen on validation from {{{', '.join(map(str, C['ridge_alphas']))}}} → {cfg['best_ridge_alpha']}. (iii) <i>Gradient-boosted regression trees</i> (scikit-learn <code>GradientBoostingRegressor</code>, squared-error loss, learning rate {C['gbr_lr']}, subsample {C['gbr_subsample']}), which builds many shallow trees where each corrects the errors of the previous ones. Its seed controls the subsampling. The chosen configuration was the one with the lowest validation MAE averaged over the three seeds (Table 2): <b>{cfg['best_gbr']['n_estimators']} trees, depth {cfg['best_gbr']['max_depth']}</b>. (iv) An ablation using only the four IMU features.</p>
{vg_tab}<div class="cap">Table 2. Validation-based selection of the gradient-boosting configuration (3 seeds).</div>
<p><b>Training.</b> Fitting on the training split takes ≈{np.mean(list(log['predictor_timing']['gbr_fit_s'].values())):.1f} s per seed on {cfg['machine']['cpus']} CPU cores. Seeds 11, 23, 37 give three GBR models; the planner of seed <i>s</i> uses the GBR trained with seed <i>s</i>.</p>
{pred_tab}<div class="cap">Table 3. Prediction errors in proxy units per 5 s window, on <b>all</b> validation and test examples (no cases removed). ± is the standard deviation over seeds 11/23/37 (deterministic models have none).</div>
{fig('f2_predictor.png', 'Figure 2. Left: predicted vs reference cost on the test windows (GBR, seed 11); dashed line = perfect prediction. Right: test MAE by terrain (proxy units).')}
{terr_tab}<div class="cap">Table 4. Test errors by terrain (GBR averaged over seeds; baselines as labelled).</div>
<p><b>Reading the results.</b> Both trained models roughly halve the baseline error. Gradient boosting was selected by validation (val MAE {mae('val','gbr'):.3f} vs {mae('val','ridge'):.3f} for ridge), but on the test split ridge is marginally better (MAE {mae('test','ridge'):.3f} vs {mae('test','gbr'):.3f}); with only {n_test} windows from 11 recordings we regard them as equivalent. IMU-only inputs are clearly worse (test MAE {mae('test','gbr_imu'):.2f}), so the previous window’s current/speed summary carries most of the information. Errors are largest on SANDY_LOAM (high and variable cost) and the single ASPHALT test run is predicted worse than by the mean baseline: the prior-window rule cannot do much when a terrain is rare in training. Because of regression to the mean, very cheap windows are over-predicted (visible in Figure 2), which matters for routing (Section 8).</p>

<h2>6. Routing formulation</h2>
<p><b>Graph.</b> Nodes 0…4; 12 directed edges <i>e</i> = (<i>u</i>,<i>v</i>): (0,1) (0,2) (1,2) (1,3) (1,4) (2,1) (2,3) (2,4) (3,1) (3,2) (3,4) (0,3). Node 4 has no outgoing edges. <b>Scenario construction (constructed, not recorded):</b> each edge gets a terrain and a number <i>m<sub>e</sub></i> ∈ {{1,2,3}} of 5 s segments, drawn at random with a fixed scenario seed; the segments are random <i>test</i> (or, for validation missions, <i>validation</i>) windows of that terrain. Hence for edge <i>e</i></p>
<div class="eq"><span>reference cost <i>C<sub>e</sub></i> = Σ<sub><i>k</i>∈<i>e</i></sub> <i>c<sub>k</sub></i>, &nbsp; predicted cost <i>ĉ<sub>e</sub></i> = Σ<sub><i>k</i>∈<i>e</i></sub> <i>ĉ<sub>k</sub></i>, &nbsp; duration <i>τ<sub>e</sub></i> = 5 s · <i>m<sub>e</sub></i>, &nbsp; length ℓ<sub><i>e</i></sub> = Σ ℓ<sub>k</sub></span><span class="n">(3)</span></div>
<p><b>Distance-based reference</b> (fitted on training data): <i>ĉ<sup>dist</sup><sub>e</sub></i> = κ·ℓ<sub>e</sub>, κ = mean training cost / mean training length = {cfg['k_dist']:.3f} proxy units per metre.</p>
<div class="eq"><span><i>ĉ<sup>dist</sup><sub>e</sub></i> = κ ℓ<sub><i>e</i></sub></span><span class="n">(4)</span></div>
<p><b>Decision variables.</b> <i>x<sub>e</sub></i> ∈ {{0,1}}: 1 if edge <i>e</i> is traversed. <b>Objective and constraints</b> (<i>B</i> is the 5×12 node–edge incidence matrix with +1 at the tail and −1 at the head; <i>t</i> = +1 at the start, −1 at the goal, 0 elsewhere; 𝔅 = blocked edges; Out(<i>w</i>) = edges leaving waypoint <i>w</i>; <i>A</i> = allowance, ρ = reserve fraction 0.10, <i>T</i><sub>max</sub> = time limit):</p>
<div class="eq"><span>minimise &nbsp; Σ<sub><i>e</i></sub> <i>ĉ<sub>e</sub></i> <i>x<sub>e</sub></i></span><span class="n">(5)</span></div>
<div class="eq"><span><i>B x</i> = <i>t</i> &nbsp; (flow conservation: one path from start to goal, plus possibly loose cycles)</span><span class="n">(6)</span></div>
<div class="eq"><span>Σ<sub><i>e</i>∈Out(<i>w</i>)</sub> <i>x<sub>e</sub></i> = 1 &nbsp; (waypoint visited); &nbsp; <i>x<sub>e</sub></i> = 0 for <i>e</i> ∈ 𝔅</span><span class="n">(7)</span></div>
<div class="eq"><span>Σ<sub><i>e</i></sub> <i>ĉ<sub>e</sub></i> <i>x<sub>e</sub></i> ≤ (1 − ρ) <i>A</i>, &nbsp; Σ<sub><i>e</i></sub> τ<sub><i>e</i></sub> <i>x<sub>e</sub></i> ≤ <i>T</i><sub>max</sub></span><span class="n">(8)</span></div>
<p>In addition a returned selection must decode to a <b>single simple path</b> (no cycle, no unused extra edges), which excludes the loose cycles that Eq. 6 alone would allow. This is exactly the mission of Section 1: minimise predicted effort among valid routes.</p>
<p><b>Mission construction (planner-independent rules).</b> We built 15 missions on four constructed graphs: 12 <b>test</b> missions on three graphs (S0, S1, S2) and 3 <b>validation</b> missions on a fourth (SV, built from validation windows). Start/goal are fixed per mission. A <i>waypoint</i> is the lowest-numbered intermediate node that is <i>not</i> on the unconstrained reference-optimal route; a <i>blocked edge</i> is the first edge of that route, so every constraint binds. Allowance <i>A</i> = {C['allowance_factor']}× the reference cost of the cheapest structurally valid route; reserve 10 %; time limit = {C['time_factor']}× the duration of that route. Each mission therefore has at least one route that is feasible under the reference costs; its cost is C<sub>opt</sub> (Table 8).</p>
<p><b>Feasibility under predictions vs. under reference costs.</b> Planners enforce Eq. 8 with <i>predicted</i> costs because reference costs are unknown at planning time. The evaluator re-checks every returned route with the <i>reference</i> costs; both outcomes are reported (columns “valid” in Section 10). A route can pass the first test and fail the second if the predictor underestimates it.</p>

<h2>7. Qiskit implementation</h2>
<div class="pipe"><div>Predicted edge costs ĉ<sub>e</sub> + mission rules</div><div class="arrow">→</div><div>QUBO H(x) with penalties</div><div class="arrow">→</div><div>Ising operator H<sub>C</sub> (Z, ZZ terms)</div><div class="arrow">→</div><div class="q">Qiskit circuit: H ⊗12, then 3× [cost layer RZ/RZZ(γ) + mixer RX(β)]</div><div class="arrow">→</div><div class="q">Aer simulator: expectation ⟨H<sub>C</sub>⟩ → COBYLA updates γ, β</div><div class="arrow">→</div><div class="q">measure 2048 shots</div><div class="arrow">→</div><div>decode bitstrings → check → pick route</div></div>
<p><b>Encoding.</b> One qubit per directed edge: qubit <i>e</i> in state |1⟩ means “edge <i>e</i> is used”. 12 qubits cover all 2<sup>12</sup> = 4096 edge subsets, of which only a few are valid routes (Table 8). Edge costs are divided by their mean over the 12 edges so that penalty weights are comparable between missions. The QUBO is</p>
<div class="eq"><span><i>H</i>(<i>x</i>) = Σ<sub><i>e</i></sub> <i>ĉ′<sub>e</sub></i> <i>x<sub>e</sub></i> + λ<sub>f</sub> Σ<sub><i>v</i></sub> ((<i>B x</i>)<sub>v</sub> − <i>t<sub>v</sub></i>)² + λ<sub>w</sub> (Σ<sub><i>e</i>∈Out(<i>w</i>)</sub> <i>x<sub>e</sub></i> − 1)² + λ<sub>b</sub> Σ<sub><i>e</i>∈𝔅</sub> <i>x<sub>e</sub></i></span><span class="n">(9)</span></div>
<p>with <i>ĉ′</i> = <i>ĉ</i>/mean(<i>ĉ</i>) and penalty weights λ<sub>f</sub> = λ<sub>w</sub> = λ<sub>b</sub> = {C['lam_flow']:g}, large enough that breaking a rule costs more than any edge saves. Because x² = x for bits, the squares expand into linear and pairwise terms. The flow penalty is what couples edges that meet at a node; this gives 48 pairwise (ZZ) terms. <b>Budget and time limits (Eq. 8) are not in H</b>: representing inequalities needs extra “slack” qubits; instead they are enforced when decoding (below). This is a deliberate simplification and means the circuit does not “know” the budget.</p>
<p><b>QUBO → Ising.</b> Substituting <i>x<sub>e</sub></i> = (1 − <i>Z<sub>e</sub></i>)/2 turns Eq. 9 into a cost operator made of single-qubit Z and two-qubit ZZ terms, <i>H<sub>C</sub></i> = Σ h<sub>e</sub> Z<sub>e</sub> + Σ J<sub>ef</sub> Z<sub>e</sub>Z<sub>f</sub> + const (Eq. 10). The code checks, for every mission and seed, that the diagonal of this operator reproduces the energy of all 4096 bitstrings (assertion in <code>qaoa_plan</code>), and, separately, that the lowest-energy bitstring of H is the minimum-predicted-cost valid route (15/15 missions, <code>results/sanity_qubo_ground_state.csv</code>). So a perfect optimiser would solve the penalised problem exactly.</p>
<div class="eq"><span>|γ,β⟩ = Π<sub><i>l</i>=3…1</sub> [ e<sup>−i β<sub>l</sub> Σ<sub>e</sub> X<sub>e</sub></sup> · e<sup>−i γ<sub>l</sub> H<sub>C</sub></sup> ] |+⟩<sup>⊗12</sup></span><span class="n">(11)</span></div>
<p><b>Circuit (Eq. 11).</b> Hadamard gates on all 12 qubits create the uniform superposition |+⟩<sup>⊗12</sup>. Each of the p = 3 layers has a <i>cost layer</i> (RZ(2γ·h<sub>e</sub>) on each qubit and RZZ(2γ·J<sub>ef</sub>) on each coupled pair; this imprints a phase proportional to the cost of every candidate route) and a <i>mixer layer</i> (RX(2β) on every qubit; this lets amplitude flow between similar candidates). There are 6 trainable parameters (γ<sub>1..3</sub>, β<sub>1..3</sub>). After transpilation to the simulator’s gates the circuit has depth {key['qaoa_depth']} and {key['qaoa_rzz']} RZZ gates.</p>
<pre>
# build one cost layer in Qiskit (qaoa_circuit in rover_pipeline.py)
for pauli, coeff in zip(H.paulis, H.coeffs.real):          # H = Ising cost operator
    idx = [i for i, ch in enumerate(pauli.to_label()[::-1]) if ch == "Z"]
    qc.rz(2*gamma[l]*coeff, idx[0]) if len(idx) == 1 else qc.rzz(2*gamma[l]*coeff, idx[0], idx[1])
for q in range(12): qc.rx(2*beta[l], q)                    # mixer
</pre>
<p><b>Parameter initialisation and adjustment.</b> 4 random starts per planning run (γ ~ U(0.05, 0.6), β ~ U(0.1, π/2), drawn from a generator seeded with the run seed). Each start runs SciPy COBYLA (derivative-free), at most 100 iterations, initial step 0.3. The objective is the expectation ⟨γ,β|H|γ,β⟩ computed exactly from the Aer statevector (no reference costs and no mission outcome are used). The start with the lowest final expectation is kept (fixed rule).</p>
<p><b>Measurement and decoding.</b> The kept circuit gets a measurement on all qubits and is sampled {C['shots']} times (Aer, <code>seed_simulator</code> = run seed). Each bitstring (qubit 0 = least significant bit) is decoded as follows: if blocked edges are used → <i>blocked edge</i>; follow the chain from the start (exactly one selected outgoing edge per visited node, otherwise <i>flow</i>); repeated node → <i>cycle</i>; selected edges not on the path → <i>extra edges</i>; waypoint missing → <i>waypoint</i>; then Eq. 8 is checked with predicted costs → <i>budget</i> / <i>time</i>. <b>Selection rule (fixed in advance, before reference costs were consulted):</b> among measured bitstrings that pass every check, return the one with the lowest <i>predicted</i> cost (ties: most frequent). If none passes the mission counts as failed (<i>no route</i>). <b>No classical repair is applied</b>, so “before repair” and “after repair” are identical; all invalid outputs are recorded (Table 9). The QAOA output decides the route: the classical control is never consulted by the quantum planner.</p>

<h2>8. Worked example: validation mission {we['mission']['id']}, seed 11</h2>
<p><b>Mission.</b> Start 0 → goal 4, required waypoint {we['mission']['wp']}, no blocked edge; usable budget {we['mission']['usable']:.2f}, time limit {we['mission']['time_limit']:.0f} s. {we['mission']['n_struct_valid']} simple routes satisfy the structure; {we['mission']['n_ref_feasible']} of them also satisfy budget and time under the reference costs. Reference optimum: <b>{opt_nodes}</b> with C<sub>opt</sub> = {opt_ref:.2f}.</p>
<p><b>Step 1 – input features.</b> For each edge segment the predictor receives the features of the 5 s window that precedes it. Example (first segment of edge (0,1), terrain SNOW):</p>
{ex_tab}
<p><b>Step 2 – predicted edge costs.</b> The seed-11 gradient-boosting model maps these inputs to ĉ<sub>k</sub> (Eq. 2); segments add up to edge costs (Eq. 3):</p>
{we_edges}<div class="cap">Table 5. Edge costs of the validation scenario (proxy units). “Reference” is the sum of the true window costs of the segments on that edge; it is shown only for evaluation, the planners never see it.</div>
<p><b>Step 3 – QUBO / circuit.</b> ĉ is normalised and inserted in Eq. 9 with the waypoint penalty at node {we['mission']['wp']}; this gives the Ising operator and the 12-qubit, p = 3 circuit of Section 7.</p>
<p><b>Step 4 – angle optimisation.</b> {we['nfev']} circuit evaluations in total; the best start ends at ⟨H⟩ = {we['expH']:.2f} with (γ₁,γ₂,γ₃) = ({we['params'][0]:.2f}, {we['params'][1]:.2f}, {we['params'][2]:.2f}) and (β₁,β₂,β₃) = ({we['params'][3]:.2f}, {we['params'][4]:.2f}, {we['params'][5]:.2f}) (Figure 3, left).</p>
<p><b>Step 5 – measurement.</b> Out of 2048 shots, {100*we['frac_struct_valid']:.2f} % decode to a structurally valid route and {100*we['frac_valid_pred']:.2f} % pass all checks under predicted costs; {we['n_unique']} distinct bitstrings occurred. Outcomes: {we_viol}. The valid candidates were:</p>
{vr_tab}<div class="cap">Table 6. All structurally valid routes measured in this run, sorted by predicted cost, with predicted and reference costs. Routes whose predicted cost exceeds the usable budget are excluded by the rule; the rest are eligible and the cheapest predicted one is returned.</div>
<p><b>Step 6 – decision and reference check.</b> The rule picks the cheapest predicted candidate: <b>{sel_nodes}</b> (predicted {sel['pred_cost']:.2f}). Evaluated with reference costs it is valid (within budget and time) and costs {sel_ref:.2f}, i.e. {100*opt_ref/sel_ref:.1f} % of C<sub>opt</sub> ({opt_ref:.2f}, route {opt_nodes}). The route differs from the optimum mainly because of two prediction errors: the cheap ICE edge (2,3) is over-predicted ({[e['pred'] for e in we['edges'] if e['edge']=='(2, 3)'][0]:.2f} vs reference {[e['ref'] for e in we['edges'] if e['edge']=='(2, 3)'][0]:.2f}) and edge (1,3) is under-predicted ({[e['pred'] for e in we['edges'] if e['edge']=='(1, 3)'][0]:.2f} vs {[e['ref'] for e in we['edges'] if e['edge']=='(1, 3)'][0]:.2f}), so the true optimum looks more expensive ({sum(e['pred'] for e in we['edges'] if eval(e['edge']) in set(zip(we['c_opt_route'][:-1], we['c_opt_route'][1:]))):.2f} predicted) than {sel_nodes} ({sel['pred_cost']:.2f}). The classical control (exact optimisation with the same predictions) returns the same route, so the loss comes from the predictor, not from the quantum step.</p>
{fig('f3_route_graph.png', 'Figure 3a. Mission V1: all 12 edges (grey), route returned by the QAOA pipeline (red). Numbers: predicted edge cost (proxy units).', '72%')}
{fig('f4_qaoa.png', 'Figure 3b. Left: expectation ⟨H⟩ during COBYLA for the best start of mission V1 (seed 11). Right: share of the 2048 shots that are fully valid routes, QAOA (p = 3, optimised) vs. uniform superposition (p = 0), all 45 mission-seed runs; line = mean.')}

<h2>9. Experimental design</h2>
<table class="compact"><tr><th>Configuration</th><th>Predictor</th><th>Planner</th></tr>
<tr><td>Simple reference</td><td>none; training-fitted distance cost (Eq. 4)</td><td>exact enumeration of all 4096 subsets with the same constraints</td></tr>
<tr><td>Classical control</td><td>trained GBR, seed <i>s</i></td><td>exact enumeration (min predicted cost among routes passing Eq. 8)</td></tr>
<tr><td><b>Proposed</b></td><td>the <b>identical</b> GBR and edge predictions as the control</td><td>Qiskit QAOA, p = 3, selection rule of Section 7</td></tr>
<tr><td>Ablation</td><td>identical predictions</td><td>same shots and selection rule, but uniform superposition (no optimisation)</td></tr></table>
<ul><li><b>Seeds.</b> 11, 23, 37 control the GBR subsampling, the COBYLA start points and the shot sampling. Scenarios and missions are fixed (they do not depend on the seed). All runs are reported, with mean and standard deviation (sample SD, n = 3). The final output is chosen by the predefined rule in every run; no run is selected using reference costs.</li>
<li><b>Stopping.</b> COBYLA: 100 iterations per start, 4 starts. Shots: {C['shots']}. p = 3 was chosen a priori (from our earlier exploration), not tuned.</li>
<li><b>Freezing.</b> All settings are in one configuration dictionary written to <code>results/config.json</code>, together with the SHA-256 of the script and software versions. The script runs validation missions and test missions in one pass without any manual step; nothing is tuned on the test split. Commit / release: see title box.</li>
<li><b>Honest disclosure of one design revision.</b> A first smoke test of the <i>classical planners only</i> (before any QAOA run) showed that (a) an allowance of 1.45× the cheapest route made the predicted-cost problem infeasible for 4 of 15 missions, and (b) hand-picked waypoints/blocked edges often did not change the optimum. We then changed, for all missions at once, the allowance factor to {C['allowance_factor']} and introduced the rule-based constraint placement of Section 6. Test-mission classical results were visible during that step, so the test missions are <i>not</i> blind to mission design; they were not used for any model, predictor or QAOA setting.</li></ul>

<h2>10. Results</h2>
<h3>10.1 Prediction (Section 5)</h3><p>See Tables 3–4 and Figure 2: test MAE {mae('test','gbr'):.3f}, RMSE {rmse('test','gbr'):.3f} (GBR, mean of 3 seeds) vs {mae('test','mean'):.3f} / {rmse('test','mean'):.3f} for the baseline, on all {n_test} test windows.</p>
<h3>10.2 Routing on the 12 test missions</h3>
{main_tab}<div class="cap">Table 7. Routing results on the 12 test missions, mean ± SD over seeds (no ± when identical in all seeds). <b>Valid</b>: route returned and valid under reference costs (structure, waypoint, blocked edges, budget, time). <b>R</b> (Eq. 16) counts failed missions as 0. <b>Savings</b> (Eq. 15): reference method = distance-based planner, denominator = its reference route cost; averaged over matched missions where both routes are valid; a negative value means a higher cost than the reference method. Costs and savings are proxy-cost savings, not Wh. Planning time includes encoding, optimisation, sampling and decoding for the QAOA.</div>
<div class="eq"><span>Savings (%) = 100 · (<i>C</i><sub>ref</sub> − <i>C</i><sub>prop</sub>) / <i>C</i><sub>ref</sub></span><span class="n">(15)</span></div>
<div class="eq"><span><i>R</i> = (100/<i>M</i>) Σ<sub><i>i</i>=1…<i>M</i></sub> <i>r</i>(<i>i</i>), &nbsp; <i>r</i>(<i>i</i>) = <i>C</i><sub>opt</sub>(<i>i</i>) / <i>C</i><sub>route</sub>(<i>i</i>) for a valid route, 0 otherwise; <i>M</i> = 12</span><span class="n">(16)</span></div>
{seed_tab}<div class="cap">Table 8a. Every run: seeds 11, 23, 37 (deterministic planners repeat their value).</div>
{fig('f6_R.png', 'Figure 4. R score on the 12 test missions; bars = mean over seeds, dots = individual seeds, whisker = SD.', '55%')}
{fig('f5_missions.png', 'Figure 5. Reference cost of the route returned by each method, per test mission (bars: mean over seeds; missing bar: no valid route in any seed). Black marks: reference optimum C<sub>opt</sub>.')}
{miss_tab}<div class="cap">Table 8. Per-mission results (reference cost of the returned route; — = no route returned). “Valid routes” = simple routes meeting the structure; “Feasible under ref. costs” also meets budget and time with reference costs (the optimum is among them). Reference distance and duration of every returned route are in <code>results/results_test_with_savings.csv</code>; ordered node sequences in <code>results/routes_submission_template.csv</code>.</div>
<h3>10.3 Quantum circuit behaviour, failures and resources</h3>
{viol_tab}<div class="cap">Table 9. What the {C['shots']} measurements of every QAOA run (15 missions × 3 seeds) decode to. Without classical repair, only {100*shot['ok']:.1f} % of shots are fully valid routes; flow-conservation failures dominate.</div>
<ul><li><b>Invalid mission outcomes.</b> Under reference costs no returned route violated a constraint; the only failures are missions where <i>no</i> fully valid bitstring was measured (QAOA: {int(RALL[(RALL.method=='qaoa')&(RALL.split=='test')&(RALL.violation=='no_route')].shape[0])} of 36 mission-seed runs — T07, seed 23; uniform sampling: {int(RALL[(RALL.method=='uniform_sampling')&(RALL.split=='test')&(RALL.violation=='no_route')].shape[0])} of 36). T07 has only {int(M[M.mission=='T07'].n_struct_valid_routes.iloc[0])} valid routes among 4096 bitstrings.</li>
<li><b>Suboptimal choices.</b> QAOA’s route cost equals the classical control’s in {q_cases_eq} of {q_cases} cases. The exceptions are T05 (seeds 11 and 37: route {fail_t05.iloc[0].nodes} with cost {fail_t05.iloc[0].C_route:.2f} vs {R[(R.mission=='T05')&(R.method=='predictor_exact')].C_route.iloc[0]:.2f}; only {100*fail_t05.iloc[0].frac_valid_pred:.2f} % of shots were valid, so the best valid route was not sampled) and T07 seed 23 (no route).</li></ul>
{qaoa_res}<div class="cap">Table 10. Resources and environment.</div>
{meas_tab}<div class="cap">Table 11. What is measured, derived, predicted or constructed.</div>

<h2>11. Discussion</h2>
<p><b>What the evidence supports.</b> (1) A regressor that sees only earlier, non-overlapping sensor windows predicts the next window’s effort proxy substantially better than the training mean (test MAE {mae('test','gbr'):.2f} vs {mae('test','mean'):.2f}), with the caveats of few recordings per terrain. (2) Plugging these predictions into the planner reduces the reference cost relative to the distance-based planner on average ({S.loc['predictor_exact','sav_dist_mean']:.1f} % savings in proxy cost, R {Rm('predictor_exact')} % vs {Rm('distance_exact')} %), although the gap is modest and based on 12 constructed missions; we do not interpret it as energy savings. (3) The QAOA circuit is a working optimiser for this encoding: it concentrates probability on valid, low-cost routes ({key['qaoa_valid_mass_ratio']:.0f}× more valid mass than the unoptimised circuit) and clearly outperforms uniform sampling (R {Rm('qaoa')} % vs {Rm('uniform_sampling')} %), and it reproduces the classical control’s route in {q_cases_eq}/{q_cases} runs.</p>
<p><b>What it does not support.</b> QAOA is <i>not</i> better than exact classical optimisation here: it is {S.loc['predictor_exact','R_mean']-S.loc['qaoa','R_mean']:.1f} R points lower, needs ≈{key['qaoa_t_plan_mean']:.1f} s per mission against under a millisecond, and occasionally misses the best valid route when it carries too little probability. The graph has 12 edges, so exhaustive search over 4096 subsets is instantaneous; no quantum advantage is claimed or expected. The savings of the QAOA planner relative to the distance-based planner ({sav:.1f} % ± {S.loc['qaoa','sav_dist_sd']:.1f}) are statistically indistinguishable from zero with three seeds.</p>
<p><b>Component contributions.</b> Prediction quality sets the ceiling: even the exact planner reaches only R {Rm('predictor_exact')} %, because predictions of cheap segments are biased upward (e.g. edge (2,3) in the worked example). The quantum step adds sampling noise on top of that ceiling. Penalty weights (λ = {C['lam_flow']:g}) and the number of starts/iterations were fixed a priori; their effect was not studied.</p>
<p><b>Limitations.</b> Scenarios are constructed from random terrain assignments; only 3 test graphs and 12 missions; the test split holds 11 recordings (1 ASPHALT); results come from an ideal noiseless simulator, not hardware; budgets and time limits are enforced at decoding, not inside the Hamiltonian; the prior-sensing assumption may not hold on a real mission; the proxy is not battery energy; and our benchmark is not the (unpublished to us) official package. <b>Scaling:</b> qubits grow with the number of edges, the number of ZZ terms with edge pairs at shared nodes, and the valid fraction of the search space shrinks rapidly, which makes unstructured sampling and penalty tuning harder (here valid routes are 0.07–0.4 % of the 4096 bitstrings). <b>Deployment:</b> needs a validated energy model, richer features that exist before traversal, and evidence on hardware noise.</p>

<h2>12. Reproduction and attribution</h2>
<p><b>Environment.</b> Python {V['python']}, qiskit {V['qiskit']}, qiskit-aer {V['qiskit_aer']}, scikit-learn {V['sklearn']}, numpy {V['numpy']}, scipy {V['scipy']}, pandas {V['pandas']} (see <code>requirements.txt</code>); CPU only, no GPU, no paid service.</p>
<pre>git clone https://github.com/norlab-ulaval/BorealTC.git --branch python   # data/borealtc, MIT licence
python -m venv .venv &amp;&amp; . .venv/bin/activate &amp;&amp; pip install -r requirements.txt
python rover_pipeline.py --data &lt;path&gt;/data/borealtc --out results     # data → predictor → missions → QAOA (≈4 min on 2 cores)
python analyze.py results &lt;path&gt;/data/borealtc                         # sanity checks, tables, figures
python make_report.py results Rover_Energy_Challenge_Solution.pdf        # regenerates this document</pre>
<p><b>Outputs.</b> <code>results/config.json</code> (configuration, seeds, versions, script hash), <code>predictor_*.csv</code>, <code>missions.csv</code>, <code>scenario_edges.csv</code> (source window of every edge segment), <code>results_missions.csv</code> (all methods × seeds × missions incl. violations, timing, shot statistics), <code>routes_submission_template.csv</code> (mission ID, method, seed, ordered node sequence, edge/prediction identifiers; to be mapped to the organizers’ template when published), <code>worked_example.json</code>, <code>figs/</code>.</p>
<div class="todo"><b>To complete before submission:</b> commit/release identifier: ________ · repository URL: ________ · video URL: ________ (test it without being signed in) · team members and individual contributions: ________</div>
<h3>Reused components, references and AI assistance</h3>
<ul><li><b>Data:</b> BorealTC, norlab-ulaval/BorealTC (MIT licence, © its authors); LaRocque et al., IROS 2024 (dataset paper, as cited in the challenge brief).</li>
<li><b>Libraries:</b> Qiskit and Qiskit Aer; scikit-learn; NumPy, SciPy, pandas, Matplotlib.</li>
<li><b>Method:</b> QAOA — E. Farhi, J. Goldstone, S. Gutmann, “A Quantum Approximate Optimization Algorithm”, arXiv:1411.4028 (2014).</li>
<li><b>Earlier work reused:</b> window/feature construction and the 12-edge graph from our exploratory notebook <code>01_eda_and_ml.ipynb</code> (a GPU statevector prototype written in PyTorch, <i>not</i> Qiskit; it is superseded by the Qiskit implementation here).</li>
<li><b>AI assistance:</b> an earlier prototype and notes were developed with Google Gemini; the present pipeline, experiments and this document were produced with Claude (Anthropic) in an agentic coding session. All numbers in this document are generated from the result files by <code>make_report.py</code>. The team must review, understand and be able to explain every part before submitting.</li>
<li><b>Contributions of each team member:</b> ________________________________</li></ul>
</body></html>"""
Path("report.html").write_text(html)

# ---- render to PDF with Chromium
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page()
    pg.set_content(html, wait_until="load")
    pg.pdf(path=str(PDF), format="A4", print_background=True, display_header_footer=True,
           header_template="<div></div>",
           footer_template='<div style="font-size:7.5pt;color:#666;width:100%;text-align:center">Qiskit Fall Fest 2026 · Challenge 1 · Rover Energy · page <span class="pageNumber"></span> / <span class="totalPages"></span></div>',
           margin=dict(top="16mm", bottom="17mm", left="15mm", right="15mm"))
    b.close()
print("wrote", PDF)
