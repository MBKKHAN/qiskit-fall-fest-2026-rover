#!/usr/bin/env python3
"""Post-processing: sanity checks, summary tables and figures from results/ (run after rover_pipeline.py)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).parent))
import rover_pipeline as rp

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
DATA = sys.argv[2] if len(sys.argv) > 2 else "bt/data/borealtc"
FIG = OUT / "figs"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})
COL = {"distance_exact": "#8c8c8c", "predictor_exact": "#1b6ca8", "qaoa": "#d1495b", "uniform_sampling": "#e8a33d"}
LAB = {"distance_exact": "Distance-based + exact", "predictor_exact": "Predictor + exact (classical control)",
       "qaoa": "Predictor + Qiskit QAOA (proposed)", "uniform_sampling": "Uniform sampling (p=0 ablation)"}
TCOL = {"ASPHALT": "#444444", "FLOORING": "#1b6ca8", "ICE": "#4fb0c6", "SANDY_LOAM": "#e8a33d", "SNOW": "#7a5195"}

R = pd.read_csv(OUT / "results_missions.csv")
M = pd.read_csv(OUT / "missions.csv")
PM = pd.read_csv(OUT / "predictor_metrics.csv")
PT = pd.read_csv(OUT / "predictor_by_terrain.csv")
TP = pd.read_csv(OUT / "test_predictions.csv")
key = {}

# ---------------------------------------------------------------- sanity: QUBO ground state vs exact enumeration
print("== sanity checks ==")
df = rp.build_windows(rp.find_root(DATA)); df = rp.assign_splits(df); df, ev = rp.add_lagged(df)
P = rp.train_predictors(ev)
scen = {s: rp.build_scenario(ev, rp.SCEN_SPLIT[s], rp.SCEN_SEED[s]) for s in rp.SCEN_SPLIT}
ok_gs, rows = 0, []
for tpl in rp.MISSIONS:
    mi = rp.build_mission(tpl, scen[tpl[1]], ev)
    part = ev[ev.split == mi["split"]]
    pred = pd.Series(rp.predict(P, part, "gbr", 11), index=part.index)
    c_pred = np.array([pred.loc[ed["rows"]].sum() for ed in scen[mi["scen"]]])
    const, a, Q = rp.build_qubo(mi, c_pred)
    E = rp.enum_energy(const, a, Q)
    gs = int(np.argmin(E))
    best_struct = int(np.where(mi["struct_ok"])[0][np.argmin((rp.BITS @ c_pred)[mi["struct_ok"]])])
    rows.append(dict(mission=mi["id"], ground_state_is_valid_route=bool(mi["struct_ok"][gs]), ground_state_equals_min_cost_valid_route=gs == best_struct,
                     n_valid_routes=mi["n_struct_valid"], n_ref_feasible=mi["n_ref_feasible"]))
SC = pd.DataFrame(rows); SC.to_csv(OUT / "sanity_qubo_ground_state.csv", index=False)
print(SC.to_string(index=False))
key["qubo_ground_state_ok"] = int(SC.ground_state_equals_min_cost_valid_route.sum()); key["n_missions_all"] = len(SC)

# ---------------------------------------------------------------- predictor tables
pm = PM.groupby(["split", "method"]).agg(MAE=("MAE", "mean"), MAE_sd=("MAE", "std"), RMSE=("RMSE", "mean"), RMSE_sd=("RMSE", "std"),
                                         R2=("R2", "mean"), n=("n", "first")).reset_index()
pm.to_csv(OUT / "predictor_summary.csv", index=False)
print(pm.round(4).to_string(index=False))
ptt = PT[PT.split == "test"].groupby(["method", "terrain"]).agg(MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), n=("n", "first")).reset_index()
ptt.to_csv(OUT / "predictor_by_terrain_summary.csv", index=False)

# ---------------------------------------------------------------- routing tables (TEST missions = official evaluation)
T = R[R.split == "test"].copy()
T["gap_pct"] = 100 * (T.C_route - T.C_opt) / T.C_opt
ref = T[T.method == "distance_exact"][["mission", "seed", "C_route", "valid_ref"]].rename(columns={"C_route": "C_dist", "valid_ref": "valid_dist"})
T = T.merge(ref, on=["mission", "seed"])
T["savings_vs_dist_pct"] = np.where(T.valid_ref & T.valid_dist & (T.C_dist > 0), 100 * (T.C_dist - T.C_route) / T.C_dist, np.nan)
ctl = T[T.method == "predictor_exact"][["mission", "seed", "C_route", "valid_ref"]].rename(columns={"C_route": "C_ctl", "valid_ref": "valid_ctl"})
T = T.merge(ctl, on=["mission", "seed"])
T["savings_vs_ctl_pct"] = np.where(T.valid_ref & T.valid_ctl & (T.C_ctl > 0), 100 * (T.C_ctl - T.C_route) / T.C_ctl, np.nan)
T.to_csv(OUT / "results_test_with_savings.csv", index=False)

per_seed = T.groupby(["method", "seed"]).agg(valid=("valid_ref", "sum"), M=("mission", "count"), valid_pred=("valid_pred", "sum"),
                                              R=("r", lambda x: 100 * x.mean()), mean_C=("C_route", "mean"),
                                              mean_dist=("dist", "mean"), mean_dur=("dur", "mean"),
                                              sav_dist=("savings_vs_dist_pct", "mean"), sav_ctl=("savings_vs_ctl_pct", "mean"),
                                              t_plan=("t_plan", "mean")).reset_index()
per_seed.to_csv(OUT / "summary_per_seed.csv", index=False)
summ = per_seed.groupby("method").agg(**{f"{c}_{s}": (c, f) for c in ["valid", "valid_pred", "R", "mean_C", "mean_dist", "mean_dur", "sav_dist", "sav_ctl", "t_plan"]
                                          for s, f in (("mean", "mean"), ("sd", "std"))}).reset_index()
summ.to_csv(OUT / "summary_methods.csv", index=False)
print(summ.round(3).T.to_string())
key["summary"] = summ.set_index("method").to_dict("index")
key["per_seed"] = per_seed.to_dict("records")

# violation types (reference feasibility) and shot-level violation breakdown for QAOA
viol = T[T.violation != "none"].groupby(["method", "violation"]).size().reset_index(name="count")
viol.to_csv(OUT / "violations_reference.csv", index=False); key["violations"] = viol.to_dict("records")
q = R[(R.method == "qaoa")]
sv = {}
for s in q.shot_violations.dropna():
    for k, v in json.loads(s).items():
        sv[k] = sv.get(k, 0) + v
tot = sum(sv.values()); key["qaoa_shot_violation_share"] = {k: v / tot for k, v in sv.items()}
qs = q[q.split == "test"]; us = R[(R.method == "uniform_sampling") & (R.split == "test")]
key["qaoa_valid_mass_mean"] = float(qs.frac_valid_pred.mean()); key["uniform_valid_mass_mean"] = float(us.frac_valid_pred.mean())
key["qaoa_struct_mass_mean"] = float(qs.frac_struct_valid.mean()); key["uniform_struct_mass_mean"] = float(us.frac_struct_valid.mean())
key["qaoa_valid_mass_ratio"] = key["qaoa_valid_mass_mean"] / max(key["uniform_valid_mass_mean"], 1e-9)
key["qaoa_nfev"] = float(qs.nfev.mean()); key["qaoa_depth"] = int(qs.depth.iloc[0]); key["qaoa_rzz"] = int(qs.n_rzz.iloc[0])
key["qaoa_t_plan_mean"] = float(qs.t_plan.mean()); key["qaoa_t_opt_mean"] = float(qs.t_optimize.mean())
# did QAOA output equal the classical control's route? (matched on route)
mm = T[T.method.isin(["qaoa", "predictor_exact"])].pivot_table(index=["mission", "seed"], columns="method", values="C_route")
key["qaoa_equals_control_cases"] = int(np.isclose(mm["qaoa"], mm["predictor_exact"]).sum()); key["qaoa_cases"] = int(len(mm))
cfg = json.load(open(OUT / "config.json")); log = json.load(open(OUT / "run_log.json"))
key["cfg"] = cfg; key["run_log"] = log

# ---------------------------------------------------------------- figures
# F1: terrain effort distribution (train windows)
fig, ax = plt.subplots(figsize=(5.2, 2.8))
tr = ev[ev.split == "train"]
order = sorted(TERRAINS := rp.TERRAINS, key=lambda t: tr[tr.terrain == t].effort_mean.median())
bp = ax.boxplot([tr[tr.terrain == t].effort_mean for t in order], tick_labels=order, patch_artist=True, showfliers=False)
for b, t in zip(bp["boxes"], order): b.set_facecolor(TCOL[t]); b.set_alpha(0.75)
for m in bp["medians"]: m.set_color("black")
ax.set_ylabel("Effort proxy per 5 s window\n(|I|·|v| summed over wheels, proxy units)"); ax.set_title("Training windows: cost proxy by terrain", loc="left")
fig.tight_layout(); fig.savefig(FIG / "f1_terrain_effort.png"); plt.close(fig)

# F2: predicted vs reference + MAE by terrain
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.2))
tp = TP[TP.seed == 11]
for t in rp.TERRAINS:
    d = tp[tp.terrain == t]; a1.scatter(d.ref, d.pred, s=6, alpha=0.45, color=TCOL[t], label=t, linewidths=0)
lim = max(tp.ref.max(), tp.pred.max()) * 1.02
a1.plot([0, lim], [0, lim], color="black", lw=0.8, ls="--"); a1.set_xlim(0, lim); a1.set_ylim(0, lim)
a1.set_xlabel("Reference cost (proxy units / 5 s window)"); a1.set_ylabel("Predicted cost"); a1.set_title("Test windows, GBR (seed 11)", loc="left"); a1.legend(markerscale=2, fontsize=7, frameon=False)
w = 0.26
for i, (meth, nm, c) in enumerate([("mean", "Train-mean baseline", "#8c8c8c"), ("ridge", "Ridge", "#e8a33d"), ("gbr", "Gradient boosting", "#1b6ca8")]):
    v = [ptt[(ptt.method == meth) & (ptt.terrain == t)].MAE.iloc[0] for t in rp.TERRAINS]
    a2.bar(np.arange(5) + (i - 1) * w, v, w, label=nm, color=c)
a2.set_xticks(range(5)); a2.set_xticklabels([t.replace("_", "\n") for t in rp.TERRAINS], fontsize=7); a2.set_ylabel("Test MAE (proxy units)"); a2.set_title("Error by terrain", loc="left"); a2.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "f2_predictor.png"); plt.close(fig)

# F3: worked example route graph + F4 QAOA distribution/convergence
we = json.load(open(OUT / "worked_example.json"))
pos = {0: (0, 0), 1: (1.4, 1.0), 2: (1.4, -1.0), 3: (2.8, 0.0), 4: (4.2, 0)}
pos = {0: (0.0, 0.0), 1: (1.5, 1.1), 2: (1.5, -1.1), 3: (3.0, 0.0), 4: (4.5, 0.0)}
mi = we["mission"]; chosen, opt = we["chosen"], we["c_opt_route"]
def route_edges(path): return set(zip(path[:-1], path[1:])) if path else set()
fig, ax = plt.subplots(figsize=(6.4, 3.6)); ax.set_axis_off(); ax.set_xlim(-0.5, 5.0); ax.set_ylim(-1.8, 1.8); ax.grid(False)
for ed in we["edges"]:
    u, v = eval(ed["edge"]); (x0, y0), (x1, y1) = pos[u], pos[v]
    on = (u, v) in route_edges(chosen); blk = rp.EIDX[(u, v)] in mi["blocked"]
    ar = FancyArrowPatch((x0, y0), (x1, y1), connectionstyle="arc3,rad=0.18", arrowstyle="-|>", mutation_scale=11, shrinkA=14, shrinkB=14,
                         color="#d1495b" if on else ("#bbbbbb" if not blk else "#222222"), lw=2.6 if on else 0.9, ls=(0, (3, 2)) if blk else "-", zorder=2 if on else 1)
    ax.add_patch(ar)
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2; dx, dy = x1 - x0, y1 - y0; n = np.hypot(dx, dy)
    ax.text(mx - 0.18 * dy / n * 0.9 * n / 2 * 0.55, my + 0.18 * dx / n * 0.9 * n / 2 * 0.55, f"{ed['pred']:.1f}", fontsize=6.2, color="#d1495b" if on else "#777777", ha="center", va="center")
for n_, (x, y) in pos.items():
    role = "start" if n_ == mi["start"] else "goal" if n_ == mi["dest"] else "waypoint" if n_ == mi["wp"] else ""
    ax.add_patch(plt.Circle((x, y), 0.2, fc="white", ec="#222222", lw=1.4, zorder=3)); ax.text(x, y, str(n_), ha="center", va="center", fontsize=10, weight="bold", zorder=4)
    if role: ax.text(x, y + 0.36, role, ha="center", fontsize=7, color="#1b6ca8")
ax.set_title(f"Mission {mi['id']} (validation): QAOA route {'→'.join(map(str, chosen))}; edge labels = predicted cost", loc="left", fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "f3_route_graph.png"); plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.0))
a1.plot(we["trace"], color="#d1495b", lw=1.2); a1.set_xlabel("Circuit evaluations (best COBYLA start)"); a1.set_ylabel("⟨H⟩ (penalised cost)"); a1.set_title("Mission V1: angle optimisation", loc="left")
d = pd.concat([qs.assign(g="QAOA p=3"), us.assign(g="Uniform p=0")])
for i, (g, c) in enumerate([("Uniform p=0", COL["uniform_sampling"]), ("QAOA p=3", COL["qaoa"])]):
    vals = 100 * d[d.g == g].frac_valid_pred.to_numpy()
    a2.scatter(np.full(len(vals), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(vals)), vals, s=14, color=c, alpha=0.75)
    a2.hlines(vals.mean(), i - 0.3, i + 0.3, color="black", lw=1.5)
a2.set_xticks([0, 1]); a2.set_xticklabels(["Uniform p=0", "QAOA p=3"]); a2.set_ylabel("% of 2048 shots that are\nfully valid routes (predicted costs)"); a2.set_title("Probability mass on valid routes", loc="left")
fig.tight_layout(); fig.savefig(FIG / "f4_qaoa.png"); plt.close(fig)

# F5: per-mission route reference cost, test missions, mean over seeds
mean_c = T.groupby(["mission", "method"]).C_route.mean().unstack()
opt = T.groupby("mission").C_opt.first()
fig, ax = plt.subplots(figsize=(8.2, 3.2))
ms = sorted(opt.index); w = 0.2
for i, m_ in enumerate(["distance_exact", "predictor_exact", "qaoa", "uniform_sampling"]):
    ax.bar(np.arange(len(ms)) + (i - 1.5) * w, [mean_c.loc[m, m_] if m in mean_c.index else np.nan for m in ms], w, color=COL[m_], label=LAB[m_])
ax.scatter(np.arange(len(ms)), [opt[m] for m in ms], marker="_", s=420, color="black", zorder=5, label="Reference optimum C_opt")
ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms); ax.set_ylabel("Reference route cost (proxy units)\nmean over seeds; NaN seeds ignored"); ax.legend(fontsize=6.5, frameon=False, ncol=2)
ax.set_title("Test missions: cost of the returned route evaluated with reference costs", loc="left")
fig.tight_layout(); fig.savefig(FIG / "f5_missions.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.4, 2.8))
for i, m_ in enumerate(["distance_exact", "predictor_exact", "qaoa", "uniform_sampling"]):
    s_ = per_seed[per_seed.method == m_].R
    ax.bar(i, s_.mean(), color=COL[m_], yerr=s_.std() if s_.std() > 0 else None, capsize=3)
    ax.scatter(np.full(len(s_), i), s_, color="black", s=8, zorder=4)
ax.set_xticks(range(4)); ax.set_xticklabels(["Distance\n+exact", "Predictor\n+exact", "Predictor\n+QAOA", "Uniform\nsampling"], fontsize=7.5)
ax.set_ylabel("R score (%)"); ax.set_ylim(0, 105); ax.set_title("Mean R over 12 test missions (dots = seeds 11/23/37)", loc="left", fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "f6_R.png"); plt.close(fig)

json.dump(key, open(OUT / "key_numbers.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("figures + key_numbers.json written")
