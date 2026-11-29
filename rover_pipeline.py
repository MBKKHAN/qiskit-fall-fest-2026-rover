#!/usr/bin/env python3
"""
Qiskit Fall Fest 2026 - Challenge 1 (Rover Energy): complete learning-to-planning pipeline.

    BorealTC CSVs -> 5 s windows -> prior-sensing cost predictor (+ baselines)
                  -> edge costs on constructed mission graphs
                  -> QUBO -> Ising -> Qiskit QAOA circuit (Aer simulator) -> decoded route
                  -> comparison with distance-based and exact classical planners

Run:   python rover_pipeline.py --data data/borealtc/borealtc --out results
All stochastic parts use seeds 11, 23, 37.  Nothing is tuned on the test split.
"""
import argparse, hashlib, json, platform, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy, sklearn, qiskit, qiskit_aer
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator

# ----------------------------------------------------------------------------------------
# 0. FROZEN CONFIGURATION (written to results/config.json before any test evaluation)
# ----------------------------------------------------------------------------------------
CFG = dict(
    win=500, step=250, lag_windows=2,          # 5 s windows @100 Hz, 2.5 s step, predictor sees window k-2
    seeds=[11, 23, 37],
    split_seed=2026, val_frac=0.15, test_frac=0.15,
    gbr_grid=[dict(n_estimators=100, max_depth=2), dict(n_estimators=200, max_depth=2),
              dict(n_estimators=100, max_depth=3), dict(n_estimators=200, max_depth=3)],
    gbr_lr=0.05, gbr_subsample=0.8, ridge_alphas=[0.1, 1.0, 10.0, 100.0],
    p_layers=3, shots=2048, starts=4, maxiter=100, rhobeg=0.3,
    lam_flow=4.0, lam_wp=4.0, lam_blk=4.0,       # penalty weights on cost-normalised Hamiltonian
    allowance_factor=2.0, reserve_frac=0.10, time_factor=1.20,
    window_seconds=5.0,
)
FEATS = ["effort_mean", "effort_std", "ax_std", "ay_std", "az_std", "wz_std",
         "cur_abs_mean", "vel_abs_mean", "effort_per_vel"]
IMU_FEATS = ["ax_std", "ay_std", "az_std", "wz_std"]
EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 1), (2, 3), (2, 4), (3, 1), (3, 2), (3, 4), (0, 3)]
NE, NN, DIM = len(EDGES), 5, 1 << len(EDGES)
EIDX = {e: i for i, e in enumerate(EDGES)}
TERRAINS = ["ASPHALT", "FLOORING", "ICE", "SANDY_LOAM", "SNOW"]
COLS = ["wx", "wy", "wz", "ax", "ay", "az", "curL", "curR", "velL", "velR"]

# Mission templates: (id, scenario, start, dest, kind).  kind in {plain, wp, blk, wp+blk}.
# Constraint construction RULE (planner-independent, uses reference costs only, like an organiser would):
#   waypoint = the lowest-numbered intermediate node NOT on the unconstrained reference-optimal route;
#   blocked edge = the first edge of the unconstrained reference-optimal route.   -> constraints always bind.
MISSIONS = [
    ("T01", "S0", 0, 4, "plain"), ("T02", "S0", 0, 4, "wp"), ("T03", "S0", 0, 4, "blk"), ("T04", "S0", 0, 4, "wp+blk"),
    ("T05", "S1", 0, 4, "wp"), ("T06", "S1", 0, 3, "blk"), ("T07", "S1", 1, 4, "wp"), ("T08", "S1", 0, 4, "wp+blk"),
    ("T09", "S2", 0, 4, "blk"), ("T10", "S2", 2, 4, "blk"), ("T11", "S2", 0, 3, "wp"), ("T12", "S2", 0, 4, "plain"),
    ("V1", "SV", 0, 4, "wp"), ("V2", "SV", 0, 4, "blk"), ("V3", "SV", 0, 3, "wp+blk"),
]
SCEN_SEED = {"S0": 101, "S1": 102, "S2": 103, "SV": 7}
SCEN_SPLIT = {"S0": "test", "S1": "test", "S2": "test", "SV": "val"}

BITS = ((np.arange(DIM)[:, None] >> np.arange(NE)) & 1).astype(np.float64)   # state -> x vector (qubit e = bit e)


# ----------------------------------------------------------------------------------------
# 1. DATA: windows and features (same construction as notebook 01, plus odometric distance)
# ----------------------------------------------------------------------------------------
def find_root(path):
    p = Path(path)
    if (p / "ASPHALT").exists():
        return p
    for c in [p / "borealtc", p / "data" / "borealtc", p / "data" / "borealtc" / "borealtc"]:
        if (c / "ASPHALT").exists():
            return c
    raise FileNotFoundError(f"BorealTC terrain folders not found under {path}")


def build_windows(root):
    recs = []
    for tdir in sorted(d for d in root.iterdir() if d.is_dir() and d.name.upper() != "MIXED"):
        imus, pros = sorted(tdir.glob("imu_*.csv")), sorted(tdir.glob("pro_*.csv"))
        for ridx, (ip, pp) in enumerate(zip(imus, pros)):
            assert ip.stem.split("_")[1] == pp.stem.split("_")[1], (ip, pp)
            di, dp = pd.read_csv(ip).set_index("time"), pd.read_csv(pp).set_index("time")
            di.index, dp.index = pd.to_timedelta(di.index, unit="s"), pd.to_timedelta(dp.index, unit="s")
            grid = pd.timedelta_range(min(di.index.min(), dp.index.min()), max(di.index.max(), dp.index.max()), freq="10ms")
            f = pd.concat([di.reindex(grid).ffill(), dp.reindex(grid).ffill()], axis=1)[COLS].bfill().ffill()
            eff = (f["curL"].abs() * f["velL"].abs() + f["curR"].abs() * f["velR"].abs()).to_numpy()
            speed = ((f["velL"].abs() + f["velR"].abs()) / 2).to_numpy()
            for k, s in enumerate(range(0, len(f) - CFG["win"] + 1, CFG["step"])):
                w, e = f.iloc[s:s + CFG["win"]], eff[s:s + CFG["win"]]
                recs.append(dict(
                    terrain=tdir.name, run_id=f"{tdir.name}_{ridx}", k=k, effort_mean=e.mean(), effort_std=e.std(ddof=1),
                    ax_std=w["ax"].std(), ay_std=w["ay"].std(), az_std=w["az"].std(), wz_std=w["wz"].std(),
                    cur_abs_mean=(w["curL"].abs() + w["curR"].abs()).mean(),
                    vel_abs_mean=(w["velL"].abs() + w["velR"].abs()).mean(),
                    dist_m=speed[s:s + CFG["win"]].mean() * CFG["window_seconds"]))
    df = pd.DataFrame(recs)
    df["effort_per_vel"] = df["effort_mean"] / (df["vel_abs_mean"].abs() + 1e-6)
    return df


def assign_splits(df):
    """Recording-level split, stratified by terrain: whole runs go to exactly one of train/val/test."""
    rng = np.random.default_rng(CFG["split_seed"])
    mapping = {}
    for terr, g in df.groupby("terrain"):
        runs = sorted(g["run_id"].unique())
        rng.shuffle(runs)
        n = len(runs)
        n_te, n_va = max(1, round(CFG["test_frac"] * n)), max(1, round(CFG["val_frac"] * n))
        for i, r in enumerate(runs):
            mapping[r] = "test" if i < n_te else "val" if i < n_te + n_va else "train"
    df["split"] = df["run_id"].map(mapping)
    return df


def add_lagged(df):
    """Prior-sensing inputs: features of the NON-overlapping window that ended when the target window starts."""
    df = df.sort_values(["run_id", "k"]).reset_index(drop=True)
    for c in FEATS:
        df["prev_" + c] = df.groupby("run_id")[c].shift(CFG["lag_windows"])
    ev = df.dropna(subset=["prev_" + FEATS[0]]).reset_index(drop=True)
    return df, ev


# ----------------------------------------------------------------------------------------
# 2. PREDICTOR
# ----------------------------------------------------------------------------------------
def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=r2_score(y, p))


def train_predictors(ev):
    PREV = ["prev_" + c for c in FEATS]
    PREV_IMU = ["prev_" + c for c in IMU_FEATS]
    tr, va, te = (ev[ev.split == s] for s in ("train", "val", "test"))
    ytr, yva = tr["effort_mean"].to_numpy(), va["effort_mean"].to_numpy()
    out = dict(PREV=PREV, models={}, timing={}, val_table=[])
    # --- configuration selection on VALIDATION only
    best_r = min(CFG["ridge_alphas"], key=lambda a: mean_absolute_error(
        yva, make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(tr[PREV], ytr).predict(va[PREV])))
    best_g, best_v = None, 1e9
    for g in CFG["gbr_grid"]:
        v = np.mean([mean_absolute_error(yva, GradientBoostingRegressor(
            learning_rate=CFG["gbr_lr"], subsample=CFG["gbr_subsample"], random_state=s, **g).fit(tr[PREV], ytr).predict(va[PREV]))
            for s in CFG["seeds"]])
        out["val_table"].append(dict(config=json.dumps(g), val_MAE_mean_over_seeds=v))
        if v < best_v:
            best_g, best_v = g, v
    out["best_gbr"], out["best_ridge_alpha"] = best_g, best_r
    # --- final fits (train split only)
    out["mean_value"] = float(ytr.mean())
    t0 = time.perf_counter()
    out["ridge"] = make_pipeline(StandardScaler(), Ridge(alpha=best_r)).fit(tr[PREV], ytr)
    out["timing"]["ridge_fit_s"] = time.perf_counter() - t0
    out["ridge_imu"] = make_pipeline(StandardScaler(), Ridge(alpha=best_r)).fit(tr[PREV_IMU], ytr)
    out["gbr"], out["gbr_imu"] = {}, {}
    out["timing"]["gbr_fit_s"] = {}
    for s in CFG["seeds"]:
        t0 = time.perf_counter()
        out["gbr"][s] = make_pipeline(StandardScaler(), GradientBoostingRegressor(
            learning_rate=CFG["gbr_lr"], subsample=CFG["gbr_subsample"], random_state=s, **best_g)).fit(tr[PREV], ytr)
        out["timing"]["gbr_fit_s"][s] = time.perf_counter() - t0
        out["gbr_imu"][s] = make_pipeline(StandardScaler(), GradientBoostingRegressor(
            learning_rate=CFG["gbr_lr"], subsample=CFG["gbr_subsample"], random_state=s, **best_g)).fit(tr[PREV_IMU], ytr)
    out["PREV_IMU"] = PREV_IMU
    return out


def predict(P, ev_part, method, seed):
    if method == "mean":
        return np.full(len(ev_part), P["mean_value"])
    if method == "ridge":
        return P["ridge"].predict(ev_part[P["PREV"]])
    if method == "gbr_imu":
        return np.clip(P["gbr_imu"][seed].predict(ev_part[P["PREV_IMU"]]), 0.01, None)
    return np.clip(P["gbr"][seed].predict(ev_part[P["PREV"]]), 0.01, None)    # nonnegative cost


# ----------------------------------------------------------------------------------------
# 3. SCENARIOS (constructed graphs whose edges are made of real BorealTC windows) AND MISSIONS
# ----------------------------------------------------------------------------------------
def build_scenario(ev, split, scen_seed):
    pool = ev[ev.split == split]
    rng = np.random.default_rng(scen_seed)
    edges = []
    for e in range(NE):
        terr = TERRAINS[rng.integers(len(TERRAINS))]
        m = int(rng.integers(1, 4))                         # edge = m consecutive-length 5 s segments
        cand = pool.index[pool.terrain == terr].to_numpy()
        idx = rng.choice(cand, size=m, replace=False)
        edges.append(dict(edge=EDGES[e], terrain=terr, n_seg=m, rows=idx.tolist()))
    return edges


def decode_state(s, mi):
    """bitstring (int) -> (node path | None, reason).  Reason in {ok, empty, blocked_edge, flow, cycle, extra_edges, waypoint}."""
    sel = [e for e in range(NE) if (s >> e) & 1]
    if not sel:
        return None, "empty"
    if any(e in mi["blocked"] for e in sel):
        return None, "blocked_edge"
    out = {}
    for e in sel:
        out.setdefault(EDGES[e][0], []).append(e)
    u, path, used, seen = mi["start"], [mi["start"]], 0, {mi["start"]}
    while u != mi["dest"]:
        if len(out.get(u, [])) != 1:
            return None, "flow"
        e = out[u][0]; used += 1; u = EDGES[e][1]
        if u in seen:
            return None, "cycle"
        seen.add(u); path.append(u)
    if used != len(sel):
        return None, "extra_edges"
    if mi["wp"] is not None and mi["wp"] not in path:
        return None, "waypoint"
    return path, "ok"


def build_mission(tpl, edges, ev):
    mid, scen, s0, t0, kind = tpl
    mi = dict(id=mid, scen=scen, split=SCEN_SPLIT[scen], start=s0, dest=t0, wp=None, blocked=[], kind=kind)
    mi["ref_cost"] = np.array([ev.loc[ed["rows"], "effort_mean"].sum() for ed in edges])
    mi["dist"] = np.array([ev.loc[ed["rows"], "dist_m"].sum() for ed in edges])
    mi["dur"] = np.array([ed["n_seg"] * CFG["window_seconds"] for ed in edges])
    cs = BITS @ mi["ref_cost"]
    # --- unconstrained reference optimum, used only to place binding constraints
    dec0 = [decode_state(s, mi) for s in range(DIM)]
    ok0 = np.array([d[0] is not None for d in dec0])
    s0_opt = np.where(ok0)[0][np.argmin(cs[ok0])]
    path0 = dec0[s0_opt][0]
    first_edge = EIDX[(path0[0], path0[1])]
    inter = [n for n in range(NN) if n not in (s0, t0) and n not in path0]
    if "blk" in kind:
        mi["blocked"] = [first_edge]
    if "wp" in kind:
        for cand in inter:
            mi["wp"] = cand
            if any(decode_state(s, mi)[0] is not None for s in range(DIM)):
                break
        assert mi["wp"] is not None, f"no reachable waypoint for {mid}"
    dec = [decode_state(s, mi) for s in range(DIM)]
    mi["dec"] = dec
    mi["struct_ok"] = np.array([d[0] is not None for d in dec])
    assert mi["struct_ok"].any(), f"mission {mid} has no structurally valid route"
    ok = np.where(mi["struct_ok"])[0]
    s_min = ok[np.argmin(cs[ok])]
    c_min = cs[s_min]
    mi["allowance"] = CFG["allowance_factor"] * c_min
    mi["usable"] = mi["allowance"] * (1 - CFG["reserve_frac"])
    mi["time_limit"] = CFG["time_factor"] * float(BITS[s_min] @ mi["dur"])
    mi["n_struct_valid"] = int(mi["struct_ok"].sum())
    feas = mi["struct_ok"] & (cs <= mi["usable"]) & (BITS @ mi["dur"] <= mi["time_limit"])
    mi["n_ref_feasible"] = int(feas.sum())
    s_opt = np.where(feas)[0][np.argmin(cs[feas])]
    mi["opt_state"], mi["C_opt"] = int(s_opt), float(cs[s_opt])
    return mi


def constrained_best(mi, cost_vec):
    """Exact classical optimisation over all structurally valid routes under the planner's own cost vector."""
    cs, ds = BITS @ cost_vec, BITS @ mi["dur"]
    feas = mi["struct_ok"] & (cs <= mi["usable"]) & (ds <= mi["time_limit"])
    if not feas.any():
        return None
    idx = np.where(feas)[0]
    return int(idx[np.argmin(cs[idx])])


def evaluate_route(mi, s):
    """Score a returned route against REFERENCE costs. s=None -> missing route."""
    if s is None:
        return dict(valid_ref=False, violation="no_route", C_route=np.nan, dist=np.nan, dur=np.nan, nodes="")
    path, reason = mi["dec"][s]
    c, d, t = float(BITS[s] @ mi["ref_cost"]), float(BITS[s] @ mi["dist"]), float(BITS[s] @ mi["dur"])
    viol = reason
    if reason == "ok":
        viol = "budget_ref" if c > mi["usable"] + 1e-9 else "time_ref" if t > mi["time_limit"] + 1e-9 else "none"
    return dict(valid_ref=(viol == "none"), violation=viol, C_route=c, dist=d, dur=t,
                nodes="-".join(map(str, path)) if path else "")


# ----------------------------------------------------------------------------------------
# 4. QUBO -> ISING -> QISKIT QAOA
# ----------------------------------------------------------------------------------------
def build_qubo(mi, c_hat):
    """H(x) = sum_e c'_e x_e + lam_flow*sum_v (Bx-t)_v^2 + lam_wp*(out_w(x)-1)^2 + lam_blk*sum_{e blocked} x_e
    returned as (const, a[NE], Q[NE,NE] strict upper)  with  H = const + a.x + sum_{i<j} Q_ij x_i x_j  (x_i^2 = x_i)."""
    a, Q, const = np.zeros(NE), np.zeros((NE, NE)), 0.0
    a += c_hat / c_hat.mean()                                   # normalised effort term (mean edge cost = 1)
    Bm, tgt = np.zeros((NN, NE)), np.zeros(NN)
    for i, (u, v) in enumerate(EDGES):
        Bm[u, i] += 1; Bm[v, i] -= 1
    tgt[mi["start"]] += 1; tgt[mi["dest"]] -= 1
    for v in range(NN):                                          # flow conservation (squared residual per node)
        b = Bm[v]
        a += CFG["lam_flow"] * (b ** 2 - 2 * tgt[v] * b)
        const += CFG["lam_flow"] * tgt[v] ** 2
        Q += CFG["lam_flow"] * 2 * np.triu(np.outer(b, b), 1)
    if mi["wp"] is not None:                                     # waypoint visited <=> its out-flow is 1
        r = np.array([1.0 if EDGES[i][0] == mi["wp"] else 0.0 for i in range(NE)])
        a += CFG["lam_wp"] * (r ** 2 - 2 * r)
        const += CFG["lam_wp"]
        Q += CFG["lam_wp"] * 2 * np.triu(np.outer(r, r), 1)
    for e in mi["blocked"]:
        a[e] += CFG["lam_blk"]
    return const, a, Q


def qubo_to_ising(const, a, Q):
    """x_i=(1-Z_i)/2.  Returns SparsePauliOp (without the constant) and the constant offset."""
    z = -a / 2 - (Q.sum(axis=1) + Q.sum(axis=0)) / 4
    off = const + a.sum() / 2 + Q.sum() / 4
    terms = [("Z", [i], z[i]) for i in range(NE) if abs(z[i]) > 1e-12]
    terms += [("ZZ", [i, j], Q[i, j] / 4) for i in range(NE) for j in range(i + 1, NE) if abs(Q[i, j]) > 1e-12]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=NE), off


def enum_energy(const, a, Q):
    return const + BITS @ a + np.einsum("si,ij,sj->s", BITS, Q, BITS)


def qaoa_circuit(H, p, measure=False):
    g, b = ParameterVector("gamma", p), ParameterVector("beta", p)
    qc = QuantumCircuit(NE)
    qc.h(range(NE))                                               # |+>^n : uniform superposition of all 4096 routes
    for l in range(p):
        for pauli, coeff in zip(H.paulis, H.coeffs.real):         # cost layer exp(-i gamma H_C)
            idx = [i for i, ch in enumerate(pauli.to_label()[::-1]) if ch == "Z"]
            if len(idx) == 1:
                qc.rz(2 * g[l] * coeff, idx[0])
            else:
                qc.rzz(2 * g[l] * coeff, idx[0], idx[1])
        for q in range(NE):                                       # mixer layer exp(-i beta sum X)
            qc.rx(2 * b[l], q)
    if measure:
        qc.measure_all()
    return qc, list(g), list(b)


_SIM = AerSimulator(method="statevector")


def qaoa_plan(mi, c_hat, seed, keep_trace=False):
    t_all = time.perf_counter()
    t0 = time.perf_counter()
    const, a, Q = build_qubo(mi, c_hat)
    H, off = qubo_to_ising(const, a, Q)
    E = enum_energy(const, a, Q)
    diag = np.real(H.to_matrix(sparse=True).diagonal()) + off
    assert np.allclose(diag, E, atol=1e-8), "Ising Hamiltonian does not reproduce the QUBO energies"
    p = CFG["p_layers"]
    qc, gp, bp = qaoa_circuit(H, p)
    qsv = qc.copy(); qsv.save_statevector()
    tq = transpile(qsv, _SIM, optimization_level=0)
    t_enc = time.perf_counter() - t0

    nfev, hist = [0], []

    def expval(x):
        nfev[0] += 1
        bound = tq.assign_parameters(dict(zip(gp + bp, list(x[:p]) + list(x[p:]))))
        psi = np.asarray(_SIM.run(bound).result().get_statevector())
        val = float(np.dot(np.abs(psi) ** 2, E))
        hist.append(val)
        return val

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    best = None
    for st in range(CFG["starts"]):
        x0 = np.concatenate([rng.uniform(0.05, 0.6, p), rng.uniform(0.1, np.pi / 2, p)])
        start_len = len(hist)
        r = minimize(expval, x0, method="COBYLA", options=dict(maxiter=CFG["maxiter"], rhobeg=CFG["rhobeg"]))
        if best is None or r.fun < best[0]:
            best = (r.fun, r.x, hist[start_len:])
    t_opt = time.perf_counter() - t0

    t0 = time.perf_counter()
    qm, gm, bm = qaoa_circuit(H, p, measure=True)          # same circuit + final measurement of all 12 qubits
    bound = qm.assign_parameters(dict(zip(gm + bm, list(best[1][:p]) + list(best[1][p:]))))
    sampler = AerSimulator(method="automatic")
    counts = sampler.run(transpile(bound, sampler, optimization_level=0), shots=CFG["shots"], seed_simulator=seed).result().get_counts()
    nfev[0] += 1
    t_samp = time.perf_counter() - t0
    out = select_from_counts(mi, counts, c_hat)
    out.update(method="qaoa", seed=seed, t_encode=t_enc, t_optimize=t_opt, t_sample=t_samp,
               t_plan=time.perf_counter() - t_all, nfev=nfev[0], expH=best[0], params=best[1].tolist(),
               qubits=NE, depth=int(tq.depth()), n_rzz=int(dict(tq.count_ops()).get("rzz", 0)), counts=counts)
    if keep_trace:
        out["trace"] = best[2]
        out["qc"] = qc
        out["E"] = E
        psi_c = counts
    return out


def uniform_plan(mi, c_hat, seed):
    """Ablation: same shots + same selection rule, but NO optimisation (p=0, uniform superposition)."""
    t0 = time.perf_counter()
    qc = QuantumCircuit(NE); qc.h(range(NE)); qc.measure_all()
    sim = AerSimulator(method="automatic")
    counts = sim.run(transpile(qc, sim, optimization_level=0), shots=CFG["shots"], seed_simulator=seed).result().get_counts()
    out = select_from_counts(mi, counts, c_hat)
    out.update(method="uniform_sampling", seed=seed, t_plan=time.perf_counter() - t0, nfev=1, qubits=NE, depth=1)
    return out


def select_from_counts(mi, counts, c_hat):
    """Predefined selection rule (fixed before looking at reference costs):
    among measured bitstrings that decode to a valid route AND satisfy budget/time under PREDICTED costs,
    return the one with the lowest predicted cost (ties -> most frequent). No classical repair is used."""
    shots = sum(counts.values())
    viol = {}
    cands = []
    p_cost, p_dur = BITS @ c_hat, BITS @ mi["dur"]
    for bs, n in counts.items():
        s = int(bs, 2)
        path, reason = mi["dec"][s]
        if path is not None:
            if p_cost[s] > mi["usable"] + 1e-9:
                reason = "budget_pred"
            elif p_dur[s] > mi["time_limit"] + 1e-9:
                reason = "time_pred"
            else:
                cands.append((p_cost[s], -n, s))
        viol[reason] = viol.get(reason, 0) + n
    chosen = min(cands)[2] if cands else None
    return dict(state=chosen, frac_struct_valid=sum(n for k, n in viol.items() if k in ("ok", "budget_pred", "time_pred")) / shots,
                frac_valid_pred=viol.get("ok", 0) / shots, viol_counts=viol, n_unique=len(counts))


# ----------------------------------------------------------------------------------------
# 5. EXPERIMENT DRIVER
# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/borealtc/borealtc")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-qaoa", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); (out / "figs").mkdir(parents=True, exist_ok=True)
    T0 = time.perf_counter()

    # ---- data
    t0 = time.perf_counter()
    df = build_windows(find_root(args.data))
    df = assign_splits(df)
    df, ev = add_lagged(df)
    t_data = time.perf_counter() - t0
    df.groupby(["split", "terrain"]).agg(runs=("run_id", "nunique"), windows=("k", "size")).reset_index().to_csv(out / "split_summary.csv", index=False)
    df[["run_id", "terrain", "split"]].drop_duplicates().to_csv(out / "split_assignment.csv", index=False)
    print(f"[data] windows={len(df)} usable (k>=lag)={len(ev)}  {t_data:.1f}s")

    # ---- predictor
    P = train_predictors(ev)
    pd.DataFrame(P["val_table"]).to_csv(out / "gbr_validation_grid.csv", index=False)
    rows, rows_terr, pred_store = [], [], []
    for split in ("val", "test"):
        part = ev[ev.split == split]
        y = part["effort_mean"].to_numpy()
        for method in ("mean", "ridge", "gbr_imu", "gbr"):
            for seed in (CFG["seeds"] if method.startswith("gbr") else [None]):
                pr = predict(P, part, method, seed)
                rows.append(dict(split=split, method=method, seed=seed, n=len(part), **metrics(y, pr)))
                for terr in TERRAINS:
                    mk = (part.terrain == terr).to_numpy()
                    rows_terr.append(dict(split=split, method=method, seed=seed, terrain=terr, n=int(mk.sum()),
                                          MAE=mean_absolute_error(y[mk], pr[mk]), RMSE=float(np.sqrt(mean_squared_error(y[mk], pr[mk])))))
                if method == "gbr" and split == "test":
                    pred_store.append(pd.DataFrame(dict(run_id=part.run_id, k=part.k, terrain=part.terrain, seed=seed, ref=y, pred=pr)))
    pm = pd.DataFrame(rows); pm.to_csv(out / "predictor_metrics.csv", index=False)
    pd.DataFrame(rows_terr).to_csv(out / "predictor_by_terrain.csv", index=False)
    pd.concat(pred_store).to_csv(out / "test_predictions.csv", index=False)
    print(pm.groupby(["split", "method"])[["MAE", "RMSE", "R2"]].mean().round(4))

    # ---- scenarios & missions
    scen = {s: build_scenario(ev, SCEN_SPLIT[s], SCEN_SEED[s]) for s in SCEN_SPLIT}
    missions = [build_mission(t, scen[t[1]], ev) for t in MISSIONS]
    mrows = [dict(mission=m["id"], scenario=m["scen"], split=m["split"], kind=m["kind"], start=m["start"], dest=m["dest"], waypoint=m["wp"],
                  blocked=";".join(f"{EDGES[e]}" for e in m["blocked"]), n_struct_valid_routes=m["n_struct_valid"],
                  n_ref_feasible=m["n_ref_feasible"], allowance=m["allowance"], reserve=CFG["reserve_frac"] * m["allowance"],
                  usable_budget=m["usable"], time_limit_s=m["time_limit"], C_opt=m["C_opt"],
                  opt_route="-".join(map(str, m["dec"][m["opt_state"]][0]))) for m in missions]
    pd.DataFrame(mrows).to_csv(out / "missions.csv", index=False)
    edge_rows = [dict(scenario=s, edge=str(ed["edge"]), terrain=ed["terrain"], n_segments=ed["n_seg"],
                      source_rows=";".join(f"{ev.loc[r, 'run_id']}#{ev.loc[r, 'k']}" for r in ed["rows"])) for s, eds in scen.items() for ed in eds]
    pd.DataFrame(edge_rows).to_csv(out / "scenario_edges.csv", index=False)

    # distance-based reference (fitted on TRAIN windows)
    trn = ev[ev.split == "train"]
    k_dist = trn["effort_mean"].mean() / trn["dist_m"].mean()
    print(f"[distance baseline] cost = {k_dist:.4f} * metres")

    json.dump(dict(cfg=CFG, feats=FEATS, edges=EDGES, k_dist=k_dist, best_gbr=P["best_gbr"], best_ridge_alpha=P["best_ridge_alpha"],
                   versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                                 sklearn=sklearn.__version__, qiskit=qiskit.__version__, qiskit_aer=qiskit_aer.__version__),
                   machine=dict(platform=platform.platform(), processor=platform.processor(), cpus=__import__("os").cpu_count()),
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), open(out / "config.json", "w"), indent=2, default=str)

    # ---- planning
    res, routes, extras = [], [], {}
    for seed in CFG["seeds"]:
        part_cache = {sp: ev[ev.split == sp] for sp in ("val", "test")}
        pred_all = {sp: pd.Series(predict(P, part_cache[sp], "gbr", seed), index=part_cache[sp].index) for sp in ("val", "test")}
        for mi in missions:
            edges = scen[mi["scen"]]
            c_pred = np.array([pred_all[mi["split"]].loc[ed["rows"]].sum() for ed in edges])
            c_dist = k_dist * mi["dist"]
            jobs = []
            t0 = time.perf_counter(); s_d = constrained_best(mi, c_dist); t_d = time.perf_counter() - t0
            jobs.append(dict(method="distance_exact", state=s_d, t_plan=t_d, seed=seed))
            t0 = time.perf_counter(); s_c = constrained_best(mi, c_pred); t_c = time.perf_counter() - t0
            jobs.append(dict(method="predictor_exact", state=s_c, t_plan=t_c, seed=seed))
            if not args.skip_qaoa:
                jobs.append(qaoa_plan(mi, c_pred, seed, keep_trace=(mi["id"] == "V1" and seed == CFG["seeds"][0])))
                jobs.append(uniform_plan(mi, c_pred, seed))
            for j in jobs:
                ev_r = evaluate_route(mi, j["state"])
                row = dict(mission=mi["id"], split=mi["split"], seed=seed, method=j["method"], C_opt=mi["C_opt"],
                           usable_budget=mi["usable"], valid_pred=j["state"] is not None,
                           C_pred_route=float(BITS[j["state"]] @ c_pred) if j["state"] is not None else np.nan,
                           r=(mi["C_opt"] / ev_r["C_route"]) if ev_r["valid_ref"] else 0.0, **ev_r)
                for k_ in ("t_plan", "t_encode", "t_optimize", "t_sample", "nfev", "qubits", "depth", "n_rzz", "frac_struct_valid",
                           "frac_valid_pred", "n_unique", "expH"):
                    if k_ in j: row[k_] = j[k_]
                if "viol_counts" in j: row["shot_violations"] = json.dumps(j["viol_counts"])
                res.append(row)
                routes.append(dict(mission_id=mi["id"], method=j["method"], seed=seed, node_sequence=ev_r["nodes"],
                                   edge_prediction_ids=";".join(f"{mi['scen']}:{EDGES[e]}" for e in range(NE) if j["state"] is not None and (j["state"] >> e) & 1)))
                if j["method"] == "qaoa" and "trace" in j:
                    extras = dict(mi=mi, c_pred=c_pred, c_dist=c_dist, job=j, edges=edges)
            print(f"[seed {seed}] {mi['id']:3s} C_opt={mi['C_opt']:.2f} | " + " | ".join(
                f"{r_['method'][:5]}={r_['C_route']:.2f}{'' if r_['valid_ref'] else '!'}" for r_ in res[-len(jobs):]), flush=True)

    R = pd.DataFrame(res); R.to_csv(out / "results_missions.csv", index=False)
    pd.DataFrame(routes).to_csv(out / "routes_submission_template.csv", index=False)

    # ---- worked example artefacts (validation mission V1, seed 11)
    if extras:
        mi, j = extras["mi"], extras["job"]
        top = sorted(j["counts"].items(), key=lambda kv: -kv[1])[:10]
        we = dict(mission={k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in mi.items() if k not in ("dec", "struct_ok")},
                  edges=[dict(edge=str(ed["edge"]), terrain=ed["terrain"], n_seg=ed["n_seg"],
                              prev_features=ev.loc[ed["rows"], P["PREV"]].round(3).to_dict("records"),
                              ref=float(mi["ref_cost"][i]), pred=float(extras["c_pred"][i]), dist=float(mi["dist"][i]),
                              dist_cost=float(extras["c_dist"][i]))
                         for i, ed in enumerate(extras["edges"])],
                  params=j["params"], expH=j["expH"], nfev=j["nfev"], depth=j["depth"], n_rzz=j["n_rzz"],
                  top_bitstrings=[dict(bits=b, count=n, path=mi["dec"][int(b, 2)][0], reason=mi["dec"][int(b, 2)][1],
                                       pred_cost=float(BITS[int(b, 2)] @ extras["c_pred"])) for b, n in top],
                  valid_routes=sorted([dict(bits=b, count=n, path=mi["dec"][int(b, 2)][0], pred_cost=float(BITS[int(b, 2)] @ extras["c_pred"]),
                                            ref_cost=float(BITS[int(b, 2)] @ mi["ref_cost"]), selected=(int(b, 2) == j["state"]))
                                       for b, n in j["counts"].items() if mi["dec"][int(b, 2)][0] is not None], key=lambda d: d["pred_cost"]),
                  viol_counts=j["viol_counts"], n_unique=j["n_unique"],
                  chosen=mi["dec"][j["state"]][0] if j["state"] is not None else None,
                  frac_valid_pred=j["frac_valid_pred"], frac_struct_valid=j["frac_struct_valid"],
                  trace=j["trace"], c_opt_route=mi["dec"][mi["opt_state"]][0])
        json.dump(we, open(out / "worked_example.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        try:
            import matplotlib; matplotlib.use("Agg")
            j["qc"].decompose().draw("mpl", fold=40, scale=0.45, filename=str(out / "figs" / "qaoa_circuit.png"))
        except Exception as ex:
            print("circuit drawing skipped:", ex)
    run_log = dict(total_runtime_s=time.perf_counter() - T0, data_prep_s=t_data, predictor_timing=P["timing"])
    json.dump(run_log, open(out / "run_log.json", "w"), indent=1, default=str)
    print("done in %.1fs" % run_log["total_runtime_s"])


if __name__ == "__main__":
    main()
