#!/usr/bin/env python3
"""
T17: ML models v1 on Part A data (O3).

What is predicted
  The robot's battery power (W) over short 10-second windows, from what the
  robot is doing in that window (activity mix, speed, distance, turning rate,
  what runs on PC2) and the battery state (SoC, voltage, temperature).
  Battery power is NOT a feature (that would be cheating: it is the answer).

  From that one model the two O3 quantities follow:
    E_return    = sum of predicted window energies along the way back
    T_remaining = usable energy / predicted power

Models compared (outline Section 'AI battery-autonomy model'):
  M0  T14 table      mean power per (activity, PC2 load), time-weighted
  M1  GLM            linear model (Gaussian, identity link) on all features
  M2  Random Forest  (Breiman, 2001)
  M3  Gradient-boosted trees (HistGradientBoosting)
  plus two simple rules used today, for E_return only:
  R1  distance-only 0.10 Wh/m (the existing repository rule)

Validation: leave-one-session-out (a whole day is held out, never seen in
training), scored on MAE, RMSE and R².

Three tests
  A. Window power        every 10-s window of the held-out session
  B. E_return            every continuous walk ('bout' >= 30 s) in the held-out
                         session: predicted vs measured energy, in Wh and % SoC
  C. T_remaining         every 20-min stretch of the held-out session: how long
                         the measured energy would last at the predicted power,
                         vs the real 20 min. Baseline: assume the last 10 min's
                         measured power continues ('persistence').

Run with the ML venv (scikit-learn):
    .venv-ml/bin/python t17_ml_models.py
"""

import csv
import json
import os
import time
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from t14_energy_model import SESSIONS, ACTIVITIES, condition_at, open_log, REPO_DATA

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("T17_OUT") or (os.path.join(REPO_DATA, "t17") if os.path.isdir(REPO_DATA)
                                    else os.path.join(HERE, "t17"))
WIN_S = 10.0              # window length (s)
WH_PER_PCT = 9.0          # measured in T14 (8.6-9.2 Wh per 1 % SoC)
BOUT_MIN_S = 30           # shortest walk counted as a 'return trip'
HORIZON_S = 20 * 60       # T_remaining test horizon
HISTORY_S = 10 * 60       # persistence baseline looks back this far
RULE_WH_PER_M = 0.10      # existing distance-only rule
SEED = 0

FEATURES = ["frac_lying", "frac_standing", "frac_turning", "frac_walking",
            "speed_mean", "speed_max", "dist_m", "turn_rate",
            "load_light", "load_stack", "soc", "volt", "temp_max"]
# v2: the battery-state inputs act as 'which day is it' clues with only 7 days
DAY_CLUES = ["soc", "volt", "temp_max"]
FEATURES_NODAY = [f for f in FEATURES if f not in DAY_CLUES]


# ---------------------------------------------------------------- data
def load_rows(name, files, windows):
    rows = []
    for f in files:
        with open_log(f) as fh:
            raw = [r for r in csv.DictReader(fh) if r.get("gap") != "1" and r.get("load_w")]
        for i, r in enumerate(raw):
            t = datetime.fromisoformat(r["time_iso"])
            if i + 1 < len(raw):
                dt = (datetime.fromisoformat(raw[i + 1]["time_iso"]) - t).total_seconds()
                dt = dt if 0 < dt <= 0.5 else 0.1
            else:
                dt = 0.1
            g = r.get("gyro_z")
            rows.append({
                "t": t, "dt": dt, "w": float(r["load_w"]), "act": r["activity"],
                "v": abs(float(r["speed_mps"] or 0)),
                "gyro": abs(float(g)) if g not in (None, "") else 0.0,   # 19 Oct first file: no gyro column
                "soc": (float(r["p1_soc"]) + float(r["p2_soc"])) / 2,
                "volt": (float(r["p1_v"]) + float(r["p2_v"])) / 2,
                "temp": max(float(r["p1_temp_max_c"]), float(r["p2_temp_max_c"])),
                "cond": condition_at(t, windows),
            })
    return rows


def make_windows(rows, session):
    """Cut rows into 10-s windows. A window ends early at a time jump > 1 s
    or a change of PC2 load, so it never mixes two conditions."""
    wins, buf = [], []

    def flush():
        secs = sum(b["dt"] for b in buf)
        if secs < 0.8 * WIN_S or buf[0]["cond"] == "excl":
            return
        if any(b["act"] not in ACTIVITIES for b in buf):
            return
        dt = np.array([b["dt"] for b in buf])
        frac = {a: dt[[b["act"] == a for b in buf]].sum() / secs for a in ACTIVITIES}
        v = np.array([b["v"] for b in buf])
        wins.append({
            "session": session, "t0": buf[0]["t"], "secs": secs,
            "frac_lying": frac["lying"], "frac_standing": frac["standing"],
            "frac_turning": frac["turning"], "frac_walking": frac["walking"],
            "speed_mean": float((v * dt).sum() / secs), "speed_max": float(v.max()),
            "dist_m": float((v * dt).sum() * (1 - frac["lying"])),   # lying shows a frozen ~0.05 m/s
            "turn_rate": float(np.mean([b["gyro"] for b in buf])),
            "load_light": float(buf[0]["cond"] == "light"), "load_stack": float(buf[0]["cond"] == "stack"),
            "soc": buf[0]["soc"], "volt": float(np.mean([b["volt"] for b in buf])),
            "temp_max": max(b["temp"] for b in buf),
            "cond": buf[0]["cond"],
            "power_w": float((np.array([b["w"] for b in buf]) * dt).sum() / secs),
        })

    for r in rows:
        if buf and ((r["t"] - buf[-1]["t"]).total_seconds() > 1.0 or r["cond"] != buf[0]["cond"]
                    or (r["t"] - buf[0]["t"]).total_seconds() >= WIN_S):
            flush(); buf = []
        buf.append(r)
    if buf:
        flush()
    return wins


# ---------------------------------------------------------------- models
class T14Table:
    """M0: mean power per (activity, PC2 load) from the training windows."""
    def fit(self, W):
        self.p = {}
        for c in ("off", "light", "stack"):
            for a in ACTIVITIES:
                num = sum(w["power_w"] * w["secs"] * w[f"frac_{a}"] for w in W if w["cond"] == c)
                den = sum(w["secs"] * w[f"frac_{a}"] for w in W if w["cond"] == c)
                if den > 60:
                    self.p[(a, c)] = num / den
        return self

    def _p(self, a, c):
        if (a, c) in self.p:
            return self.p[(a, c)]
        alt = [v for (aa, _), v in self.p.items() if aa == a]
        return float(np.mean(alt)) if alt else 0.0

    def predict(self, W):
        return np.array([sum(w[f"frac_{a}"] * self._p(a, w["cond"]) for a in ACTIVITIES) for w in W])


def sk_model(kind):
    if kind == "GLM":
        return make_pipeline(StandardScaler(), LinearRegression())
    if kind == "RF":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
    if kind == "GBT":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                             random_state=SEED)


class SK:
    def __init__(self, kind, feats=None):
        self.m = sk_model(kind)
        self.feats = feats or FEATURES

    def fit(self, W):
        self.m.fit(X(W, self.feats), y(W)); return self

    def predict(self, W):
        return self.m.predict(X(W, self.feats))


def is_moving(w):
    return w["frac_walking"] + w["frac_turning"] >= 0.5


class Hybrid:
    """M5 (v2): T14 table when the robot is still, Random Forest (no day
    clues) trained on moving windows only when it moves."""
    def fit(self, W):
        self.table = T14Table().fit(W)
        self.rf = SK("RF", FEATURES_NODAY).fit([w for w in W if is_moving(w)])
        return self

    def predict(self, W):
        p = self.table.predict(W)
        mv = [i for i, w in enumerate(W) if is_moving(w)]
        if mv:
            p[mv] = self.rf.predict([W[i] for i in mv])
        return p


def X(W, feats=FEATURES):
    return np.array([[w[f] for f in feats] for w in W])


def y(W):
    return np.array([w["power_w"] for w in W])


MODELS = {"M0 T14 table": lambda: T14Table(), "M1 GLM (linear)": lambda: SK("GLM"),
          "M2 Random Forest": lambda: SK("RF"), "M3 Gradient boosting": lambda: SK("GBT"),
          "M4 RF, no day clues (v2)": lambda: SK("RF", FEATURES_NODAY),
          "M5 Hybrid table+RF (v2)": lambda: Hybrid()}


# ---------------------------------------------------------------- tests
def bouts(W):
    """Continuous movement in one session: windows with >= 50 % walking/turning,
    back to back (<= 12 s apart). Each bout = one 'return trip'."""
    out, cur = [], []
    for i, w in enumerate(W):
        moving = w["frac_walking"] + w["frac_turning"] >= 0.5
        if moving and cur and (w["t0"] - W[cur[-1]]["t0"]).total_seconds() <= WIN_S + 2:
            cur.append(i)
        else:
            if cur and sum(W[j]["secs"] for j in cur) >= BOUT_MIN_S:
                out.append(cur)
            cur = [i] if moving else []
    if cur and sum(W[j]["secs"] for j in cur) >= BOUT_MIN_S:
        out.append(cur)
    return out


def metrics(true, pred):
    true, pred = np.asarray(true), np.asarray(pred)
    err = pred - true
    ss = ((true - true.mean()) ** 2).sum()
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "r2": float(1 - (err ** 2).sum() / ss) if ss > 0 else None, "bias": float(err.mean()), "n": len(true)}


def main():
    os.makedirs(OUT, exist_ok=True)
    windows = {}
    for name, files, wins in SESSIONS:
        windows[name] = make_windows(load_rows(name, files, wins), name)
    names = list(windows)
    allW = [w for n in names for w in windows[n]]
    print(f"{len(allW)} windows of {WIN_S:.0f} s from {len(names)} sessions")

    pred_win = {m: {} for m in MODELS}           # model -> session -> predictions
    infer_ms = {}
    for test in names:
        train = [w for n in names if n != test for w in windows[n]]
        for m, make in MODELS.items():
            model = make().fit(train)
            pred_win[m][test] = model.predict(windows[test])

    # --- A. window power
    A = {}
    for m in MODELS:
        t = np.concatenate([y(windows[n]) for n in names])
        p = np.concatenate([pred_win[m][n] for n in names])
        mov = np.concatenate([[w["frac_walking"] + w["frac_turning"] >= 0.5 for w in windows[n]] for n in names])
        A[m] = {"all": metrics(t, p), "moving": metrics(t[mov], p[mov]), "still": metrics(t[~mov], p[~mov])}

    # --- B. E_return per bout
    B = {m: {"true": [], "pred": [], "session": [], "secs": [], "dist": []} for m in list(MODELS) + ["R1 0.10 Wh/m rule"]}
    for n in names:
        W = windows[n]
        for b in bouts(W):
            e_true = sum(W[j]["power_w"] * W[j]["secs"] for j in b) / 3600
            dist = sum(W[j]["dist_m"] for j in b)
            secs = sum(W[j]["secs"] for j in b)
            for m in MODELS:
                e_pred = sum(pred_win[m][n][j] * W[j]["secs"] for j in b) / 3600
                for k, v in (("true", e_true), ("pred", e_pred), ("session", n), ("secs", secs), ("dist", dist)):
                    B[m][k].append(v)
            r = B["R1 0.10 Wh/m rule"]
            for k, v in (("true", e_true), ("pred", RULE_WH_PER_M * dist), ("session", n), ("secs", secs), ("dist", dist)):
                r[k].append(v)
    Bm = {}
    for m, d in B.items():
        mm = metrics(d["true"], d["pred"])
        rel = np.abs(np.array(d["pred"]) - np.array(d["true"])) / np.array(d["true"])
        Bm[m] = mm | {"mae_pct_soc": mm["mae"] / WH_PER_PCT, "max_err_pct_soc": float(np.max(np.abs(np.array(d["pred"]) - np.array(d["true"]))) / WH_PER_PCT),
                      "median_rel_err_pct": float(100 * np.median(rel))}

    # --- C. T_remaining over 20-min stretches
    C = {m: [] for m in list(MODELS) + ["Persistence (last 10 min)"]}
    for n in names:
        W = windows[n]
        t0s = np.array([(w["t0"] - W[0]["t0"]).total_seconds() for w in W])
        start = HISTORY_S
        while start + HORIZON_S <= t0s[-1]:
            fut = np.where((t0s >= start) & (t0s < start + HORIZON_S))[0]
            past = np.where((t0s >= start - HISTORY_S) & (t0s < start))[0]
            secs_f = sum(W[j]["secs"] for j in fut)
            if secs_f >= 0.9 * HORIZON_S and len(past) and sum(W[j]["secs"] for j in past) >= 0.9 * HISTORY_S:
                e_true = sum(W[j]["power_w"] * W[j]["secs"] for j in fut) / 3600
                for m in MODELS:
                    p_mean = sum(pred_win[m][n][j] * W[j]["secs"] for j in fut) / secs_f
                    C[m].append(100 * (e_true * 3600 / p_mean - secs_f) / secs_f)
                p_hist = sum(W[j]["power_w"] * W[j]["secs"] for j in past) / sum(W[j]["secs"] for j in past)
                C["Persistence (last 10 min)"].append(100 * (e_true * 3600 / p_hist - secs_f) / secs_f)
            start += 5 * 60
    Cm = {m: {"n": len(v), "mae_pct": float(np.mean(np.abs(v))), "p90_pct": float(np.percentile(np.abs(v), 90)),
              "within_10pct": float(np.mean(np.abs(np.array(v)) <= 10) * 100)} for m, v in C.items() if v}

    # --- final models on all data, importance, speed
    final = {}
    for m, make in MODELS.items():
        final[m] = make().fit(allW)
        x1 = allW[:1]
        t = time.perf_counter()
        for _ in range(50):
            final[m].predict(x1)
        infer_ms[m] = (time.perf_counter() - t) / 50 * 1000
    joblib.dump({"model": final["M2 Random Forest"].m, "features": FEATURES, "window_s": WIN_S},
                os.path.join(OUT, "model_v1_rf.joblib"))
    joblib.dump({"table": final["M5 Hybrid table+RF (v2)"].table.p, "rf": final["M5 Hybrid table+RF (v2)"].rf.m,
                 "rf_features": FEATURES_NODAY, "window_s": WIN_S, "moving_rule": "frac_walking + frac_turning >= 0.5"},
                os.path.join(OUT, "model_v2_hybrid.joblib"))
    joblib.dump({"model": final["M3 Gradient boosting"].m, "features": FEATURES, "window_s": WIN_S},
                os.path.join(OUT, "model_v1_gbt.joblib"))
    rf_imp = dict(zip(FEATURES, final["M2 Random Forest"].m.feature_importances_.tolist()))
    glm = final["M1 GLM (linear)"].m
    glm_coef = dict(zip(FEATURES, (glm[-1].coef_ / glm[0].scale_).tolist()))

    res = {"n_windows": len(allW), "window_s": WIN_S, "sessions": {n: len(windows[n]) for n in names},
           "A_window": A, "B_return": Bm, "B_n_bouts": len(B["R1 0.10 Wh/m rule"]["true"]),
           "C_tremaining": Cm, "inference_ms": infer_ms, "rf_importance": rf_imp, "glm_coef_per_unit": glm_coef}
    with open(os.path.join(OUT, "t17_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    figures(windows, names, pred_win, B, rf_imp)
    report(res, B)
    print(open(os.path.join(OUT, "T17_RESULTS.md")).read())


# ---------------------------------------------------------------- output
COL = {"M0 T14 table": "#6c757d", "M1 GLM (linear)": "#2a6f97", "M2 Random Forest": "#2a9d8f",
       "M3 Gradient boosting": "#e76f51", "R1 0.10 Wh/m rule": "#b5838d",
       "M4 RF, no day clues (v2)": "#8ab17d", "M5 Hybrid table+RF (v2)": "#264653"}


def figures(windows, names, pred_win, B, rf_imp):
    # Fig 1: E_return bouts
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for m in ["R1 0.10 Wh/m rule", "M0 T14 table", "M2 Random Forest", "M5 Hybrid table+RF (v2)"]:
        ax.scatter(B[m]["true"], B[m]["pred"], s=16, alpha=0.8, color=COL[m], label=m)
    top = max(max(B[m]["true"] + B[m]["pred"]) for m in B) * 1.05
    ax.plot([0, top], [0, top], "k--", lw=1)
    ax.set_xlabel("Measured energy of the walk (Wh)"); ax.set_ylabel("Predicted (Wh)")
    ax.set_title("E_return: each continuous walk, held-out day"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_ereturn_bouts.png"), dpi=150); plt.close(fig)

    # Fig 2: a held-out session time series (2 Nov: richest mix)
    n = "2 Nov" if "2 Nov" in names else names[-1]
    W = windows[n]
    tt = [(w["t0"] - W[0]["t0"]).total_seconds() / 60 for w in W]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(tt, y(W), color="k", lw=0.8, label="measured")
    for m in ["M0 T14 table", "M5 Hybrid table+RF (v2)"]:
        ax.plot(tt, pred_win[m][n], lw=0.8, color=COL[m], label=m, alpha=0.9)
    ax.set_xlabel("Minutes into session"); ax.set_ylabel("Power (W, 10-s mean)")
    ax.set_title(f"Held-out session {n}: measured vs predicted power"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_heldout_timeseries.png"), dpi=150); plt.close(fig)

    # Fig 3: RF importance
    fig, ax = plt.subplots(figsize=(6, 4))
    items = sorted(rf_imp.items(), key=lambda x: x[1])
    ax.barh([k for k, _ in items], [v for _, v in items], color="#2a9d8f")
    ax.set_xlabel("Importance (share of error reduction)"); ax.set_title("Random Forest: which inputs matter")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_rf_importance.png"), dpi=150); plt.close(fig)


def report(res, B):
    L = ["# T17 ML models v1: results (auto-generated by t17_ml_models.py)\n",
         f"{res['n_windows']} windows of {res['window_s']:.0f} s, 7 sessions (19 Oct – 4 Nov 2026). "
         "Leave-one-session-out: every number below comes from a day the model never saw.\n",
         "## A. Power in each 10-s window\n",
         "| Model | MAE all (W) | RMSE all (W) | R² all | MAE moving (W) | MAE still (W) |", "|---|---|---|---|---|---|"]
    for m, d in res["A_window"].items():
        L.append(f"| {m} | {d['all']['mae']:.1f} | {d['all']['rmse']:.1f} | {d['all']['r2']:.3f} | "
                 f"{d['moving']['mae']:.1f} | {d['still']['mae']:.1f} |")
    n_b = res["B_n_bouts"]
    secs = B["R1 0.10 Wh/m rule"]["secs"]; e = B["R1 0.10 Wh/m rule"]["true"]
    L += ["", f"## B. E_return: energy of each continuous walk ({n_b} walks, {min(secs):.0f}–{max(secs):.0f} s, "
              f"{min(e):.1f}–{max(e):.1f} Wh)\n",
          "| Model | MAE (Wh) | MAE (% SoC) | Worst (% SoC) | Median error (%) | Bias (Wh) |", "|---|---|---|---|---|---|"]
    for m, d in res["B_return"].items():
        L.append(f"| {m} | {d['mae']:.2f} | {d['mae_pct_soc']:.2f} | {d['max_err_pct_soc']:.2f} | "
                 f"{d['median_rel_err_pct']:.0f} | {d['bias']:+.2f} |")
    L += ["", "## C. T_remaining: 20-min stretches\n",
          "Error = how long the measured energy would last at the predicted power, vs the real 20 min.\n",
          "| Model | Stretches | Mean abs. error (%) | 90th percentile (%) | Within 10 % |", "|---|---|---|---|---|"]
    for m, d in res["C_tremaining"].items():
        L.append(f"| {m} | {d['n']} | {d['mae_pct']:.1f} | {d['p90_pct']:.1f} | {d['within_10pct']:.0f} % |")
    L += ["", "## Inference time (one window, laptop)\n", "| Model | ms |", "|---|---|"]
    for m, v in res["inference_ms"].items():
        L.append(f"| {m} | {v:.2f} |")
    L += ["", "## Random Forest input importance\n", "| Input | Importance |", "|---|---|"]
    for k, v in sorted(res["rf_importance"].items(), key=lambda x: -x[1]):
        L.append(f"| {k} | {v:.3f} |")
    L += ["", "## GLM coefficients (W per unit of each input, all data)\n", "| Input | W per unit |", "|---|---|"]
    for k, v in res["glm_coef_per_unit"].items():
        L.append(f"| {k} | {v:+.2f} |")
    with open(os.path.join(OUT, "T17_RESULTS.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
