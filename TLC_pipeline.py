# -*- coding: utf-8 -*-
"""
Tensile-Learned Chaboche (TLC) model: one file for the whole paper.

    Banjo, Day and Gordon, "A Machine-Learning Approach to Predicting Cyclic Hardening Parameters from Monotonic
    Tensile Properties", Journal of Engineering Materials and Technology (2026).

This file reproduces the database reduction, the training of the nine gradient-boosted regressors, the
post-processing of the predicted set, the return-mapping integrator, the validation against the five measured
sources, and every data table and figure of the paper. It also predicts a hardening set for a new alloy and
simulates its cyclic response.

Inputs (defaults are next to this file, as in the AI_Paper_3 folder):
    1001 Chaboche Datasets.xlsx      the compendium (sheet 1)
    Claude outputs/validation_99     Li et al. (2023), LPBF Ti-6Al-4V
    Claude outputs/validation_214    Yeom et al. (2001), Waspaloy
    Claude outputs/validation_C      Li et al. (2021), 2024-T3
    Claude outputs/validation_D      Sun and Yuan (2019), IN718 (isothermal and TMF)
    Claude outputs/validation_A      Bartosak (2021), 34CrNiMo6

Usage:
    python TLC_pipeline.py all                      train, tables and figures (about 5 min on 2 cores with numba)
    python TLC_pipeline.py train                    train and save the model (TLC_outputs/tlc_model.joblib)
    python TLC_pipeline.py tables                   Tables 1 to 8 and 10 to 12 as CSV
    python TLC_pipeline.py figures                  Figures 1 to 14 as PNG
    python TLC_pipeline.py predict --E 200 --sy 350 --su 520 --EL 25 --T 20
    python TLC_pipeline.py simulate --E 200 --sy 350 --su 520 --EL 25 --T 20 --amp 0.01 --rate 1e-3 --cycles 50
Options:
    --db PATH     compendium workbook          --data DIR   folder holding the validation_* folders
    --out DIR     output folder (TLC_outputs)  --retrain    ignore a saved model and train again

Requirements: Python 3.10+, numpy, scipy, pandas, openpyxl, matplotlib, scikit-learn >= 1.6 (GroupKFold with
shuffle), xgboost >= 2.0 (multi-quantile objective). numba is optional; without it the integrator runs in pure
Python and the validation takes several hours.

Not reproduced here: Table 9 (root-mean-square error on the correlation-method cases of reference [42]) is scored by
the case loaders of that paper; this file writes the tensile-learned sets of its ten cards (Table_9_inputs_TLC_sets.csv).
Figure 4 uses the protocol stated in Section 5 (deployed settings per target); its bars differ from the printed figure.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
CFG = dict(
    db=HERE / "1001 Chaboche Datasets.xlsx",
    data=HERE / "Claude outputs",
    out=HERE / "TLC_outputs",
    retrain=False,
)


def out_dir(*sub):
    p = Path(CFG["out"]).joinpath(*sub)
    p.mkdir(parents=True, exist_ok=True)
    return p


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# =====================================================================================================================
# 1. Database, physical filter, label audit, features
# =====================================================================================================================
TENSILE = ["E (GPa)", "Yield Stress (MPa)", "σu (MPa)", "EL%"]
FEATURES = ["E", "σy", "σu", "EL", "σu/σy", "σu−σy", "σy/E", "σu(1+EL/100)"]
# name, workbook column, bundle key, fitted in signed-log space
PARAM_SPEC = [
    ("σ0", "σ0,chab (MPa)", "sigma_0_yield", False),
    ("Q", "Q (MPa)", "Q_iso", True),
    ("b", "b", "b_iso", True),
    ("C1", "C1 (MPa)", "C1", True),
    ("γ1", "γ1", "gamma1", True),
    ("C2", "C2 (MPa)", "C2", True),
    ("γ2", "γ2", "gamma2", True),
    ("C3", "C3 (MPa)", "C3", True),
    ("γ3", "γ3", "gamma3", True),
]
KEYS = [k for _, _, k, _ in PARAM_SPEC]
WIDE = {"b", "C1", "γ1", "C2", "γ2", "C3", "γ3"}
# Absolute caps and Tukey fence multipliers of Table 4
ABS_CAP = {"σ0": (1.0, 2500.0), "Q": (-2500.0, 2500.0), "b": (1e-4, 2000.0), "C1": (1.0, 4.0e5),
           "γ1": (1.0, 1.5e4), "C2": (1.0, 4.0e5), "γ2": (1.0, 1.5e4), "C3": (1.0, 2.0e5), "γ3": (0.05, 5.0e3)}
FENCE = {"σ0": 3.0, "Q": 1.5, "b": 1.5}          # all kinematic terms 1.25
# The two sources that also supply measured loops (Section 8 and Table 9) never enter fitting or post-processing.
VALIDATION_SOURCES = {"Li, Gupta, Bennett, Yue, Sun & Tu (2023)", "Suchocki & Kowalewski (2022)"}
SEED = 0
CV_FOLDS = 5


def fv(v):
    try:
        return float(str(v).replace(",", "").strip())
    except Exception:
        return float("nan")


def slog(y):
    return np.sign(y) * np.log1p(np.abs(y))


def sexp(y):
    y = np.clip(np.asarray(y, float), -30.0, 30.0)
    return np.sign(y) * np.expm1(np.abs(y))


def to_space(y, use_log):
    return slog(y) if use_log else y


def from_space(z, use_log):
    return sexp(z) if use_log else z


def tukey(v, log_space, k=1.5):
    z = np.log(np.abs(v) + 1e-12) if log_space else v
    q1, q3 = np.percentile(z, [25, 75])
    iqr = q3 - q1
    return (z >= q1 - k * iqr) & (z <= q3 + k * iqr)


def target_mask(y, name):
    k = np.isfinite(y)
    if name == "Q":
        return k & (y != 0)
    if name in ("C3", "γ3"):
        return k & (y >= 0)
    return k & (y > 0)


def load_workbook_rows(path=None):
    import openpyxl
    path = Path(path or CFG["db"])
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).active
    it = ws.iter_rows(values_only=True)
    hdr = list(next(it))
    idx = {h: i for i, h in enumerate(hdr)}
    rows = list(it)

    def g(r, c):
        return fv(r[idx[c]]) if c in idx else float("nan")
    return rows, g, idx


def phys_ok(g, r):
    E, sy, su = g(r, "E (GPa)"), g(r, "Yield Stress (MPa)"), g(r, "σu (MPa)")
    return bool(np.isfinite(sy) and sy > 0 and np.isfinite(E) and 40 < E < 400 and np.isfinite(su) and su >= sy)


def has_pair(g, r, i):
    C, gam = g(r, f"C{i} (MPa)"), g(r, f"γ{i}")
    return bool(np.isfinite(C) and C > 0 and np.isfinite(gam) and gam > 0)


def bs_level(g, r):
    """Number of usable back-stress pairs: 3, 2, or 0 (too few for the pool)."""
    s0, q, b = g(r, "σ0,chab (MPa)"), g(r, "Q (MPa)"), g(r, "b")
    if not (np.isfinite(s0) and s0 > 0 and np.isfinite(q) and np.isfinite(b)):
        return 0
    if not (has_pair(g, r, 1) and has_pair(g, r, 2)):
        return 0
    return 3 if has_pair(g, r, 3) else 2


def label_ok(g, r):
    """Label audit of Section 3."""
    s0 = g(r, "σ0,chab (MPa)")
    if not (np.isfinite(s0) and s0 > 0):
        return False, "bad_sigma0"
    b = g(r, "b")
    if not (np.isfinite(b) and 1e-4 <= b <= 5000):
        return False, "bad_b"
    q = g(r, "Q (MPa)")
    if not np.isfinite(q) or abs(q) > 5000:
        return False, "bad_Q"
    lvl = bs_level(g, r)
    if lvl < 2:
        return False, "bad_C_gamma"
    for i in range(1, lvl + 1):
        C, gam = g(r, f"C{i} (MPa)"), g(r, f"γ{i}")
        if not (np.isfinite(C) and np.isfinite(gam) and C > 0 and gam > 0):
            return False, "bad_C_gamma"
        if not (0.1 < C / gam < 20000.0):
            return False, "bad_Xinf"
    return True, ("ok_3bs" if lvl == 3 else "ok_2bs")


def label_vector(g, r):
    vals = [float(g(r, col)) for _, col, _, _ in PARAM_SPEC]
    if bs_level(g, r) == 2:      # the unused third arm is stored as zero
        vals[7] = vals[8] = 0.0
    return vals


def engineered(E, sy, su, EL):
    return [su / max(sy, 1e-6), su - sy, sy / max(E, 1e-6), su * (1.0 + float(EL) / 100.0)]


def feature_row(E, sy, su, EL):
    return [float(E), float(sy), float(su), float(EL)] + engineered(E, sy, su, EL)


def build_features(rows, g):
    """Missing E, σy, σu or EL are filled with the column median of the pool before the engineered terms."""
    raw = np.array([[g(r, c) for c in TENSILE] for r in rows], float)
    med = np.nanmedian(raw, 0)
    med = np.where(np.isfinite(med), med, np.array([200.0, 300.0, 500.0, 20.0]))
    filled = np.where(np.isnan(raw), med, raw)
    return np.array([feature_row(*row) for row in filled], float)


def build_pool(db=None):
    """Raw sheet -> physical filter -> two or more back stresses -> label audit (Table 2)."""
    rows, g, idx = load_workbook_rows(db)
    funnel = dict(raw=len(rows), phys=sum(phys_ok(g, r) for r in rows))
    funnel["phys_2bs_plus"] = sum(1 for r in rows if phys_ok(g, r) and bs_level(g, r) >= 2)
    funnel["phys_3bs"] = sum(1 for r in rows if phys_ok(g, r) and bs_level(g, r) == 3)
    funnel["phys_2bs"] = sum(1 for r in rows if phys_ok(g, r) and bs_level(g, r) == 2)
    keep, audit = [], {}
    for r in rows:
        if not phys_ok(g, r) or bs_level(g, r) < 2:
            continue
        ok, why = label_ok(g, r)
        audit[why] = audit.get(why, 0) + 1
        if ok:
            keep.append(r)
    ref_i = idx.get("Reference")
    refs = np.array([str(r[ref_i] if ref_i is not None else "").strip() or f"row{i}" for i, r in enumerate(keep)],
                    dtype=object)
    X = build_features(keep, g)
    Y = np.array([label_vector(g, r) for r in keep], float)
    bs = np.array([bs_level(g, r) for r in keep], int)
    funnel.update(pool=len(keep), pool_2bs=int((bs == 2).sum()), pool_3bs=int((bs == 3).sum()),
                  pool_refs=len(set(refs.tolist())), audit=audit)
    return dict(X=X, Y=Y, refs=refs, bs=bs, funnel=funnel)


# =====================================================================================================================
# 2. Training: one gradient-boosted regressor (or the training median) per parameter
# =====================================================================================================================
XGB_GRID = (
    dict(n_estimators=400, max_depth=3, learning_rate=0.05, min_child_weight=4, reg_lambda=2),
    dict(n_estimators=600, max_depth=4, learning_rate=0.03, min_child_weight=4, reg_lambda=2),
    dict(n_estimators=800, max_depth=4, learning_rate=0.025, min_child_weight=3, reg_lambda=3),
    dict(n_estimators=600, max_depth=5, learning_rate=0.03, min_child_weight=5, reg_lambda=2),
    dict(n_estimators=1000, max_depth=4, learning_rate=0.02, min_child_weight=3, reg_lambda=2),
    dict(n_estimators=800, max_depth=6, learning_rate=0.03, min_child_weight=2, reg_lambda=1),
    # shallow, strongly regularized settings
    dict(n_estimators=100, max_depth=1, learning_rate=0.05, min_child_weight=10, reg_lambda=10),
    dict(n_estimators=200, max_depth=2, learning_rate=0.03, min_child_weight=10, reg_lambda=10),
    dict(n_estimators=300, max_depth=2, learning_rate=0.02, min_child_weight=15, reg_lambda=20, subsample=0.8),
    dict(n_estimators=150, max_depth=3, learning_rate=0.03, min_child_weight=10, reg_lambda=10, subsample=0.8),
)
CANDIDATES = XGB_GRID + ("median",)


class MedianModel:
    """Constant predictor: the training median in the target space."""
    def __init__(self, *_a, **_k):
        self.z = 0.0

    def fit(self, X, y):
        self.z = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(np.atleast_2d(X)), self.z)


class MedianQuantiles:
    def __init__(self, alphas):
        self.a = np.atleast_1d(alphas)

    def fit(self, X, y):
        self.q = np.quantile(y, self.a)
        return self

    def predict(self, X):
        return np.tile(self.q, (len(np.atleast_2d(X)), 1))


def xgb_model(params=None, **kw):
    from xgboost import XGBRegressor
    a = dict(n_estimators=600, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.8,
             min_child_weight=4, reg_lambda=2, random_state=SEED, n_jobs=1, verbosity=0)
    a.update(params or {})
    a.update(kw)
    return XGBRegressor(**a)


def make_model(params, **kw):
    return MedianModel() if params == "median" else xgb_model(params, **kw)


def make_quantile_model(params, alphas, **kw):
    from xgboost import XGBRegressor
    if params == "median":
        return MedianQuantiles(alphas)
    keep = ("n_estimators", "max_depth", "learning_rate", "min_child_weight", "reg_lambda", "subsample",
            "colsample_bytree")
    return XGBRegressor(**{k: v for k, v in params.items() if k in keep}, objective="reg:quantileerror",
                        quantile_alpha=np.asarray(alphas), **kw)


def split_references(refs, seed=SEED):
    """16 of the 79 sources (20 percent) are the holdout; the two validation sources are withheld as well."""
    uniq = sorted(set(refs.tolist()))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    test = set(uniq[:max(1, int(round(0.20 * len(uniq))))])
    is_test = np.array([r in test for r in refs])
    is_val = np.array([r in VALIDATION_SOURCES for r in refs])
    return test, is_test, ~is_test & ~is_val, is_val


def target_rows(Y, bs, j):
    """Rows usable for target j: valid label, absolute cap, Tukey fence (Table 3 'used')."""
    nm, _, _, ul = PARAM_SPEC[j]
    y = Y[:, j].astype(float)
    m = target_mask(y, nm)
    if nm in ("C3", "γ3"):
        m &= (bs >= 3) & (y > 0)
    lo, hi = ABS_CAP[nm]
    m &= (y >= lo) & (y <= hi)
    yk = y[m]
    keep = tukey(yk, (nm in WIDE) or ul, k=FENCE.get(nm, 1.25)) if len(yk) >= 20 else np.ones(len(yk), bool)
    return np.where(m)[0][keep]


def cv_score(X, y, groups, params, use_log, grouped, seeds=(0, 1, 2)):
    """Mean out-of-fold R² over three partitions (physical units) and the seed-0 predictions."""
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.metrics import r2_score
    z = to_space(y, use_log)
    n_splits = max(2, min(CV_FOLDS, len(y) // 8))
    scores, oof0 = [], None
    for s in seeds:
        sp = (GroupKFold(n_splits=n_splits, shuffle=True, random_state=s).split(X, groups=groups) if grouped
              else KFold(n_splits=n_splits, shuffle=True, random_state=s).split(X))
        oof = np.zeros(len(y))
        for tr, te in sp:
            m = MedianModel() if params == "median" else xgb_model({**params, "random_state": s})
            m.fit(X[tr], z[tr])
            oof[te] = m.predict(X[te])
        pred = from_space(oof, use_log)
        scores.append(float(r2_score(y, pred)))
        if oof0 is None:
            oof0 = np.asarray(pred, float)
    return float(np.mean(scores)), oof0


def train(db=None):
    """Section 4: per-target selection by publication-grouped CV on the training sources, then a final fit."""
    from sklearn.metrics import r2_score, mean_absolute_error
    P = build_pool(db)
    X, Y, refs, bs = P["X"], P["Y"], P["refs"], P["bs"]
    test, is_test, is_train, is_val = split_references(refs)
    log(f"pool {len(X)} rows, {P['funnel']['pool_refs']} sources; train {int(is_train.sum())}, "
        f"holdout {int(is_test.sum())} ({len(test)} sources), validation rows withheld {int(is_val.sum())}")
    models, info, rows = {}, {}, {}
    for j, (nm, _, key, ul) in enumerate(PARAM_SPEC):
        idx = target_rows(Y, bs, j)
        tr, te = idx[is_train[idx]], idx[is_test[idx]]
        Xt, yt, gt = X[tr], Y[tr, j], refs[tr].astype(str)
        best, best_sc = "median", -1e9
        for p in CANDIDATES:
            sc, _ = cv_score(Xt, yt, gt, p, ul, grouped=True)
            if sc > best_sc:
                best, best_sc = p, sc
        r2_rand, oof = cv_score(Xt, yt, gt, best, ul, grouped=False)
        model = make_model(best).fit(Xt, to_space(yt, ul))
        models[key] = model
        hold = {}
        if len(te) >= 3:
            hp = from_space(model.predict(X[te]), ul)
            hold = dict(r2=float(r2_score(Y[te, j], hp)), n=int(len(te)), y=Y[te, j].tolist(), p=hp.tolist())
        info[key] = dict(params=best, r2_random=r2_rand, r2_grouped=best_sc, mae=float(mean_absolute_error(yt, oof)),
                         n=int(len(tr)), n_2bs=int((bs[tr] == 2).sum()), n_3bs=int((bs[tr] >= 3).sum()),
                         oof=oof.tolist(), holdout=hold)
        rows[key] = tr
        log(f"  {nm:3s} n={len(tr):3d}  random R2 {r2_rand:6.2f}  grouped R2 {best_sc:6.2f}  "
            f"holdout R2 {hold.get('r2', float('nan')):6.2f}  setting {best if best == 'median' else best['n_estimators']}")
    # The neighbour pool and the kinematic ladder use every pool row except the validation sources.
    keep = ~is_val
    Xn, Yn = X[keep], Y[keep]
    bundle = dict(models=models, info=info, rows=rows, X=X, Y=Y, refs=refs, bs=bs, test_refs=sorted(test),
                  is_train=is_train, is_test=is_test, is_val=is_val, X_train=Xn, Y_train=Yn,
                  funnel=P["funnel"])
    bundle["x_mu"] = np.nanmean(Xn, 0)
    sd = np.nanstd(Xn, 0)
    bundle["x_sd"] = np.where(sd < 1e-12, 1.0, sd)
    Z = (Xn - bundle["x_mu"]) / bundle["x_sd"]
    dmin = [float(np.min(np.delete(np.linalg.norm(Z - Z[i], axis=1), i))) for i in range(len(Z))]
    bundle["ood_threshold"] = float(np.percentile(dmin, 90.0))
    bundle["ladder"] = pool_ladder(Xn, Yn)
    return bundle


def load_or_train():
    import joblib
    path = out_dir() / "tlc_model.joblib"
    if path.is_file() and not CFG["retrain"]:
        import __main__
        for cls in (MedianModel, MedianQuantiles):      # the model may have been pickled from __main__
            setattr(__main__, cls.__name__, getattr(__main__, cls.__name__, cls))
        return joblib.load(path)
    log("training the TLC model")
    b = train()
    joblib.dump(b, path)
    log(f"model saved: {path}")
    return b


# =====================================================================================================================
# 3. Prediction and post-processing (Section 4), rate prior (Section 3)
# =====================================================================================================================
G_FAST = (700.0, 1400.0)         # band of the fastest recovery constant
G_SCALE = (0.2, 4.0)             # σy / σy,ref scaling of the ladder
G_FALLBACK, F_FALLBACK, SY_REF_FALLBACK = (1100.0, 220.0, 44.0), (0.45, 0.33, 0.22), 350.0
Q_BOUNDS = dict(lo_range=-1.11, lo_s0=-0.39, hi_range=1.57)   # 2.5 and 97.5 percent of the training ratios
KNN_K = 12
# Rate prior: n(T) = N0 + N1·T on the 64 viscoplastic rows with 2 <= n <= 40; Z from the median overstress
ZN_N0, ZN_N1, ZN_SV, ZN_PREF = 16.9680, -0.013137, 109.6, 1.0e-3


def tlc_Zn(T_C):
    """Rate pair from temperature: continuous n(T), Z = σv / ṗref^(1/n). Not learned from the tensile input."""
    n = max(ZN_N0 + ZN_N1 * float(T_C), 2.0)
    return float(ZN_SV / ZN_PREF ** (1.0 / n)), float(n)


def ladder_clip(g1, g2, g3, lo=G_FAST[0], hi=G_FAST[1]):
    g1 = float(np.clip(g1, lo, hi))
    g2 = float(np.clip(g2, g1 / 8.0, g1 / 4.5))
    if g1 < 4.5 * g2:
        g2 = g1 / 4.5
    g3 = float(np.clip(g3, g2 / 8.0, g2 / 4.5))
    if g2 < 4.5 * g3:
        g3 = g2 / 4.5
    return g1, g2, g3


def pool_ladder(X, Y):
    """Recovery-constant ladder and saturated back-stress shares from the three-back-stress pool."""
    C1, g1, C2, g2, C3, g3 = (Y[:, k] for k in range(3, 9))
    ok = np.all(np.isfinite(Y[:, 3:9]), axis=1) & np.all(Y[:, 3:9] > 0, axis=1)
    if ok.sum() < 5:
        return dict(gamma=list(G_FALLBACK), share=list(F_FALLBACK), sy_ref=SY_REF_FALLBACK)
    Xi = np.column_stack([C1[ok] / g1[ok], C2[ok] / g2[ok], C3[ok] / g3[ok]])
    G = np.column_stack([g1[ok], g2[ok], g3[ok]])
    order = np.argsort(-G, axis=1)
    Gs, Xs = np.take_along_axis(G, order, 1), np.take_along_axis(Xi, order, 1)
    fr = Xs / np.where(Xs.sum(1, keepdims=True) < 1e-9, 1.0, Xs.sum(1, keepdims=True))
    f_med = np.maximum(np.nanmedian(fr, 0), 1e-6)
    f_med /= f_med.sum()
    f = 0.45 * f_med + 0.55 * np.asarray(F_FALLBACK)
    f /= f.sum()
    f[0] = float(np.clip(f[0], 0.42, 0.48))
    rest = 1.0 - f[0]
    f[1] = f[1] / (f[1] + f[2]) * rest
    f[2] = rest - f[1]
    f /= f.sum()
    g = ladder_clip(np.nanpercentile(Gs[:, 0], 65), np.nanpercentile(Gs[:, 1], 50), np.nanpercentile(Gs[:, 2], 50))
    sy = X[:, 1]
    sy_ref = float(np.nanmedian(sy[np.isfinite(sy) & (sy > 0)]))
    return dict(gamma=list(g), share=[float(v) for v in f], sy_ref=sy_ref, n_3bs=int(ok.sum()))


def xsum(ch):
    s = 0.0
    for i in (1, 2, 3):
        C, g = float(ch.get(f"C{i}", 0.0)), float(ch.get(f"gamma{i}", 0.0))
        if np.isfinite(C) and np.isfinite(g) and g > 0:
            s += C / max(g, 1e-12)
    return s


def predict_raw(b, E, sy, su, EL):
    """The nine regressor outputs before post-processing ('Raw' column of Table 8)."""
    x = np.array([feature_row(E, sy, su, EL)])
    out = {"E": float(E) * 1000.0}
    for _, _, key, ul in PARAM_SPEC:
        out[key] = float(from_space(b["models"][key].predict(x)[0], ul))
    return out


def predict(b, E, sy, su, EL, T=20.0, raw=False):
    """Hardening set from a tensile input (E in GPa, stresses in MPa, EL in %); rate pair from T (°C)."""
    out = predict_raw(b, E, sy, su, EL)
    info = {}
    if not raw:
        x = np.array(feature_row(E, sy, su, EL))
        Z = (b["X_train"] - b["x_mu"]) / b["x_sd"]
        d = np.linalg.norm(Z - (x - b["x_mu"]) / b["x_sd"], axis=1)
        nn = np.argpartition(d, KNN_K - 1)[:KNN_K]
        dmin = float(d.min())
        ood = dmin > b["ood_threshold"]
        peers = [xsum(dict(zip(("C1", "gamma1", "C2", "gamma2", "C3", "gamma3"), b["Y_train"][i, 3:9])))
                 for i in nn]
        peers = [p for p in peers if p > 0]
        x_peer = float(np.median(peers)) if peers else 0.0
        x_ml = xsum(out)
        room = max(su - sy, 1.0)
        x_used = x_ml
        # One-sided lift of the saturated back stress toward the neighbours
        if x_ml < 0.55 * room and x_peer > 1.0 and x_ml < 0.85 * x_peer:
            w = 0.60 if ood else 0.35
            x_used = min((1.0 - w) * x_ml + w * x_peer, 1.15 * room)
            x_used = max(x_used, x_ml)
        # Redistribute over the pool ladder scaled by σy / σy,ref
        L = b["ladder"]
        scale = float(np.clip(sy / L["sy_ref"], *G_SCALE)) if sy > 0 else 1.0
        g = ladder_clip(*L["gamma"])
        g = ladder_clip(g[0] * scale, g[1] * scale, g[2] * scale, lo=G_FAST[0] * G_SCALE[0], hi=G_FAST[1] * G_SCALE[1])
        f = np.maximum(np.asarray(L["share"], float), 1e-6)
        f /= f.sum()
        if x_used > 1e-9:
            for i in range(3):
                out[f"gamma{i + 1}"] = float(g[i])
                out[f"C{i + 1}"] = float(f[i] * x_used * g[i])
        # Bounds on the isotropic magnitude from the tensile input
        lo = max(Q_BOUNDS["lo_range"] * room, Q_BOUNDS["lo_s0"] * out["sigma_0_yield"])
        hi = Q_BOUNDS["hi_range"] * room
        out["Q_iso"] = min(max(out["Q_iso"], lo), hi)
        info = dict(dmin=dmin, out_of_domain=bool(ood), xsum_ml=x_ml, xsum_peers=x_peer, xsum_used=xsum(out))
    out["Z"], out["n"] = tlc_Zn(T)
    return (out, info) if not raw else out


def fit_rate_prior(db=None):
    """Re-derive the constants of tlc_Zn from the viscoplastic rows of the compendium (Section 3)."""
    rows, g, _ = load_workbook_rows(db)
    T, Z, n = (np.array([g(r, c) for r in rows]) for c in ("Temp. (°C)", "Z", "n"))
    m = np.isfinite(T) & np.isfinite(Z) & np.isfinite(n) & (Z > 0) & (n > 0)
    sv = Z[m] * ZN_PREF ** (1.0 / n[m])
    k = m.copy()
    k[m] = (n[m] >= 2) & (n[m] <= 40)
    A = np.column_stack([np.ones(k.sum()), T[k]])
    coef, *_ = np.linalg.lstsq(A, n[k], rcond=None)
    r2 = 1 - np.sum((n[k] - A @ coef) ** 2) / np.sum((n[k] - n[k].mean()) ** 2)
    return dict(rows=int(m.sum()), rows_fit=int(k.sum()), n0=float(coef[0]), n1=float(coef[1]), r2=float(r2),
                sigma_v_median=float(np.median(sv)), T_range=(float(T[m].min()), float(T[m].max())))


# =====================================================================================================================
# 4. Return-mapping integrator (Section 2.5): strain control, dwell with creep, thermomechanical histories
# =====================================================================================================================
try:
    from numba import njit
except ImportError:                                   # pure-Python fallback (slow)
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

PDOT_QS = 1.0e-5          # quasi-static reference rate of the referenced overstress
HOLD_SUBSTEPS = 3000      # log-spaced sub-steps of every dwell
MAX_CREEP_STEP = 5e-3


@njit(cache=True)
def _visc_dl(f, Z, n, dt):
    if f > 0.0 and Z > 0.0:
        r = f / Z
        if 0.0 < r < 1e10:
            pdot = (r + PDOT_QS ** (1.0 / n)) ** n
            return min(pdot * dt, 1e6)
    return 0.0


@njit(cache=True)
def _bs(X, C, g, dep, dl):
    d = 1.0 + g * dl
    return (X + C * dep) / d if d > 1e-10 else X


@njit(cache=True)
def _resid(dl, s_tr, fl, X1, X2, X3, K, s0, E, Q, b, C1, g1, C2, g2, C3, g3):
    dep = dl * fl
    Kk = K + b * (Q - K) * dl
    Xt = _bs(X1, C1, g1, dep, dl) + _bs(X2, C2, g2, dep, dl) + _bs(X3, C3, g3, dep, dl)
    return abs(s_tr - E * dep - Xt) - (s0 + Kk)


@njit(cache=True)
def chaboche_step(s_tr, X1, X2, X3, K, ep, s0, E, Q, b, C1, g1, C2, g2, C3, g3, Z, n, dt):
    """1D Chaboche return map: rate-independent (bisection) or Norton overstress (fixed point)."""
    Xt = X1 + X2 + X3
    fl = np.sign(s_tr - Xt)
    f = abs(s_tr - Xt) - (s0 + K)
    dl = 0.0
    if f > 0.0 and Z > 0.0:
        dk = _visc_dl(f, Z, n, dt)
        for _ in range(10):
            dep = dk * fl
            Kk = K + b * (Q - K) * dk
            Xk = _bs(X1, C1, g1, dep, dk) + _bs(X2, C2, g2, dep, dk) + _bs(X3, C3, g3, dep, dk)
            fk = abs(s_tr - E * dep - Xk) - (s0 + Kk)
            d1 = _visc_dl(fk, Z, n, dt)
            if abs(d1 - dk) < 1e-9 or d1 == 0.0:
                dk = d1
                break
            dk = d1
        dl = dk
    elif f > 0.0:
        hi = max(f / E, 1e-12)
        for _ in range(40):
            if _resid(hi, s_tr, fl, X1, X2, X3, K, s0, E, Q, b, C1, g1, C2, g2, C3, g3) <= 0.0:
                break
            hi *= 2.0
        lo = 0.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if _resid(mid, s_tr, fl, X1, X2, X3, K, s0, E, Q, b, C1, g1, C2, g2, C3, g3) > 0.0:
                lo = mid
            else:
                hi = mid
        dl = 0.5 * (lo + hi)
    dep = dl * fl if dl > 0.0 else 0.0
    ep += dep
    K += b * (Q - K) * dl
    X1n = _bs(X1, C1, g1, dep, dl)
    X2n = _bs(X2, C2, g2, dep, dl)
    X3n = _bs(X3, C3, g3, dep, dl)
    return s_tr - E * dep, K, X1n, X2n, X3n, ep


@njit(cache=True)
def _integrate(eps, dts, hold, P, Z, n, creep_A, creep_n):
    """P[i] = (E, σ0, Q, b, C1, γ1, C2, γ2, C3, γ3) used on step i -> i+1 (one row when isothermal)."""
    N = eps.size
    sig = np.zeros(N)
    s = K = X1 = X2 = X3 = ep = 0.0
    one = P.shape[0] == 1
    for i in range(N - 1):
        r = 0 if one else i
        E = P[r, 0]
        s, K, X1, X2, X3, ep = chaboche_step(s + E * (eps[i + 1] - eps[i]), X1, X2, X3, K, ep, P[r, 1], E, P[r, 2],
                                             P[r, 3], P[r, 4], P[r, 5], P[r, 6], P[r, 7], P[r, 8], P[r, 9],
                                             Z, n, dts[i])
        if hold[i] and creep_A > 0.0 and s != 0.0:
            ed = creep_A * abs(s) ** creep_n
            if ed > 0.0:
                d = (1.0 if s >= 0 else -1.0) * ed * dts[i]
                if abs(d) > MAX_CREEP_STEP:
                    d = math.copysign(MAX_CREEP_STEP, d)
                ep += d
                s -= E * d
        sig[i + 1] = s
    return sig


def hold_fractions(n=HOLD_SUBSTEPS):
    edges = np.concatenate(([0.0], np.logspace(-4.0, 0.0, int(n))))
    d = np.diff(edges)
    return d / d.sum()


class Waveform:
    """Triangular strain history 0 -> εmax, then (εmax -> εmin -> εmax) per cycle, with optional dwells.

    amp_max, amp_min  strain limits (fractions); rate  strain rate (1/s); dt  time step (s);
    dwell_max/min  hold times (s), each resolved by HOLD_SUBSTEPS log-spaced sub-steps;
    first_hold  also hold at εmax after the first loading, before the first unloading.
    """

    def __init__(self, amp_max, amp_min, cycles, rate, dt=0.02, dwell_max=0.0, dwell_min=0.0, first_hold=False):
        self.Fmx, self.Fmn, self.nc, self.R, self.dt = float(amp_max), float(amp_min), int(cycles), float(rate), float(dt)
        self.dmax, self.dmin, self.first_hold = float(dwell_max), float(dwell_min), bool(first_hold)
        self.nd_max = HOLD_SUBSTEPS if self.dmax > 0 else 0
        self.nd_min = HOLD_SUBSTEPS if self.dmin > 0 else 0
        th = abs(self.Fmx - self.Fmn) / self.R
        self.nh = int(th / self.dt) if th > 0 else 0
        t0 = abs(self.Fmx) / self.R
        n0 = int(t0 / self.dt) if t0 > 0 else 0
        self.n0 = max(n0, 1) if abs(self.Fmx) > 1e-15 else n0
        self.lead = 1 + self.n0
        self.L = 2 * self.nh + self.nd_max + self.nd_min

    def strain(self):
        Fmx, Fmn, nh = self.Fmx, self.Fmn, self.nh
        parts = [np.array([0.0]), Fmx * (np.arange(1, self.n0 + 1) / self.n0)]
        if self.first_hold and self.dmax > 0:
            parts.append(np.full(self.nd_max, Fmx))
        down = Fmx - (Fmx - Fmn) * (np.arange(1, nh + 1) / nh)
        up = Fmn + (Fmx - Fmn) * (np.arange(1, nh + 1) / nh)
        cyc = np.concatenate([down, np.full(self.nd_min, Fmn), up, np.full(self.nd_max, Fmx)])
        return np.concatenate(parts + [np.tile(cyc, self.nc)])

    def steps(self, eps):
        """Time step of every increment and the flag of the dwell increments."""
        de = np.diff(eps)
        hold = np.abs(de) < 1e-12
        dts = np.full(de.size, self.dt)
        if self.dmax > 0 or self.dmin > 0:
            frac = hold_fractions()
            k = 0
            for i in range(de.size):
                if hold[i]:
                    cur = eps[i + 1]
                    dw = self.dmax if abs(cur - self.Fmx) <= abs(cur - self.Fmn) else self.dmin
                    dts[i] = frac[min(k, HOLD_SUBSTEPS - 1)] * (dw if dw > 0 else self.dt)
                    k += 1
                else:
                    k = 0
        else:
            hold[:] = False
        return dts, hold

    def cycle_range(self, k):
        """Inclusive index range of mechanical cycle k (1-based), counted after the lead-in."""
        return self.lead + (k - 1) * self.L, self.lead + k * self.L - 1


PKEYS = ("sigma_0_yield", "Q_iso", "b_iso", "C1", "gamma1", "C2", "gamma2", "C3", "gamma3")


def param_row(ch, E_MPa=None):
    return [float(E_MPa if E_MPa is not None else ch["E"])] + [float(ch.get(k, 0.0)) for k in PKEYS]


def simulate(ch, wf, E_MPa=None, viscous=True, creep=None, T_hist=None, rows_T=None):
    """Integrate a parameter set along a Waveform. Returns (ε, σ).

    ch       dict with sigma_0_yield, Q_iso, b_iso, C1..γ3 (MPa) and Z, n
    viscous  False integrates rate-independently (Z = 0)
    creep    (A, n) Norton creep law applied during dwells, ε̇cr = A·|σ|^n
    T_hist, rows_T   thermomechanical history: temperature per strain point and [(T, set, E_MPa), ...] whose
             constants are interpolated linearly in T (the rate pair stays that of ``ch``)
    """
    eps = wf.strain()
    dts, hold = wf.steps(eps)
    if T_hist is not None:
        rows_T = sorted(rows_T, key=lambda r: r[0])
        Ts = np.array([r[0] for r in rows_T], float)
        cols = np.array([param_row(c, e) for _, c, e in rows_T], float)
        P = np.column_stack([np.interp(np.asarray(T_hist, float)[:-1], Ts, cols[:, j]) for j in range(cols.shape[1])])
    else:
        P = np.array([param_row(ch, E_MPa)], float)
    Z, n = (float(ch["Z"]), float(ch["n"])) if viscous else (0.0, 1.0)
    A, m = (float(creep[0]), float(creep[1])) if creep else (0.0, 1.0)
    sig = _integrate(eps, dts, hold, np.ascontiguousarray(P), Z, n, A, m)
    return eps, sig


def cycle_peaks(sig, wf):
    """σmax and σmin of every mechanical cycle."""
    N, smax, smin = [], [], []
    for k in range(1, wf.nc + 1):
        a, b = wf.cycle_range(k)
        if b >= sig.size or b - a < 2:
            break
        seg = sig[a:b + 1]
        N.append(k)
        smax.append(seg.max())
        smin.append(seg.min())
    return np.array(N, float), np.array(smax), np.array(smin)


def stabilized_cycle(sig, wf, tol=0.005):
    """First cycle after which every amplitude stays within tol of the last one."""
    _, smax, smin = cycle_peaks(sig, wf)
    amps = 0.5 * (smax - smin)
    good = []
    for a in amps:
        if a <= 1e-9:
            break
        good.append(a)
    if len(good) < 2:
        return max(1, wf.nc)
    af = good[-1]
    for k in range(len(good)):
        if all(abs(good[j] - af) / af < tol for j in range(k, len(good))):
            return k + 1
    return len(good)


def first_cycle(eps, sig, wf, to_zero=False):
    """0 -> εmax -> εmin -> εmax (or back to ε = 0 when ``to_zero``)."""
    seg = eps[:wf.lead + wf.L]
    i_min = int(np.argmin(seg))
    end = i_min
    tol = max(1e-9, 1e-4 * abs(wf.Fmx))
    while end < seg.size - 1 and seg[end] < wf.Fmx - tol:
        end += 1
    if to_zero:
        up = np.nonzero(seg[i_min:] >= 0.0)[0]
        if up.size:
            end = i_min + int(up[0])
    return eps[:end + 1], sig[:end + 1]


def cycle(eps, sig, wf, k):
    a, b = wf.cycle_range(k)
    return eps[a:b + 1], sig[a:b + 1]


# =====================================================================================================================
# 5. Validation against measured loops (Section 8, Tables 7, 8, 10 to 12, Figures 3 and 8 to 14)
# =====================================================================================================================
# Tensile inputs of Table 10 (T °C, E GPa, σy, σu MPa, EL %). Waspaloy at 350°C is used only for the peak-stress
# histories of Yeom et al. Fig. 4(a), pooled in Fig. 3(b).
CARDS = {
    ("Ti-6Al-4V", 20): (116.0, 1020.0, 1114.3, 6.38), ("Ti-6Al-4V", 400): (96.6, 696.3, 827.0, 13.2),
    ("Waspaloy", 350): (195.0, 826.5, 1210.6, 23.2), ("Waspaloy", 500): (186.0, 818.2, 1177.7, 22.2),
    ("Waspaloy", 600): (180.0, 796.4, 1153.8, 27.5), ("Waspaloy", 650): (176.0, 784.0, 1137.0, 31.9),
    ("2024-T3", 20): (73.1, 345.0, 483.0, 18.0),
    ("IN718", 300): (190.2, 1140.0, 1334.0, 21.2), ("IN718", 550): (180.2, 1090.0, 1282.0, 21.5),
    ("IN718", 650): (171.6, 1064.0, 1255.0, 23.4),
    ("34CrNiMo6", 550): (157.125, 530.0, 610.0, 20.0),
}
SOURCE = {"Ti-6Al-4V": "Li et al. [40]", "Waspaloy": "Yeom et al. [48]", "2024-T3": "Li et al. [49]",
          "IN718": "Sun and Yuan [50]", "34CrNiMo6": "Bartošák [51]"}
CITE = {"Ti-6Al-4V": "Li (2023)", "Waspaloy": "Yeom (2001)", "2024-T3": "Li (2021)", "IN718": "Sun and Yuan (2019a)",
        "34CrNiMo6": "Bartošák (2021)"}
# Ti-6Al-4V loops are integrated with the cyclic modulus of the source (104.2 and 79.8 GPa)
TI_E_CYC = {20: 104.2, 400: 79.8}
A_CREEP = (4.5855e-16, 4.1627)    # Norton creep during the 34CrNiMo6 dwell, ε̇cr = A·σ^n (s⁻¹, MPa)
A_NF = {0.006: 579, 0.007: 555}   # cycles to failure, x-axis N/Nf of Bartošák Fig. 2(b)
TMF_CASES = (("IP", 0.0, 28, 56), ("90°", 90.0, 190, 380), ("OP", 180.0, 100, 201))
# Three points of Yeom Fig. 3(a), cycle 1, that sit on the strain axis and were re-read from the scan (drawn only)
YEOM_3A_ADD = [(0.083, -35.0), (0.035, -124.0), (-0.005, -208.0)]


def read_xy(path):
    """Two-column CSV with or without a header."""
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
    try:
        [float(v) for v in first.strip().split(",")]
        skip = 0
    except ValueError:
        skip = 1
    a = np.loadtxt(path, delimiter=",", skiprows=skip)
    return a[:, 0].astype(float), a[:, 1].astype(float)


def vdir(name):
    return Path(CFG["data"]) / name


def closed(x, y):
    return np.r_[x, x[:1]], np.r_[y, y[:1]]


def sets_for(b, raw=False):
    out = {}
    for (mat, T), (E, sy, su, EL) in CARDS.items():
        if raw:
            out[(mat, T)] = predict(b, E, sy, su, EL, T, raw=True)
        else:
            out[(mat, T)] = predict(b, E, sy, su, EL, T)[0]
    return out


def loop_panel(fig, tag, mat, cond, exp, model, cyc, box, kind):
    return dict(fig=fig, tag=tag, mat=mat, cond=cond, type="loop", kind=kind, cyc=cyc, box=box,
                exp=[dict(x=np.asarray(exp[0]), y=np.asarray(exp[1]))],
                model=[dict(x=np.asarray(model[0]) * 100.0, y=np.asarray(model[1]))])


def hist_panel(fig, tag, mat, cond, pairs, box, log_x=False, xlabel=r"$N$"):
    """pairs: [(name, (N_exp, σ_exp), (N_model, σ_model)), ...] with name 'max' or 'min'."""
    return dict(fig=fig, tag=tag, mat=mat, cond=cond, type="hist", box=box, log_x=log_x, xlabel=xlabel,
                exp=[dict(x=np.asarray(e[0]), y=np.asarray(e[1]), name=n) for n, e, _ in pairs],
                model=[dict(x=np.asarray(m[0]), y=np.asarray(m[1]), name=n) for n, _, m in pairs])


def rate_text(r):
    e = int(np.floor(np.log10(r)))
    m = r / 10 ** e
    a = f"{m:.2g}" if abs(m - 1) > 1e-9 else "1"
    return rf"{a}$\times$10$^{{{e}}}$ s$^{{-1}}$"


def box_text(T, rate=None, extra=()):
    lines = [rf"$T$ = {T}°C"]
    if rate is not None:
        lines.append(r"$\dot{\varepsilon}$ = " + rate)
    return "\n".join(lines + list(extra))


def run_validation(b, raw=False, loops_only=False):
    """Every validation panel of Section 8. With raw=True the regressor outputs are used without post-processing."""
    S = sets_for(b, raw)
    P = []
    t0 = time.time()
    # ------------------------------------------------------------------ Ti-6Al-4V (Li et al. 2023), Fig. 8
    d = vdir("validation_99") / "Titanium"
    for T, tags, fn1, fn2 in ((20, "ab", "Fig5a_20C_N1_pm1p2.csv", "Fig5b_20C_half_pm1p2.csv"),
                              (400, "cd", "Fig5c_400C_N1_pm1p2.csv", "Fig5d_400C_half_pm1p2.csv")):
        wf = Waveform(0.012, -0.012, 160, 0.01, 0.02)
        e, s = simulate(S[("Ti-6Al-4V", T)], wf, E_MPa=TI_E_CYC[T] * 1000.0, viscous=False)
        k = stabilized_cycle(s, wf)
        box = box_text(T, rate_text(1e-4), [r"$\varepsilon_a$ = 1.2%"])
        P.append(loop_panel("8", tags[0], "Ti-6Al-4V", f"{T}°C, ±1.2%, first cycle", read_xy(d / fn1),
                            first_cycle(e, s, wf), "Cycle 1", box, "first"))
        P.append(loop_panel("8", tags[1], "Ti-6Al-4V", f"{T}°C, ±1.2%, half-life", read_xy(d / fn2),
                            cycle(e, s, wf, k), r"Cycle $N_f/2$", box, "stab"))
    log(f"  Ti-6Al-4V done ({time.time() - t0:.0f} s)")
    # ------------------------------------------------------------------ Waspaloy (Yeom et al. 2001), Fig. 9
    d = vdir("validation_214")

    def wasp(T, ea, R, nc=500):
        fmx, fmn = (2 * ea, 0.0) if R == 0 else (ea, -ea)
        wf = Waveform(fmx, fmn, nc, 1.0 * (fmx - fmn), 0.002 if T == 350 else 0.005)
        e, s = simulate(S[("Waspaloy", T)], wf, E_MPa=CARDS[("Waspaloy", T)][0] * 1000.0)
        n1 = wf.lead + (wf.L // 2 + 1 if R == 0 else wf.L)
        return wf, e, s, (e[:n1], s[:n1]), cycle(e, s, wf, nc)

    for fig_tags, T, R, f1, f2, cond, extra in (
            (("a", "a"), 600, -1, "Fig3a_600C_de1.0.csv", "Fig3b_600C_de1.0.csv", "600°C, R = −1, Δε = 1%",
             [r"$\Delta\varepsilon$ = 1%"]),
            (("b", "b"), 650, -1, "Fig8_650C_N1.csv", "Fig8_650C_stab.csv", "650°C, R = −1, εa = 0.5%",
             [r"$\varepsilon_a$ = 0.5%"]),
            (("c", "d"), 500, 0, "Fig5a_500C_de1.0.csv", "Fig5b_500C_de1.0.csv", "500°C, R = 0, Δε = 1%",
             [r"$\Delta\varepsilon$ = 1%"]),
            (("e", "f"), 650, 0, "Fig9_650C_N1.csv", "Fig9_650C_stab.csv", "650°C, R = 0, ε = 0–1%",
             [r"$\varepsilon$ = 0…1%"])):
        wf, e, s, first, stab = wasp(T, 0.005, R)
        if not np.all(np.isfinite(s)) or np.abs(s).max() > 5000:
            raise RuntimeError(f"Waspaloy {T}°C R={R}: integration diverged")
        # Yeom Figs. 3 and 5 give the rate as Δε per second; Figs. 8 and 9 (650°C) as 1×10⁻² s⁻¹
        box = box_text(T, rate_text(0.01) if T == 650 else r"$\Delta\varepsilon$/1 s", extra)
        P.append(loop_panel("9", fig_tags[0], "Waspaloy", cond + ", first cycle", read_xy(d / f1), first, "Cycle 1",
                            box, "first"))
        P.append(loop_panel("9", fig_tags[1], "Waspaloy", cond + ", stabilized", read_xy(d / f2), stab, "Cycle 500",
                            box, "stab"))
        P[-1]["exp_label"] = "Stabilized"
    if not loops_only:
        for T, part in ((350, "a"), (650, "b")):
            wf, e, s, _, _ = wasp(T, 0.005, -1, 1500)
            N, smax, smin = cycle_peaks(s, wf)
            P.append(hist_panel(None, f"Yeom 4({part})", "Waspaloy", f"{T}°C, ±0.5%, peak stresses",
                                [("max", read_xy(d / f"Fig4{part}_{T}C_max.csv"), (N, smax)),
                                 ("min", read_xy(d / f"Fig4{part}_{T}C_min.csv"), (N, smin))],
                                box_text(T, r"$\Delta\varepsilon$/1 s"), log_x=True))
    log(f"  Waspaloy done ({time.time() - t0:.0f} s)")
    # ------------------------------------------------------------------ 2024-T3 (Li et al. 2021), Fig. 10
    d = vdir("validation_C")
    for tags, fmn, nc, f1, f2, fa, cond, extra in (
            ("ab", -0.01, 14, "Fig6_first.csv", "Fig6_stab.csv", "Fig7_N_vs_stressAmp.csv", "±1%",
             [r"$\varepsilon_a$ = 1%"]),
            ("cd", -0.005, 17, "Fig8_first.csv", "Fig8_stab.csv", "Fig9_N_vs_stressAmp.csv", "−0.5/+1%",
             [r"$\varepsilon$ = −0.5…1%"])):
        wf = Waveform(0.01, fmn, nc, 1e-3, 0.02)
        e, s = simulate(S[("2024-T3", 20)], wf, E_MPa=73.1e3, viscous=False)
        x1, y1 = read_xy(d / f1)
        x2, y2 = read_xy(d / f2)
        box = "\n".join([r"$T$ = 20°C", r"$\dot{\varepsilon}$ not reported"] + extra)
        P.append(loop_panel("10", tags[0], "2024-T3", cond + ", first cycle", (x1 * 100, y1), first_cycle(e, s, wf),
                            "Cycle 1", box, "first"))
        P.append(loop_panel("10", tags[1], "2024-T3", cond + ", stabilized", (x2 * 100, y2), cycle(e, s, wf, nc),
                            f"Cycle {nc}", box, "stab"))
        if not loops_only:
            N, smax, smin = cycle_peaks(s, wf)
            P.append(hist_panel(None, f"Li 2021 {cond}", "2024-T3", cond + ", stress amplitude",
                                [("amp", read_xy(d / fa), (N, 0.5 * (smax - smin)))], box))
    log(f"  2024-T3 done ({time.time() - t0:.0f} s)")
    # ------------------------------------------------------------------ IN718 (Sun and Yuan 2019), Figs. 11 and 12
    d = vdir("validation_D")
    for T, tags in ((300, "ab"), (550, "cd"), (650, "ef")):
        wf = Waveform(0.01, -0.01, 200, 2e-3, 0.02)
        e, s = simulate(S[("IN718", T)], wf, E_MPa=CARDS[("IN718", T)][0] * 1000.0)
        box = box_text(T, rate_text(2e-3), [r"$\varepsilon_a$ = 1%"])
        P.append(loop_panel("11", tags[0], "IN718", f"{T}°C, ±1%, first cycle", read_xy(d / f"Fig6a_{T}C_N1.csv"),
                            first_cycle(e, s, wf), "Cycle 1", box, "first"))
        if not loops_only:
            N, smax, smin = cycle_peaks(s, wf)
            P.append(hist_panel("11", tags[1], "IN718", f"{T}°C, ±1%",
                                [("max", read_xy(d / f"Fig7_{T}C_smax.csv"), (N, smax)),
                                 ("min", read_xy(d / f"Fig7_{T}C_smin.csv"), (N, smin))], box))
    rows_T = [(T, S[("IN718", T)], CARDS[("IN718", T)][0] * 1000.0) for T in (300, 650)]
    zn = dict(zip(("Z", "n"), tlc_Zn(475.0)))
    for (tag, phase, n_half, n_run), tags in zip(TMF_CASES, ("ab", "cd", "ef")):
        wf = Waveform(0.01, -0.01, n_run, 2.22e-4, 0.06)
        n0, nh = wf.lead - 1, wf.L // 2
        th = np.concatenate((0.5 * np.pi * np.arange(n0 + 1) / n0,
                             0.5 * np.pi + np.pi * np.arange(1, wf.L * wf.nc + 1) / nh))
        Th = 475.0 + 175.0 * (2.0 / np.pi) * np.arcsin(np.sin(th + np.radians(phase)))
        e, s = simulate(zn, wf, T_hist=Th, rows_T=rows_T)
        if not np.all(np.isfinite(s)) or np.abs(s).max() > 5000:
            raise RuntimeError(f"IN718 TMF {tag}: integration diverged")
        lab = tag.rstrip("°")
        box = "\n".join([r"$T$ = 300…650°C", r"$\dot{\varepsilon}$ = " + rate_text(2.22e-4), r"$\varepsilon_a$ = 1%",
                         tag])
        P.append(loop_panel("12", tags[0], "IN718", f"TMF {tag}, 300↔650°C, ±1%, half-life",
                            closed(*read_xy(d / f"Fig11a_TMF_{lab}_halflife.csv")), cycle(e, s, wf, n_half),
                            f"Cycle {n_half}", box, "stab"))
        if not loops_only:
            N, smax, smin = cycle_peaks(s, wf)
            P.append(hist_panel("12", tags[1], "IN718", f"TMF {tag}",
                                [("max", read_xy(d / f"Fig11b_TMF_{lab}_smax.csv"), (N, smax)),
                                 ("min", read_xy(d / f"Fig11b_TMF_{lab}_smin.csv"), (N, smin))], box, log_x=True))
        log(f"  IN718 TMF {tag} done ({time.time() - t0:.0f} s)")
    # ------------------------------------------------------------------ 34CrNiMo6 (Bartošák 2021), Figs. 13 and 14
    d = vdir("validation_A")
    ch = S[("34CrNiMo6", 550)]
    for ea, nc, k, tags, f1, f2 in ((0.006, 402, 300, "ab", "Fig3c_N1_ea0p6.csv", "Fig3c_N300_ea0p6.csv"),
                                    (0.007, 381, 200, "cd", "Fig3d_N1_ea0p7.csv", "Fig3d_N200_ea0p7.csv")):
        wf = Waveform(ea, -ea, nc, 1e-3, 0.02)
        e, s = simulate(ch, wf, E_MPa=157.125e3)
        x1, y1 = read_xy(d / f1)
        x2, y2 = closed(*read_xy(d / f2))
        box = box_text(550, rate_text(1e-3), [rf"$\varepsilon_a$ = {ea * 100:g}%"])
        P.append(loop_panel("13", tags[0], "34CrNiMo6", f"550°C, εa = {ea * 100:g}%, first cycle", (x1 * 100, y1),
                            first_cycle(e, s, wf, to_zero=True), "Cycle 1", box, "first"))
        P.append(loop_panel("13", tags[1], "34CrNiMo6", f"550°C, εa = {ea * 100:g}%, stabilized", (x2 * 100, y2),
                            cycle(e, s, wf, k), f"Cycle {k}", box, "stab"))
        if not loops_only:
            N, smax, smin = cycle_peaks(s, wf)
            tagp = {0.006: "0p6", 0.007: "0p7"}[ea]
            P.append(hist_panel(None, f"Bartošák 2(b) {ea * 100:g}%", "34CrNiMo6", f"εa = {ea * 100:g}%",
                                [("max", read_xy(d / f"Fig2b_ea{tagp}_smax.csv"), (N / A_NF[ea], smax)),
                                 ("min", read_xy(d / f"Fig2b_ea{tagp}_smin.csv"), (N / A_NF[ea], smin))], box,
                                xlabel=r"$N/N_f$"))
    wf = Waveform(0.006, -0.006, 100, 1e-3, 0.02, dwell_max=600.0, first_hold=True)
    e, s = simulate(ch, wf, E_MPa=157.125e3, creep=A_CREEP)
    x1, y1 = read_xy(d / "Fig5c_N1_ea0p6.csv")
    x2, y2 = read_xy(d / "Fig5c_stab_ea0p6.csv")
    box = box_text(550, rate_text(1e-3), [r"$\varepsilon_a$ = 0.6%", r"$t_{\mathrm{dwell}}$ = 600 s"])
    P.append(loop_panel("14", "a", "34CrNiMo6", "550°C, εa = 0.6%, 600 s dwell, first cycle", (x1 * 100, y1),
                        first_cycle(e, s, wf, to_zero=True), "Cycle 1", box, "first"))
    P.append(loop_panel("14", "b", "34CrNiMo6", "550°C, εa = 0.6%, 600 s dwell, stabilized", (x2 * 100, y2),
                        cycle(e, s, wf, 100), "Cycle 100", box, "stab"))
    if not loops_only:
        hold = (np.abs(np.diff(e)) < 1e-12) & (np.abs(e[1:] - wf.Fmx) < 1e-9)
        starts = np.flatnonzero(hold & ~np.r_[False, hold[:-1]])
        for kk, tag, fn, when in ((1, "c", "Fig6c_N1_ea0p6.csv", "first cycle"),
                                  (100, "d", "Fig6c_N100_ea0p6.csv", "late cycle")):
            i = int(starts[kk - 1])
            j = i
            while j < hold.size and hold[j]:
                j += 1
            t = np.cumsum(hold_fractions()[: j - i]) * wf.dmax
            P.append(dict(fig="14", tag=tag, mat="34CrNiMo6", cond=f"550°C, εa = 0.6%, 600 s dwell relaxation, {when}",
                          type="relax", box=box, cyc=f"Cycle {kk}",
                          exp=[dict(x=read_xy(d / fn)[0], y=read_xy(d / fn)[1])],
                          model=[dict(x=t, y=s[i + 1:j + 1] - s[i])]))
    log(f"  34CrNiMo6 done ({time.time() - t0:.0f} s)")
    return dict(panels=P, sets=S)


# ---------------------------------------------------------------------------------------------- error measures
def err_peak(ex, mo):
    """Eq. (9): summed peak error over the measured stress range (%)."""
    ey, my = np.asarray(ex["y"]), np.asarray(mo["y"])
    return float((abs(my.max() - ey.max()) + abs(my.min() - ey.min())) / (ey.max() - ey.min()) * 100)


def err_shape(ex, mo):
    """Eq. (10): mean stress difference at the same strain on the branch loaded in the same direction (%)."""
    exx, ey = np.asarray(ex["x"], float), np.asarray(ex["y"], float)
    mx, my = np.asarray(mo["x"], float), np.asarray(mo["y"], float)
    De, Ds = exx.max() - exx.min(), ey.max() - ey.min()
    x0, x1, y0, y1 = mx[:-1], mx[1:], my[:-1], my[1:]
    sd = np.sign(x1 - x0)
    v = []
    for i in range(len(exx)):
        a, c = max(i - 1, 0), min(i + 1, len(exx) - 1)
        dd = exx[c] - exx[a]
        ed = 0 if abs(dd) < 0.02 * De else np.sign(dd)
        if ed == 0:
            continue
        sel = (sd == ed) & (np.minimum(x0, x1) <= exx[i]) & (np.maximum(x0, x1) >= exx[i])
        if not sel.any():
            continue
        t = (exx[i] - x0[sel]) / (x1[sel] - x0[sel])
        v.append(np.min(np.abs(y0[sel] + t * (y1[sel] - y0[sel]) - ey[i])))
    return float(np.mean(v) / Ds * 100)


def err_curve(ex, mo, log_x=False):
    """Stress-cycle and stress-time curves: mean absolute difference over the measured range / mean |measured|."""
    tx, ty = np.asarray(mo["x"], float), np.asarray(mo["y"], float)
    o = np.argsort(tx)
    tx, ty = tx[o], ty[o]
    xs, ys = np.asarray(ex["x"], float), np.asarray(ex["y"], float)
    m = (xs >= tx.min()) & (xs <= tx.max())
    if log_x:
        yp = np.interp(np.log(xs[m]), np.log(tx), ty)
    else:
        yp = np.interp(xs[m], tx, ty)
    return float(np.mean(np.abs(yp - ys[m])) / np.mean(np.abs(ys[m])) * 100)


def err_relax(ex, mo):
    tx, ty = np.asarray(ex["x"], float), np.asarray(ex["y"], float)
    mx, my = np.asarray(mo["x"], float), np.asarray(mo["y"], float)
    o = np.argsort(mx)
    return float(np.mean(np.abs(np.interp(tx, mx[o], my[o]) - ty)) / np.mean(np.abs(ty)) * 100)


def score(V):
    """Table 12 rows for the paper panels."""
    rows = []
    for p in V["panels"]:
        if p["fig"] is None:
            continue
        lab = f"{p['fig']}({p['tag']})"
        if p["type"] == "loop":
            rows.append(dict(panel=lab, material=p["mat"], condition=p["cond"], kind=p["kind"],
                             e=err_peak(p["exp"][0], p["model"][0]), es=err_shape(p["exp"][0], p["model"][0])))
        elif p["type"] == "hist":
            for ex, mo in zip(p["exp"], p["model"]):
                rows.append(dict(panel=lab, material=p["mat"], condition=f"{p['cond']}, σ{ex['name']} vs N",
                                 kind="history", e=err_curve(ex, mo, p["log_x"]), es=float("nan")))
        else:
            rows.append(dict(panel=lab, material=p["mat"], condition=p["cond"], kind="relax",
                             e=err_relax(p["exp"][0], p["model"][0]), es=float("nan")))
    return rows


def peak_pairs(V):
    """Measured and predicted peaks of every loop and every recorded cycle (Fig. 3b)."""
    pts = []
    for p in V["panels"]:
        if p["type"] == "loop":
            ex, mo = p["exp"][0], p["model"][0]
            pts += [(max(ex["y"]), max(mo["y"]), "loop"), (min(ex["y"]), min(mo["y"]), "loop")]
    for p in V["panels"]:
        if p["type"] != "hist":
            continue
        for ex, mo in zip(p["exp"], p["model"]):
            tx, ty = np.asarray(mo["x"], float), np.asarray(mo["y"], float)
            o = np.argsort(tx)
            tx, ty = tx[o], ty[o]
            for x, y in zip(ex["x"], ex["y"]):
                if x < tx.min() or x > tx.max():
                    continue
                yp = np.interp(np.log(x), np.log(tx), ty) if p["log_x"] else np.interp(x, tx, ty)
                pts.append((float(y), float(yp), "history"))
    return [q for q in pts if abs(q[1]) < 1e5]


# =====================================================================================================================
# 6. Learner comparison, explanation, learning curves, uncertainty (Sections 5 to 7)
# =====================================================================================================================
SYMBOL = {"σ0": "σ0", "Q": "Q∞", "b": "b", "C1": "C1", "γ1": "γ1", "C2": "C2", "γ2": "γ2", "C3": "C3", "γ3": "γ3"}
# Correlation method of reference [42] (source-out coefficients), compared in Table 5
TDC = dict(s0=(0.733267404300096, 22.06363081956194), Q=(121.07839320935132, -152.11730015665174),
           C1=(29.41389532999121, 70740.60633693237), C2=(38.09584146447277, 27253.74321724344),
           C3=(17.399267065314007, 2034.6358960069751), R1=(0.14859281902045182, 1.0698800122516472),
           R2=(0.1681128282811256, 26.71963000140008), R3=(0.155712, 5.69868), AEL=1.0605, QREF=45.58500000000001,
           SUF=1.0192)


def tdc_set(E_GPa, sy, su, EL):
    """Hardening set of the tensile correlations of reference [42]."""
    c = TDC
    E = float(E_GPa) * 1000.0
    s0 = c["s0"][0] * sy + c["s0"][1]
    Q = c["Q"][0] * (su / sy) + c["Q"][1]
    p_m = float(EL) / 100.0 - s0 / E
    b = c["AEL"] / p_m if p_m > 1e-6 else float("nan")
    C = [max(c[f"C{i}"][0] * sy + c[f"C{i}"][1], 1e3 if i < 3 else 1e2) for i in (1, 2, 3)]
    R = [max(c[f"R{i}"][0] * su + c[f"R{i}"][1], 5.0) for i in (1, 2, 3)]
    g = [C[i] / R[i] for i in range(3)]
    room = c["SUF"] * su + min(0.0, Q - c["QREF"]) - s0 - Q
    f = 1.0 if room <= 0 else min(max(room / sum(R), 0.15), 1.5)
    C = [v * f for v in C]
    return dict(sigma_0_yield=s0, Q_iso=Q, b_iso=b, C1=C[0], gamma1=g[0], C2=C[1], gamma2=g[1], C3=C[2], gamma3=g[2])


def training_sets(b):
    """Per target: the rows used for cross-validation (Table 3) with their features, labels and sources."""
    D = {}
    for j, (nm, _, key, ul) in enumerate(PARAM_SPEC):
        tr = b["rows"][key]
        D[nm] = dict(X=b["X"][tr], y=b["Y"][tr, j], g=b["refs"][tr].astype(str), ul=ul, key=key,
                     params=b["info"][key]["params"])
    return D


def learner_comparison(b):
    """Table 5 (random five-fold) and its publication-grouped counterpart."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    def learners(p):
        sc = lambda m: TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), m),  # noqa: E731
                                                  transformer=StandardScaler())
        return {"Training mean": None, "Ridge regression": sc(Ridge(alpha=1.0)),
                "Nearest neighbors": sc(KNeighborsRegressor(n_neighbors=5, weights="distance")),
                "Random forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=0),
                "SVR": sc(SVR(C=3.0, epsilon=0.05)),
                "Neural network": sc(MLPRegressor(hidden_layer_sizes=(32, 32), alpha=1e-2, max_iter=3000,
                                                  early_stopping=True, random_state=0)),
                "TLC model (XGBoost)": make_model(p, random_state=0)}

    out = {}
    for nm, d in training_sets(b).items():
        X, y, g, ul, p = d["X"], d["y"], d["g"], d["ul"], d["params"]
        z = to_space(y, ul)
        res = {}
        for proto, seeds in (("random", (0, 1, 2)), ("grouped", (0,))):
            for name in learners(p):
                sc = []
                for s in seeds:
                    sp = (KFold(5, shuffle=True, random_state=s).split(X) if proto == "random"
                          else GroupKFold(5).split(X, y, groups=g))
                    oof = np.zeros(len(y))
                    for tr, te in sp:
                        if name == "Training mean":
                            oof[te] = z[tr].mean()
                        else:
                            m = learners(p)[name]
                            m.fit(X[tr], z[tr])
                            oof[te] = m.predict(X[te])
                    sc.append(r2_score(y, from_space(oof, ul)))
                res[(proto, name)] = float(np.mean(sc))
        pred = np.array([tdc_set(*row[:4])[d["key"]] for row in X])
        ok = np.isfinite(pred)
        res[("fixed", "Correlation method [42]")] = float(r2_score(y[ok], pred[ok]))
        out[nm] = res
        log(f"  learners {nm}: " + ", ".join(f"{k[1][:8]} {v:.2f}" for k, v in res.items() if k[0] != "grouped"))
    return out


def shap_shares(b):
    """Figure 6: mean |Shapley contribution| per input (TreeSHAP of the deployed regressors) and the trend sign."""
    import xgboost as xgb
    out = {}
    for nm, d in training_sets(b).items():
        m = make_model(d["params"], random_state=0).fit(d["X"], to_space(d["y"], d["ul"]))
        if d["params"] == "median":
            c = np.zeros_like(d["X"], dtype=float)
        else:
            c = m.get_booster().predict(xgb.DMatrix(d["X"]), pred_contribs=True)[:, :-1]
        ma = np.abs(c).mean(0)
        share = ma / ma.sum() if ma.sum() > 0 else np.full(ma.shape, np.nan)
        sign = [float(np.sign(np.corrcoef(d["X"][:, k], c[:, k])[0, 1])) if np.std(c[:, k]) > 0 else 0.0
                for k in range(c.shape[1])]
        out[nm] = dict(share=share, sign=np.array(sign))
    return out


def learning_curves(b, fractions=(0.2, 0.4, 0.6, 0.8, 1.0)):
    """Figure 7: out-of-fold R² against the share of training records."""
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold, KFold
    LC = {}
    for nm, d in training_sets(b).items():
        X, y, g, ul, p = d["X"], d["y"], d["g"], d["ul"], d["params"]
        z = to_space(y, ul)
        for proto in ("random", "grouped"):
            for f in fractions:
                sc = []
                for s in (0, 1, 2):
                    rng = np.random.default_rng(s)
                    oof = np.full(len(y), np.nan)
                    sp = (list(KFold(5, shuffle=True, random_state=s).split(X)) if proto == "random"
                          else list(GroupKFold(5).split(X, y, groups=g)))
                    for tr, te in sp:
                        if proto == "random":
                            sub = tr if f == 1 else rng.choice(tr, int(round(f * len(tr))), replace=False)
                        else:
                            G = np.unique(g[tr])
                            kg = G if f == 1 else rng.choice(G, max(2, int(round(f * len(G)))), replace=False)
                            sub = tr[np.isin(g[tr], kg)]
                        m = make_model(p, random_state=0).fit(X[sub], z[sub])
                        oof[te] = m.predict(X[te])
                    sc.append(r2_score(y, from_space(oof, ul)))
                LC[(nm, proto, f)] = float(np.mean(sc))
    return LC


def uncertainty(b):
    """Section 7: 5-95 percent quantile intervals, raw and split-conformal, under random five-fold CV."""
    from sklearn.model_selection import KFold
    out = {}
    for nm, d in training_sets(b).items():
        X, y, ul, p = d["X"], d["y"], d["ul"], d["params"]
        z = to_space(y, ul)
        res = {}
        for mode in ("raw", "conformal"):
            cov, wid = [], []
            for s in (0, 1, 2):
                lo, hi = np.zeros(len(y)), np.zeros(len(y))
                rng = np.random.default_rng(s)
                for tr, te in KFold(5, shuffle=True, random_state=s).split(X):
                    m = make_quantile_model(p, [0.05, 0.95], random_state=0)
                    if mode == "raw":
                        m.fit(X[tr], z[tr])
                        pr = m.predict(X[te])
                        lo[te], hi[te] = np.minimum(pr[:, 0], pr[:, 1]), np.maximum(pr[:, 0], pr[:, 1])
                    else:
                        cal = rng.choice(tr, len(tr) // 4, replace=False)
                        fit = np.setdiff1d(tr, cal)
                        m.fit(X[fit], z[fit])
                        pc = m.predict(X[cal])
                        l, h = np.minimum(pc[:, 0], pc[:, 1]), np.maximum(pc[:, 0], pc[:, 1])
                        sc = np.maximum(l - z[cal], z[cal] - h)
                        n = len(cal)
                        q = np.quantile(sc, min(1, np.ceil((n + 1) * 0.9) / n))
                        pt = m.predict(X[te])
                        lo[te] = np.minimum(pt[:, 0], pt[:, 1]) - q
                        hi[te] = np.maximum(pt[:, 0], pt[:, 1]) + q
                L, H = from_space(lo, ul), from_space(hi, ul)
                cov.append(np.mean((y >= L) & (y <= H)))
                wid.append(np.median(H - L) if nm in ("σ0", "Q") else np.median(H / np.maximum(L, 1e-9)))
            res[mode] = (float(np.mean(cov)), float(np.mean(wid)))
        out[nm] = res
    return out


def boosting_curve(b):
    """Figure 3(a): training and out-of-fold RMSE of the initial yield stress against the number of trees."""
    from sklearn.model_selection import KFold
    d = training_sets(b)["σ0"]
    X, y, p = d["X"], d["y"], d["params"]
    tr_c, va_c = [], []
    for s in (0, 1, 2):
        for a, c in KFold(5, shuffle=True, random_state=s).split(X):
            m = xgb_model({**p, "n_estimators": 800}, eval_metric="rmse")
            m.fit(X[a], y[a], eval_set=[(X[a], y[a]), (X[c], y[c])], verbose=False)
            r = m.evals_result()
            tr_c.append(r["validation_0"]["rmse"])
            va_c.append(r["validation_1"]["rmse"])
    return np.mean(tr_c, 0), np.mean(va_c, 0)


# =====================================================================================================================
# 7. Completeness scenarios (Section 5, Figure 4) and field availability (Table 1)
# =====================================================================================================================
RAW_COLS = dict(T="Temp. (°C)", E="E (GPa)", sy="Yield Stress (MPa)", su="σu (MPa)", EL="EL%", s0="σ0,chab (MPa)",
                Q="Q (MPa)", b="b", C1="C1 (MPa)", g1="γ1", C2="C2 (MPa)", g2="γ2", C3="C3 (MPa)", g3="γ3")
RT_PAT = re.compile(r"room[\s-]?temp|\bRT\b|ambient\s+temp|ambient\s+condition", re.I)
DEG_PAT = re.compile(r"(-?\d{1,4}(?:\.\d+)?)\s*(?:°|º|deg\.?\s*)\s*C", re.I)


def to_num(v):
    """Cell to float; 'a–b' ranges become their midpoint."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.number)):
        return float(v)
    s = str(v).strip().replace("−", "-").replace(",", "")
    if s in {"-", "—", "–", "", "nan", "n/a", "na", "none", "NaN"}:
        return np.nan
    m = re.match(r"^\s*(-?\d+\.?\d*)\s*(?:–|—|to|~|±?-)\s*(-?\d+\.?\d*)\s*$", s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0
    m = re.search(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", s)
    return float(m.group(0)) if m else np.nan


def recover_temperature(raw):
    """Printed temperature, else room temperature (22°C) or one unambiguous temperature in the provenance text."""
    T = raw[RAW_COLS["T"]].map(to_num)
    txt = (raw["Calibration (φ̄%)"].astype(str) + " || " + raw["Load Protocols"].astype(str) + " || "
           + raw["Title"].astype(str))
    ht = raw["Heat Treatment"].astype(str)
    for i in raw.index:
        if np.isfinite(T[i]):
            continue
        t = txt[i]
        if RT_PAT.search(t):
            T[i] = 22.0
            continue
        vals = {v for v in (float(x) for x in DEG_PAT.findall(t)) if -273 < v <= 1400}
        if len(vals) == 1:
            v = vals.pop()
            if f"{v:g}" not in ht[i]:
                T[i] = v
    return T


def load_frame(db=None):
    import pandas as pd
    raw = pd.read_excel(db or CFG["db"])
    d = pd.DataFrame(index=raw.index)
    d["paper"], d["reference"] = raw["Paper #"], raw["Reference"].astype(str).str.strip()
    for k, col in RAW_COLS.items():
        if k != "T":
            d[k] = raw[col].map(to_num)
    d["T_printed"] = raw[RAW_COLS["T"]].map(to_num)
    d["T"] = recover_temperature(raw)
    return d


def field_availability(db=None):
    """Table 1."""
    d = load_frame(db)
    n = len(d)
    rows = [("Elastic modulus, E", "GPa", d.E), ("Yield strength, σy", "MPa", d.sy),
            ("Ultimate tensile strength, σu", "MPa", d.su), ("Elongation to failure, EL", "%", d.EL),
            ("Test temperature, T (as printed)", "°C", d.T_printed), ("Test temperature, T (after recovery)", "°C", d["T"]),
            ("Initial yield stress, σ0", "MPa", d.s0), ("Isotropic saturation magnitude, Q∞", "MPa", d.Q),
            ("Isotropic saturation rate, b", "−", d.b)]
    out = [(f, u, int(c.notna().sum()), c.notna().sum() / n) for f, u, c in rows]
    for i, (f, u) in enumerate((("First back stress, C1 and γ1", "MPa, −"), ("Second back stress, C2 and γ2", "MPa, −"),
                                ("Third back stress, C3 and γ3", "MPa, −")), start=1):
        c = d[f"C{i}"].notna() & d[f"g{i}"].notna()
        out.append((f, u, int(c.sum()), c.sum() / n))
    return out


SCEN_KEY = dict(s0="sigma_0_yield", Q="Q_iso", b="b_iso", C1="C1", g1="gamma1", C2="C2", g2="gamma2", C3="C3",
                g3="gamma3")


def scenarios(b, db=None):
    """Figure 4: mean out-of-fold R² of six completeness scenarios on the physically valid training-source rows.

    Every target keeps the setting chosen for it by the grouped selection of Section 4 (the training median for the
    first two back-stress pairs); targets with fewer than 25 rows after the 1.5 × IQR fence are skipped."""
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold, KFold
    d = load_frame(db)
    bad = ((d.sy.notna() & (d.sy <= 0)) | (d.s0.notna() & (d.s0 <= 0)) | (d.EL.notna() & ((d.EL <= 0) | (d.EL > 100)))
           | (d.su.notna() & d.sy.notna() & (d.su < d.sy)) | (d.E.notna() & ((d.E < 10) | (d.E > 450)))
           | (d.C1.notna() & (d.C1 <= 0)) | (d.C2.notna() & (d.C2 <= 0)) | (d.C3.notna() & (d.C3 <= 0))
           | (d.g1.notna() & (d.g1 < 0)) | (d.g2.notna() & (d.g2 < 0)) | (d.g3.notna() & (d.g3 < 0))
           | (d.b.notna() & (d.b <= 0)))
    n_phys = int((~bad).sum())
    d = d[~bad & ~d.reference.isin(set(b["test_refs"]) | VALIDATION_SOURCES)].copy()
    d["r1"], d["r2"] = d.su / d.sy, d.su - d.sy
    d["r3"], d["r4"] = d.sy / (d.E * 1000.0), d.su * (1 + d.EL / 100.0)
    feats = ["E", "sy", "su", "EL", "T", "r1", "r2", "r3", "r4"]
    p3, p2, p1 = ["s0", "Q", "b", "C1", "g1", "C2", "g2", "C3", "g3"], ["s0", "Q", "b", "C1", "g1", "C2", "g2"], \
        ["s0", "Q", "b", "C1", "g1"]
    has = lambda cols: d[cols].notna().all(axis=1)  # noqa: E731
    meas, full = has(["E", "sy", "su"]), has(["E", "sy", "su", "EL"])
    S = {"Raw database": (d, p3), "Complete, 3 back stresses": (d[has(p3)], p3),
         "3 back stresses + measured": (d[has(p3) & meas], p3), "+ elongation (fully measured)": (d[has(p3) & full], p3),
         "2 back stresses + measured": (d[has(p2) & meas], p2), "1 back stress + measured": (d[has(p1) & meas], p1)}
    out = []
    for cv in ("random", "grouped"):
        for name, (sub, params) in S.items():
            r2s = []
            for t in params:
                lg = t in ("b", "C1", "g1", "C2", "g2", "C3", "g3")
                s = sub[sub[t].notna()]
                if len(s) < 25:
                    continue
                v = slog(s[t].values) if lg else s[t].values
                q1, q3 = np.quantile(v, 0.25), np.quantile(v, 0.75)
                s = s[(v >= q1 - 1.5 * (q3 - q1)) & (v <= q3 + 1.5 * (q3 - q1))]
                if len(s) < 25:
                    continue
                X, y, gr = s[feats].astype(float).values, s[t].astype(float).values, s["paper"].values
                z = slog(y) if lg else y
                folds = (list(KFold(5, shuffle=True, random_state=SEED).split(X)) if cv == "random"
                         else list(GroupKFold(n_splits=min(5, len(set(gr)))).split(X, groups=gr)))
                pred = np.full(len(y), np.nan)
                for tr, te in folds:
                    if len(tr) < 10 or len(te) < 1:
                        continue
                    m = make_model(b["info"][SCEN_KEY[t]]["params"])
                    m.fit(X[tr], z[tr])
                    pred[te] = m.predict(X[te])
                k = ~np.isnan(pred)
                if k.sum() < 10:
                    continue
                yp = np.clip(sexp(pred[k]) if lg else pred[k], y.min(), y.max())
                r2s.append(r2_score(y[k], yp))
            out.append(dict(cv=cv, scenario=name, records=len(sub), publications=int(sub.paper.nunique()),
                            mean_r2=float(np.mean(r2s))))
        log(f"  scenarios {cv} done")
    return out, n_phys


# =====================================================================================================================
# 8. Figures
# =====================================================================================================================
NAVY, GREEN, GREY, LIGHT = "#1f3b73", "#6ab187", "#7f7f7f", "#e8eef6"
SYM_TEX = {"σ0": r"$\sigma_0$", "Q": r"$Q_\infty$", "b": r"$b$", "C1": r"$C_1$", "γ1": r"$\gamma_1$", "C2": r"$C_2$",
           "γ2": r"$\gamma_2$", "C3": r"$C_3$", "γ3": r"$\gamma_3$"}
MPA = {"σ0", "Q", "C1", "C2", "C3"}
DPI = 450


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 12, "mathtext.fontset": "stix", "axes.unicode_minus": True, "axes.edgecolor": "k",
        "axes.linewidth": 0.9, "axes.grid": True, "grid.color": "#dcdcdc", "grid.linestyle": "-",
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.fancybox": True, "savefig.facecolor": "white"})
    return plt


def db_style(plt):
    return plt.rc_context({"xtick.direction": "out", "ytick.direction": "out", "xtick.top": False,
                           "ytick.right": False})


def minus(s):
    return s.replace("-", "−")


def fig1_workflow(path):
    """Figure 1: tensile-learned workflow."""
    plt = plt_setup()
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
    FW, H, LW, GAP = 5.9, 7.45, 1.2, 0.30
    fig = plt.figure(figsize=(FW, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, FW), ylim=(0, H))
    ax.axis("off")

    def arrow(p, q):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45", lw=LW,
                                                        color="k", shrinkA=0, shrinkB=0))

    def box(cx, top, w, h, text, kind="square"):
        x0, y0 = cx - w / 2, top - h
        if kind == "round":
            ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec="k",
                                        lw=LW))
        elif kind == "para":
            s = 0.18
            ax.add_patch(Polygon([(x0 + s, top), (x0 + w + s, top), (x0 + w - s, y0), (x0 - s, y0)], closed=True,
                                 fc="white", ec="k", lw=LW))
        else:
            ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec="k", lw=LW))
        ax.text(cx, top - h / 2, text, ha="center", va="center", multialignment="center", linespacing=1.3, fontsize=11)
        return y0

    cx, bw, y = 2.45, 3.3, H - 0.1

    def nxt(y):
        arrow((cx, y), (cx, y - GAP))
        return y - GAP
    y = nxt(box(cx, y, 0.9, 0.34, "Start", "round"))
    y = nxt(box(cx, y, bw, 0.58, "Tensile input\n" r"$E$, $\sigma_y$, $\sigma_u$, $EL$ (no $T$)", "para"))
    y = nxt(box(cx, y, bw, 0.58, "Engineered features\n"
                r"$\sigma_u/\sigma_y$, $\sigma_u-\sigma_y$, $\sigma_y/E$, $\sigma_u(1+EL/100)$"))
    y = nxt(box(cx, y, bw, 0.58, "TLC (XGBoost)\none predictor per hardening parameter"))
    y = nxt(box(cx, y, bw, 0.58, "Post-processing\n" r"$\Sigma X_\infty$ lift, $\gamma$ ladder, $Q_\infty$ bounds"))
    y = nxt(box(cx, y, bw, 0.58, "Hardening set\n" r"$\sigma_0$, $Q_\infty$, $b$, $C_i$, $\gamma_i$", "para"))
    top = y
    y = box(cx, y, bw, 0.58, "Return mapping\n" r"rate-independent, or Norton with $Z$, $n$")
    box(5.06, top - 0.01, 1.15, 0.60, "Loading\n" r"$\Delta\varepsilon$, $\dot{\varepsilon}$, $N$, $T$", "para")
    arrow((5.06 - 0.575, top - 0.29), (cx + bw / 2, top - 0.29))
    y = nxt(y)
    y = nxt(box(cx, y, bw, 0.58, "Output: cyclic response\n"
                r"$\sigma$–$\varepsilon$ loops, $\sigma_{\max}$ and $\sigma_{\min}$ against $N$", "para"))
    box(cx, y, 0.9, 0.34, "Stop", "round")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig2_distributions(b, path):
    """Figure 2: the nine labels of the 382-record pool, best-fit density (lognormal, gamma, Weibull or normal by KS),
    median and 5th-95th percentiles, on logarithmic axes."""
    plt = plt_setup()
    from scipy import stats
    Y = np.asarray(b["Y"], float)
    fams = {"lognormal": stats.lognorm, "gamma": stats.gamma, "Weibull": stats.weibull_min, "normal": stats.norm}

    def fmt(x):
        if x == 0:
            return "0"
        r = float(f"{x:.3g}")
        return minus(f"{r:,.0f}" if abs(r) >= 100 else f"{r:.3g}")

    with db_style(plt):
        fig, axs = plt.subplots(3, 3, figsize=(10, 9.6))
        for ax, (j, (nm, *_)) in zip(axs.flat, enumerate(PARAM_SPEC)):
            raw = Y[:, j]
            raw = raw[np.isfinite(raw)]
            third = nm in ("C3", "γ3")
            n_off = int(np.sum(raw <= 0))
            if third:
                raw = raw[raw > 0]
            med = np.median(raw)
            lo, hi = np.percentile(raw, [5, 95])
            v = raw[raw > 0]
            lv = np.log10(v)
            cnt, edges, _ = ax.hist(lv, bins=28, color=GREEN, edgecolor="white", linewidth=0.5, alpha=0.9)
            fits = []
            for fam, dist in fams.items():
                try:
                    p = dist.fit(v, floc=0) if fam != "normal" else dist.fit(v)
                    ks = stats.kstest(v, dist.cdf, args=p)
                    fits.append((ks.statistic, ks.pvalue, fam, dist, p))
                except Exception:
                    pass
            D, pv, fam, dist, p = min(fits, key=lambda t: t[0])
            xs = np.linspace(lv.min() - 0.6, lv.max() + 0.6, 400)
            dens = dist.pdf(10 ** xs, *p) * 10 ** xs * np.log(10)
            ax.plot(xs, dens * v.size * (edges[1] - edges[0]), color=NAVY, lw=1.6)
            if med > 0:
                ax.axvline(np.log10(med), color=NAVY, lw=1.4)
            for q in (lo, hi):
                if q > 0:
                    ax.axvline(np.log10(q), color=NAVY, lw=1.2, ls="--")
            u = " MPa" if nm in MPA else ""
            note = (f"$n$ = {raw.size}\nmedian {fmt(med)}{u}\n90% within {fmt(lo)} to {fmt(hi)}{u}\n"
                    f"{fam}, KS {D:.2f} ({'not rejected' if pv >= 0.05 else 'rejected'})")
            if n_off:
                note += f"\n{n_off} two-arm rows not shown" if third else f"\n{n_off} at ≤ 0 not shown"
            ax.text(0.03, 0.97, note, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, linespacing=1.15,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
            ticks = list(range(int(np.floor(lv.min() - 0.5)), int(np.ceil(lv.max() + 0.5)) + 1))
            ax.set_xticks(ticks)
            ax.set_xticklabels([minus(f"$10^{{{t}}}$") for t in ticks])
            ax.set_xlim(lv.min() - 0.6, lv.max() + 0.6)
            ax.set_ylim(0, max(cnt.max(), dens.max() * v.size * (edges[1] - edges[0])) * 1.75)
            ax.set_xlabel(SYM_TEX[nm] + (" (MPa)" if nm in MPA else " (–)"))
            ax.grid(axis="y", visible=False)
        for a in axs[:, 0]:
            a.set_ylabel("Number of records")
        fig.tight_layout(pad=0.4, h_pad=1.2, w_pad=0.8)
        fig.savefig(path, dpi=DPI)
        plt.close(fig)


def loop_limits(lines, f=1.5):
    xs = np.concatenate([np.asarray(l["x"], float) for l in lines])
    ys = np.concatenate([np.asarray(l["y"], float) for l in lines])
    xs, ys = xs[np.isfinite(xs)], ys[np.isfinite(ys)]
    out = []
    for v in (xs, ys):
        c, h = 0.5 * (v.min() + v.max()), 0.5 * f * (v.max() - v.min())
        out.append((c - h, c + h))
    return out


def fig3_boosting(curve, pts, p_in718, path):
    """Figure 3: gradient-boosted map with (a) error against trees, (b) pooled peaks, (c) IN718 loop."""
    plt = plt_setup()
    from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
    plt.rcParams.update({"font.size": 10, "axes.grid": False})
    W, H = 6.5, 4.3
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")

    def rbox(x, y, w, h, fc="white", ec="k", lw=1.0, r=0.06, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                    ls=ls))

    def arrow(p, q, c="k", lw=1.1):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.35", lw=lw,
                                                        color=c, shrinkA=0, shrinkB=0))

    def tree(cx, cy, s=1.0):
        pts_ = {"r": (cx, cy + 0.30 * s), "a": (cx - 0.20 * s, cy + 0.05 * s), "b": (cx + 0.20 * s, cy + 0.05 * s),
                "l1": (cx - 0.30 * s, cy - 0.20 * s), "l2": (cx - 0.10 * s, cy - 0.20 * s),
                "l3": (cx + 0.10 * s, cy - 0.20 * s), "l4": (cx + 0.30 * s, cy - 0.20 * s)}
        for u, v in (("r", "a"), ("r", "b"), ("a", "l1"), ("a", "l2"), ("b", "l3"), ("b", "l4")):
            ax.plot(*zip(pts_[u], pts_[v]), color=NAVY, lw=1.0, zorder=2)
        for k in ("r", "a", "b"):
            ax.add_patch(Circle(pts_[k], 0.045 * s, fc="white", ec=NAVY, lw=1.0, zorder=3))
        for k in ("l1", "l2", "l3", "l4"):
            ax.add_patch(Rectangle((pts_[k][0] - 0.04 * s, pts_[k][1] - 0.04 * s), 0.08 * s, 0.08 * s, fc=GREEN, ec=NAVY,
                                   lw=0.8, zorder=3))

    ax.text(0.60, H - 0.12, "Input", ha="center", va="top", fontsize=10.5, weight="bold")
    ax.text(3.05, H - 0.12, "Gradient boosting (one ensemble per parameter)", ha="center", va="top", fontsize=10.5,
            weight="bold")
    ax.text(5.85, H - 0.12, "Output", ha="center", va="top", fontsize=10.5, weight="bold")
    rbox(0.03, 2.05, 1.14, 1.85, fc=LIGHT, ec=NAVY)
    ax.text(0.60, 3.75, "Tensile input", ha="center", va="top", fontsize=10)
    feats = [r"$E$", r"$\sigma_y$", r"$\sigma_u$", r"$EL$", r"$\sigma_u/\sigma_y$", r"$\sigma_u-\sigma_y$",
             r"$\sigma_y/E$", r"$\sigma_u(1+EL)$"]
    for i, f in enumerate(feats):
        yy = 3.50 - i * 0.16
        ax.add_patch(Rectangle((0.14, yy - 0.065), 0.13, 0.13, fc=NAVY if i < 4 else GREEN, ec="none"))
        ax.text(0.33, yy, f, ha="left", va="center", fontsize=8.5)
    ax.add_patch(Rectangle((0.08, 2.15), 0.08, 0.08, fc=NAVY, ec="none"))
    ax.text(0.18, 2.19, "measured", va="center", fontsize=7)
    ax.add_patch(Rectangle((0.585, 2.15), 0.08, 0.08, fc=GREEN, ec="none"))
    ax.text(0.685, 2.19, "engineered", va="center", fontsize=7)
    arrow((1.17, 2.97), (1.38, 2.97))
    xs = [1.78, 2.62, 3.46, 4.47]
    labels = [r"$f_1(\mathbf{x})$", r"$f_2(\mathbf{x})$", r"$f_3(\mathbf{x})$", r"$f_K(\mathbf{x})$"]
    rbox(1.38, 2.05, 3.47, 1.85, fc="white", ec=GREY, ls=(0, (4, 2)))
    rng = np.random.default_rng(3)
    for k, (x, lab, r) in enumerate(zip(xs, labels, [1.0, 0.55, 0.32, 0.12])):
        tree(x, 3.05)
        ax.text(x, 2.68, lab, ha="center", va="center", fontsize=9.5)
        vals = r * (0.45 + 0.55 * rng.random(7)) * rng.choice([-1, 1], 7)
        for j, v in enumerate(vals):
            ax.add_patch(Rectangle((x - 0.20 + j * 0.06, 2.38), 0.05, v * 0.18, fc=GREY, ec="none"))
        ax.plot([x - 0.23, x + 0.23], [2.38, 2.38], color="k", lw=0.6)
        if k < 3:
            ax.text((x + xs[k + 1]) / 2, 3.05, "+" if k < 2 else r"$\cdots$", ha="center", va="center", fontsize=12)
    ax.text(1.43, 2.38, r"$r_k$", ha="left", va="center", fontsize=8.5)
    ax.text(3.11, 3.72, r"$\hat{y}^{(K)}(\mathbf{x}) = \sum_{k=1}^{K}\eta\, f_k(\mathbf{x})$, each $f_k$ fitted to the "
            r"residual $r_k = y-\hat{y}^{(k-1)}$", ha="center", va="center", fontsize=8.6)
    ax.text(3.11, 2.12, "residuals shrink as trees are added", ha="center", va="bottom", fontsize=8.5, style="italic",
            color=GREY)
    arrow((4.85, 2.97), (5.18, 2.97))
    rbox(5.18, 2.05, 1.27, 1.85, fc=LIGHT, ec=NAVY)
    ax.text(5.815, 3.75, "Hardening set", ha="center", va="top", fontsize=10)
    for i, o in enumerate([r"$\sigma_0$", r"$Q_\infty$", r"$b$", r"$C_1,\ \gamma_1$", r"$C_2,\ \gamma_2$",
                           r"$C_3,\ \gamma_3$"]):
        yy = 3.42 - i * 0.2
        ax.add_patch(Rectangle((5.3, yy - 0.07), 0.14, 0.14, fc=GREEN, ec=NAVY, lw=0.6))
        ax.text(5.52, yy, o, ha="left", va="center", fontsize=9)
    ax.text(5.815, 2.13, "9 ensembles", ha="center", va="bottom", fontsize=8.5, style="italic")

    def inset(x0, w, title):
        a = fig.add_axes([x0 / W, 0.32 / H, w / W, 1.32 / H])
        a.tick_params(labelsize=7.5, direction="in", top=True, right=True, length=2.5)
        a.grid(True, color="#dcdcdc", lw=0.6)
        a.set_axisbelow(True)
        a.set_title(title, fontsize=9, pad=3)
        return a
    tr, va = curve
    a1 = inset(0.42, 1.65, "(a) Error with boosting rounds")
    k = np.arange(1, len(tr) + 1)
    a1.plot(k, tr, color=NAVY, lw=1.4, label="training")
    a1.plot(k, va, color=GREEN, lw=1.4, ls="--", label="out-of-fold")
    a1.set_xlabel(r"$K$", fontsize=8.5, labelpad=1)
    a1.set_ylabel("RMSE (MPa)", fontsize=8.5, labelpad=1)
    a1.set(ylim=(0, 150), xlim=(0, 800))
    a1.set_xticks([0, 400, 800])
    a1.set_yticks([0, 50, 100, 150])
    a1.legend(fontsize=7, frameon=True, edgecolor="k", fancybox=True, loc="upper right", handlelength=1.6)
    a2 = inset(2.6, 1.35, "(b) Peak stresses, all validation cases")
    Mv, Pv = np.array([q[0] for q in pts]), np.array([q[1] for q in pts])
    h = np.array([q[2] == "history" for q in pts])
    r2 = 1 - np.sum((Mv - Pv) ** 2) / np.sum((Mv - Mv.mean()) ** 2)
    a2.plot(Mv[h], Pv[h], "o", ms=3.0, mfc="none", color=GREEN, mew=0.7, alpha=0.9, label="per cycle")
    a2.plot(Mv[~h], Pv[~h], "o", ms=3.6, mfc=NAVY, mec=NAVY, mew=0.6, label="per loop")
    a2.plot([-1500, 1500], [-1500, 1500], color="k", lw=0.8)
    a2.set(xlim=(-1500, 1500), ylim=(-1500, 1500))
    a2.set_xticks([-1000, 0, 1000])
    a2.set_yticks([-1000, 0, 1000])
    a2.set_xlabel(r"$\sigma_\mathrm{peak}$, experiment (MPa)", fontsize=8.5, labelpad=1)
    a2.set_ylabel(r"$\sigma_\mathrm{peak}$, TLC model (MPa)", fontsize=8.5, labelpad=1)
    a2.text(0.95, 0.05, rf"$R^2$ = {r2:.2f}" + "\n" + rf"$n$ = {len(Mv)}", transform=a2.transAxes, fontsize=7.5,
            va="bottom", ha="right", multialignment="right",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black", lw=0.8))
    a2.legend(title="Exp. vs TLC model", title_fontsize=6.3, fontsize=6.3, frameon=True, edgecolor="k", fancybox=True,
              loc="upper left", handlelength=1.0, borderpad=0.3, labelspacing=0.25)
    a3 = inset(4.6, 1.75, "(c) IN718 loop, first cycle, 300°C")
    ex, mo = p_in718["exp"][0], p_in718["model"][0]
    a3.plot(ex["x"], ex["y"], "o-", ms=2.4, mfc="none", color=NAVY, lw=0.8, markevery=3, label="Sun and Yuan (2019a)")
    a3.plot(mo["x"], mo["y"], color=GREEN, lw=1.6, label="TLC model")
    a3.set(xlim=loop_limits([ex, mo])[0], ylim=(-1650, 2150))
    a3.set_yticks([-1000, 0, 1000])
    a3.set_xlabel(r"$\varepsilon$ (%)", fontsize=8.5, labelpad=1)
    a3.set_ylabel(r"$\sigma$ (MPa)", fontsize=8.5, labelpad=1)
    a3.legend(fontsize=7, frameon=True, edgecolor="k", fancybox=True, loc="upper left", handlelength=1.6)
    a3.text(0.96, 0.05, r"$T$ = 300°C" + "\n" + r"$\dot{\varepsilon}$ = 2$\times$10$^{-3}$ s$^{-1}$" + "\n"
            + r"$\varepsilon_a$ = 1%", transform=a3.transAxes, ha="right", va="bottom", multialignment="right",
            fontsize=6.8, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black", lw=0.8))
    arrow((5.815, 2.05), (5.815, 1.86), c=NAVY)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return float(r2), len(Mv)


def fig4_scenarios(rows, path):
    plt = plt_setup()
    names = [r["scenario"] for r in rows if r["cv"] == "random"]
    get = {(r["cv"], r["scenario"]): r for r in rows}
    x, w = np.arange(len(names)), 0.38
    rnd = [get[("random", s)]["mean_r2"] for s in names]
    grp = [get[("grouped", s)]["mean_r2"] for s in names]
    rec = [get[("random", s)]["records"] for s in names]
    pub = [get[("random", s)]["publications"] for s in names]
    with db_style(plt):
        fig, (ax, axc) = plt.subplots(1, 2, figsize=(10, 5.31))
        for dx, vals, col, lab in ((-w / 2, rnd, NAVY, "Random five-fold"),
                                   (w / 2, grp, GREEN, "Publication-grouped five-fold")):
            ax.bar(x + dx, vals, w, color=col, edgecolor="white", linewidth=0.5, label=lab)
            for xi, v in zip(x + dx, vals):
                ax.text(xi, v + (0.005 if v >= 0 else -0.005), minus(f"{v:.2f}" if round(v, 2) != 0 else "0.00"),
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=11)
        ax.axhline(0, color="k", lw=0.9)
        lo, hi = min(rnd + grp), max(rnd + grp)
        ax.set_ylim(min(-0.12, lo - 0.05), max(0.24, hi + 0.06) + 0.08)
        ax.set_ylabel(r"$\bar{R}^2$")
        ax.legend(loc="upper center", fontsize=11, framealpha=1.0, edgecolor="#999999", fancybox=True, ncol=2)
        ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, ha="left", va="top", fontsize=13)
        for dx, vals, col, lab in ((-w / 2, rec, GREEN, "Records"), (w / 2, pub, NAVY, "Publications")):
            axc.bar(x + dx, vals, w, color=col, edgecolor="white", linewidth=0.5, label=lab)
            for xi, v in zip(x + dx, vals):
                axc.text(xi, v + 15, str(v), ha="center", va="bottom", fontsize=11)
        axc.set_ylim(0, 1.2 * max(rec))
        axc.set_ylabel(r"$n$")
        axc.legend(loc="upper right", fontsize=11, framealpha=1.0, edgecolor="#999999", fancybox=True)
        axc.text(0.02, 0.97, "(b)", transform=axc.transAxes, ha="left", va="top", fontsize=13)
        for a in (ax, axc):
            a.set_xticks(x)
            a.set_xticklabels(names, rotation=40, ha="right", rotation_mode="anchor", fontsize=11)
            a.grid(axis="x", visible=False)
        fig.tight_layout(pad=0.4, w_pad=2.0)
        fig.savefig(path, dpi=DPI)
        plt.close(fig)


def fig5_parity(b, path):
    plt = plt_setup()
    LIM = {"σ0": (0, 1000), "Q": (-600, 600), "b": (1e-1, 1e3), "C1": (1e2, 1e6), "C2": (1e2, 1e6), "C3": (1e2, 1e6),
           "γ1": (1e0, 1e4), "γ2": (1e0, 1e4), "γ3": (1e0, 1e4)}
    with db_style(plt):
        fig, ax = plt.subplots(3, 3)
        for a, (nm, _, key, _) in zip(ax.flat, PARAM_SPEC):
            y = b["Y"][b["rows"][key], KEYS.index(key)]
            pr = np.asarray(b["info"][key]["oof"])
            lo, hi = LIM[nm]
            a.plot(y, pr, ls="", marker="o", ms=3.2, color=NAVY, alpha=0.85, zorder=3)
            if nm not in ("σ0", "Q"):
                a.set_xscale("log")
                a.set_yscale("log")
                tk = [10.0 ** k for k in range(int(np.log10(lo)), int(np.log10(hi)) + 1)]
            else:
                tk = list(np.arange(lo, hi + 1, 250 if nm == "σ0" else 300))
            a.plot([lo, hi], [lo, hi], "k-", lw=0.9, zorder=2)
            a.set_xlim(lo, hi)
            a.set_ylim(lo, hi)
            a.set_xticks(tk)
            a.set_yticks(tk)
            a.set_aspect("equal")
            a.text(0.04, 0.95, f"$R^2$ = {minus(format(b['info'][key]['r2_random'], '.2f'))}", transform=a.transAxes,
                   ha="left", va="top", fontsize=11)
            u = " (MPa)" if nm in MPA else " (–)"
            a.set_xlabel(SYM_TEX[nm] + ", database" + u)
            a.set_ylabel(SYM_TEX[nm] + ", TLC model" + u)
        fig.set_size_inches(10, 9.6)
        fig.tight_layout(pad=0.3, h_pad=0.5, w_pad=0.3)
        fig.savefig(path, dpi=DPI)
        plt.close(fig)


def fig6_shap(S, path):
    plt = plt_setup()
    from matplotlib.colors import LinearSegmentedColormap
    F = [r"$E$", r"$\sigma_y$", r"$\sigma_u$", r"$EL$", r"$\sigma_u/\sigma_y$", r"$\sigma_u-\sigma_y$", r"$\sigma_y/E$",
         r"$\sigma_u(1+EL)$"]
    names = [nm for nm, *_ in PARAM_SPEC]
    M = np.array([S[nm]["share"] for nm in names])
    sgn = np.array([S[nm]["sign"] for nm in names])
    with db_style(plt), plt.rc_context({"axes.grid": False}):
        fig, a = plt.subplots(figsize=(7.36, 6.72))
        im = a.imshow(M, cmap=LinearSegmentedColormap.from_list("wn", ["#ffffff", GREEN, NAVY]), vmin=0, vmax=0.6)
        for i in range(len(names)):
            for k in range(8):
                txt = "–" if not np.isfinite(M[i, k]) else f"{'+' if sgn[i, k] > 0 else '−'}{M[i, k] * 100:.0f}"
                a.text(k, i, txt, ha="center", va="center", fontsize=11,
                       color="white" if np.isfinite(M[i, k]) and M[i, k] > 0.3 else "black")
        a.set_xticks(range(8))
        a.set_xticklabels(F, rotation=30, ha="right")
        a.set_yticks(range(len(names)))
        a.set_yticklabels([SYM_TEX[n] for n in names])
        cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.02)
        cb.set_label(r"$\overline{|\phi_j|}\,/\,\Sigma_j\overline{|\phi_j|}$ (–)")
        fig.tight_layout(pad=0.6)
        fig.savefig(path, dpi=DPI)
        plt.close(fig)


def fig7_learning(LC, path, fractions=(0.2, 0.4, 0.6, 0.8, 1.0)):
    plt = plt_setup()
    with db_style(plt):
        fig, ax = plt.subplots(1, 3, sharey=True, figsize=(10, 3.8))
        for a, (tag, keys) in zip(ax, (("(a)", ["σ0"]), ("(b)", ["Q", "b"]), ("(c)", ["C3", "γ3"]))):
            v = [np.mean([LC[(k, "random", f)] for k in keys]) for f in fractions]
            a.plot([f * 100 for f in fractions], v, "-o", color=NAVY, ms=5, lw=1.8, mfc=GREEN, mec=NAVY)
            a.set_xlim(10, 110)
            a.set_xticks([20, 40, 60, 80, 100])
            a.set_ylim(-0.2, 1)
            a.set_xlabel(r"$n/n_{\mathrm{tot}}$ (%)")
            a.text(0.04, 0.95, tag, transform=a.transAxes, ha="left", va="top", fontsize=13)
        ax[0].set_ylabel(r"$R^2$")
        fig.tight_layout(pad=0.6, w_pad=1.5)
        fig.savefig(path, dpi=DPI)
        plt.close(fig)


def _cut_first(exp, model):
    """Model line of a first cycle cut where the measured cycle ends."""
    xe = np.asarray(exp["x"])
    x, y = np.asarray(model["x"]), np.asarray(model["y"])
    k = int(np.argmin(x))
    if xe[-1] > xe.min() + 1e-9:
        after = np.where(x[k:] >= xe[-1])[0]
        k = k + int(after[0]) if after.size else len(x) - 1
    return dict(x=x[:k + 1], y=y[:k + 1])


def draw_panel(ax, p, cite, legend_loc=None, extra_exp=None):
    """One validation panel: measured points (navy) and the tensile-learned prediction (green)."""
    lines = []
    if p["type"] == "loop":
        sets = [(p["exp"][0], p["model"][0], p["cyc"], False, p.get("exp_label"))] + (extra_exp or [])
        for ex, mo, cyc, filled, elab in sets:
            me = max(1, len(ex["x"]) // 40)
            ax.plot(ex["x"], ex["y"], color=NAVY, lw=1.2, marker="o", ms=5.5, mfc=NAVY if filled else "none", mec=NAVY,
                    mew=1.25, markevery=me, zorder=3, label=f"{elab or cyc}, {cite}")
            ax.plot(mo["x"], mo["y"], color=GREEN, lw=2.0, ls="--" if filled else "-", zorder=2,
                    label=f"{cyc}, TLC model")
            lines += [ex, mo]
        xl, yl = loop_limits(lines)
        if extra_exp:
            xl = (-0.75, 0.75)
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.set_xlabel(r"$\varepsilon$ (%)")
        ax.set_ylabel(r"$\sigma$ (MPa)")
        loc, box_at = legend_loc or "upper left", (0.97, 0.03, "bottom")
    elif p["type"] == "hist":
        for ex, mo in zip(p["exp"], p["model"]):
            filled = ex["name"] == "min"
            s = rf"$\sigma_{{\{ex['name']}}}$"
            ax.plot(ex["x"], ex["y"], color=NAVY, lw=1.2, marker="o", ms=5.5, mfc=NAVY if filled else "none",
                    mec=NAVY, mew=1.25, markevery=max(1, len(ex["x"]) // 40), zorder=3, label=f"{s}, {cite}")
            ax.plot(mo["x"], mo["y"], color=GREEN, lw=2.0, ls="--" if filled else "-", zorder=2,
                    label=f"{s}, TLC model")
        if p["log_x"]:
            ax.set_xscale("log")
        ax.margins(0.05, 0.12)
        ax.set_xlabel(p["xlabel"])
        ax.set_ylabel(r"$\sigma_{\max}$, $\sigma_{\min}$ (MPa)")
        loc, box_at = "center left", (0.97, 0.5, "center")
    else:
        ex, mo = p["exp"][0], p["model"][0]
        ax.plot(ex["x"], ex["y"], color=NAVY, lw=1.2, marker="o", ms=5.5, mfc="none", mec=NAVY, mew=1.25, zorder=3,
                label=f"{p['cyc']}, {cite}")
        ax.plot(mo["x"], mo["y"], color=GREEN, lw=2.0, zorder=2, label=f"{p['cyc']}, TLC model")
        ax.margins(0.08)
        ax.set_xlabel(r"$t$ (s)")
        ax.set_ylabel(r"$\Delta\sigma$ (MPa)")
        ax.annotate(f"$e$ = {err_relax(ex, mo):.1f}%", xy=(0.03, 0.04), xycoords="axes fraction", ha="left",
                    va="bottom", fontsize=9, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black", lw=0.8))
        loc, box_at = "upper right", (0.97, 0.80, "top")
    ax.grid(True, linestyle="-", color="#dcdcdc", linewidth=0.8)
    ax.tick_params(direction="in", top=True, right=True)
    h, l = ax.get_legend_handles_labels()
    order = sorted(range(len(l)), key=lambda i: "TLC model" in l[i])     # measured entries first
    ax.legend([h[i] for i in order], [l[i] for i in order], loc=loc, fontsize=9, edgecolor="black", fancybox=True,
              framealpha=1.0)
    x, y, va = box_at
    ax.annotate(p["box"], xy=(x, y), xycoords="axes fraction", ha="right", va=va, fontsize=11, multialignment="right",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="black", linewidth=1.0))


def validation_figures(V, folder):
    """Figures 8 to 14."""
    plt = plt_setup()
    P = {(p["fig"], p["tag"]): p for p in V["panels"] if p["fig"]}
    paths = []
    layout = {"8": ["a", "b", "c", "d"], "9": ["a", "b", "c", "d", "e", "f"], "10": ["a", "b", "c", "d"],
              "11": ["a", "b", "c", "d", "e", "f"], "12": ["a", "b", "c", "d", "e", "f"], "13": ["a", "b", "c", "d"],
              "14": ["a", "b", "c", "d"]}
    for fig_no, tags in layout.items():
        nrows = -(-len(tags) // 2)
        fig, axes = plt.subplots(nrows, 2, figsize=(9.0, 3.2 * nrows + 0.1))
        for k, (ax, tag) in enumerate(zip(axes.ravel(), tags)):
            if fig_no == "9" and tag in ("a", "b"):
                # first and stabilized cycles of one condition overlaid on one panel
                first = [q for q in V["panels"] if q["fig"] == "9" and q["tag"] == tag and q["kind"] == "first"][0]
                stab = [q for q in V["panels"] if q["fig"] == "9" and q["tag"] == tag and q["kind"] == "stab"][0]
                ex = dict(first["exp"][0])
                if tag == "a":
                    ex = _yeom_3a(ex)
                q = dict(first, exp=[ex], model=[_cut_first(ex, first["model"][0])])
                draw_panel(ax, q, CITE[q["mat"]], extra_exp=[(stab["exp"][0], stab["model"][0], "Cycle 500", True, "Stabilized")])
            else:
                if fig_no == "9":
                    p = [q for q in V["panels"] if q["fig"] == "9" and q["tag"] == tag][0]
                else:
                    p = P[(fig_no, tag)]
                if fig_no == "10" and tag == "a":
                    p = dict(p, model=[_cut_first(p["exp"][0], p["model"][0])])
                draw_panel(ax, p, CITE[p["mat"]])
            ax.text(0.0, 1.02, f"({chr(97 + k)})", transform=ax.transAxes, ha="left", va="bottom", fontsize=11)
        fig.tight_layout(pad=0.6, h_pad=1.2, w_pad=1.4)
        path = Path(folder) / f"Figure_{fig_no}.png"
        fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        paths.append(path)
    return paths


def _yeom_3a(ex):
    """Yeom Fig. 3(a), cycle 1: the three re-read points added and the points put in loading order (drawn only)."""
    P = list(zip(ex["x"], ex["y"])) + YEOM_3A_ADD
    up = sorted([P[i] for i in [0] + list(range(2, 12))], key=lambda p: p[0])
    tip = max(P, key=lambda p: p[1])
    down = sorted([p for p in P if p not in up], key=lambda p: -p[0])
    seq = up + [p for p in down if p != tip]
    return dict(x=np.array([p[0] for p in seq]), y=np.array([p[1] for p in seq]))


# =====================================================================================================================
# 9. Tables, cached analyses, command line
# =====================================================================================================================
# Tensile inputs of the ten correlation-method cases of reference [42] (Table 9)
TABLE9_CARDS = {
    "Ti-6Al-4V, 20°C": (116.0, 1020.0, 1114.3, 6.38, 20.0), "Ti-6Al-4V, 400°C": (96.6, 696.3, 827.0, 13.2, 400.0),
    "IN718, 300°C": (190.2, 1140.0, 1334.0, 21.2, 300.0), "IN718, 550°C": (180.2, 1090.0, 1282.0, 21.5, 550.0),
    "IN718, 650°C": (171.6, 1064.0, 1255.0, 23.4, 650.0), "Copper, 20°C": (113.0, 220.0, 250.0, 48.0, 20.0),
    "316H, 550°C": (156.0, 156.5, 465.0, 50.4, 550.0), "A356-T7, 200°C": (64.13, 157.90, 179.88, 15.165, 200.0),
    "P91, 600°C": (134.0, 312.8, 315.0, 25.0, 600.0), "Nickel-base superalloy, 650°C": (204.0, 1034.0, 1448.0, 14.0, 650.0),
}
TABLE7 = [
    ("Ti-6Al-4V", "Li et al. [40]", "20, 400", "LCF, R = −1", "±1.2%", "10⁻⁴", "Withheld"),
    ("Waspaloy", "Yeom et al. [48]", "500–650", "LCF, R = −1, 0", "Δε = 1%; ±0.5%", "Δε / 1 s", "No"),
    ("2024-T3", "Li et al. [49]", "20", "LCF, symmetric and asymmetric", "±1%; −0.5/+1%", "not reported", "No"),
    ("IN718", "Sun and Yuan [50]", "300–650; TMF", "LCF; TMF IP/90°/OP", "±1%", "2×10⁻³; 2.2×10⁻⁴ (TMF)", "No"),
    ("34CrNiMo6", "Bartošák [51]", "550", "LCF; 600 s dwell", "±0.6%, ±0.7%", "10⁻³", "No"),
]


def cached(name, fn, *a, **k):
    import joblib
    path = out_dir("cache") / f"{name}.joblib"
    if path.is_file() and not CFG["retrain"]:
        return joblib.load(path)
    t0 = time.time()
    log(f"computing {name}")
    r = fn(*a, **k)
    joblib.dump(r, path)
    log(f"{name} done ({time.time() - t0:.0f} s)")
    return r


def write_csv(path, header, rows):
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([(f"{v:.4g}" if isinstance(v, float) else v) for v in r])
    return path


def fmt_r2(v):
    return minus(f"{v:.2f}")


def tables(b):
    import statistics as st
    T = out_dir("tables")
    F = b["funnel"]
    write_csv(T / "Table_1_field_availability.csv", ["Field", "Unit", "Records present", "Fraction"],
              [(f, u, n, round(x, 2)) for f, u, n, x in field_availability()])
    is_tr, is_te, is_val = b["is_train"], b["is_test"], b["is_val"]
    write_csv(T / "Table_2_reduction.csv", ["Stage", "Records"], [
        ("Raw sheet rows", F["raw"]), ("Physically valid (soft filter)", F["phys"]),
        ("Valid with at least two back stresses", F["phys_2bs_plus"]),
        ("After soft label audit (deployed pool)", F["pool"]), ("Pool, two back stresses", F["pool_2bs"]),
        ("Pool, three back stresses", F["pool_3bs"]), ("Train rows (reference holdout)", int(is_tr.sum())),
        ("Holdout rows (unseen references)", int(is_te.sum())),
        ("Validation-source rows withheld (2 references)", int(is_val.sum())),
        ("Train references", len(set(b["refs"][is_tr].tolist()))), ("Holdout references", len(b["test_refs"]))])
    write_csv(T / "Table_3_sample_sizes.csv", ["Parameter", "n used (CV)", "n (two arms)", "n (three arms)"],
              [(SYMBOL[nm], b["info"][k]["n"], b["info"][k]["n_2bs"], b["info"][k]["n_3bs"])
               for nm, _, k, _ in PARAM_SPEC])
    rows = []
    for nm, _, k, ul in PARAM_SPEC:
        p = b["info"][k]["params"]
        lo, hi = ABS_CAP[nm]
        s = ["Median", "–", "–", "–", "–"] if p == "median" else [p["n_estimators"], p["max_depth"], p["learning_rate"],
                                                                 p["min_child_weight"], p["reg_lambda"]]
        rows.append([SYMBOL[nm], "signed log" if ul else "linear", FENCE.get(nm, 1.25), f"{lo:g}–{hi:g}"] + s)
    write_csv(T / "Table_4_settings.csv", ["Parameter", "Target space", "Fence (×IQR)", "Absolute cap", "Trees K",
                                           "Max depth", "η", "Min. Hessian", "λ"], rows)
    L = cached("learners", learner_comparison, b)
    for nm, _, k, _ in PARAM_SPEC:      # the deployed row is the three-partition score of Table 6
        L[nm][("random", "TLC model (XGBoost)")] = b["info"][k]["r2_random"]
    names = list(next(iter(L.values())).keys())
    for proto, label in (("random", "Table_5_learners_random.csv"), ("grouped", "Table_5b_learners_grouped.csv")):
        rows = []
        for name in [n for n in names if n[0] in (proto, "fixed")]:
            v = [L[nm][name] for nm, *_ in PARAM_SPEC]
            rows.append([name[1]] + [fmt_r2(x) for x in v] + [fmt_r2(float(np.median(v)))])
        write_csv(T / label, ["Model"] + [SYMBOL[nm] for nm, *_ in PARAM_SPEC] + ["Median"], rows)
    rows = []
    for nm, _, k, _ in PARAM_SPEC:
        i = b["info"][k]
        rows.append([SYMBOL[nm], i["n"], fmt_r2(i["r2_random"]), fmt_r2(i["r2_grouped"]), i["holdout"].get("n", ""),
                     fmt_r2(i["holdout"]["r2"]) if i["holdout"] else ""])
    rows.append(["Mean", "", fmt_r2(np.mean([b["info"][k]["r2_random"] for k in KEYS])),
                 fmt_r2(np.mean([b["info"][k]["r2_grouped"] for k in KEYS])), "",
                 fmt_r2(np.mean([b["info"][k]["holdout"]["r2"] for k in KEYS if b["info"][k]["holdout"]]))])
    write_csv(T / "Table_6_skill.csv", ["Parameter", "n (CV)", "Random R2", "Grouped R2", "n (holdout)", "Holdout R2"],
              rows)
    write_csv(T / "Table_7_validation_cases.csv", ["Material", "Source", "T (°C)", "Loading", "Strain",
                                                   "Strain rate (1/s)", "In training pool"], TABLE7)
    V = cached("validation", run_validation, b)
    Vr = cached("validation_raw", run_validation, b, raw=True, loops_only=True)
    R, Rr = score(V), score(Vr)
    loops = [r for r in R if r["kind"] in ("first", "stab")]
    raw_e = {(r["panel"], r["condition"]): r["e"] for r in Rr if r["kind"] in ("first", "stab")}
    rows = []
    for mat in SOURCE:
        g = [r for r in loops if r["material"] == mat]
        rr = [raw_e[(r["panel"], r["condition"])] for r in g]
        rows.append([f"{mat} {SOURCE[mat]}", len(g), f"{st.median([r['e'] for r in g]):.1f} ({max(r['e'] for r in g):.1f})",
                     f"{st.median([r['es'] for r in g]):.1f} ({max(r['es'] for r in g):.1f})", f"{st.median(rr):.1f}"])
    for lab, sel in (("All", lambda r: True), ("First cycles", lambda r: r["kind"] == "first"),
                     ("Stabilized cycles", lambda r: r["kind"] == "stab")):
        g = [r for r in loops if sel(r)]
        rr = [raw_e[(r["panel"], r["condition"])] for r in g]
        e, es = [r["e"] for r in g], [r["es"] for r in g]
        rows.append([lab, len(g), f"{st.median(e):.1f}" + (f" ({max(e):.1f})" if lab == "All" else ""),
                     f"{st.median(es):.1f}" + (f" ({max(es):.1f})" if lab == "All" else ""), f"{st.median(rr):.1f}"])
    write_csv(T / "Table_8_errors_by_source.csv", ["Material", "Loops n", "TLC model e (%)", "TLC model es (%)",
                                                   "Raw e (%)"], rows)
    write_csv(T / "Table_9_inputs_TLC_sets.csv", ["Case", "E (GPa)", "σy", "σu", "EL", "T"] + [SYMBOL[n] for n, *_ in
                                                                                               PARAM_SPEC] + ["Z", "n"],
              [[case, *card] + [predict(b, *card[:4], card[4])[0][k] for k in KEYS + ["Z", "n"]]
               for case, card in TABLE9_CARDS.items()])
    write_csv(T / "Table_10_tensile_inputs.csv", ["Material", "Source", "T (°C)", "E (GPa)", "σy (MPa)", "σu (MPa)",
                                                  "EL (%)"],
              [[m, SOURCE[m], T_, *c] for (m, T_), c in CARDS.items() if (m, T_) != ("Waspaloy", 350)])
    write_csv(T / "Table_11_TLC_sets.csv", ["Material", "T (°C)"] + [SYMBOL[n] for n, *_ in PARAM_SPEC] + ["Z", "n"],
              [[m, T_] + [V["sets"][(m, T_)][k] for k in KEYS + ["Z", "n"]] for (m, T_) in CARDS
               if (m, T_) != ("Waspaloy", 350)])
    write_csv(T / "Table_12_errors_by_panel.csv", ["Figure", "Material", "Condition", "e (%)", "es (%)"],
              [[r["panel"], r["material"], r["condition"], round(r["e"], 1),
                "–" if not np.isfinite(r["es"]) else round(r["es"], 1)] for r in R])
    # numbers quoted in the text
    pts = peak_pairs(V)
    Mv, Pv = np.array([q[0] for q in pts]), np.array([q[1] for q in pts])
    e = [r["e"] for r in loops]
    U = cached("uncertainty", uncertainty, b)
    tr, va = cached("boosting_curve", boosting_curve, b)
    Y = b["Y"]
    nums = dict(
        rate_prior=fit_rate_prior(), ladder=b["ladder"], ood_threshold=b["ood_threshold"],
        label_medians={SYMBOL[nm]: [float(np.median(Y[:, j][Y[:, j] > 0] if nm in ("C3", "γ3") else Y[:, j])),
                                    *map(float, np.percentile(Y[:, j][Y[:, j] > 0] if nm in ("C3", "γ3") else Y[:, j],
                                                              [5, 95]))]
                       for j, (nm, *_) in enumerate(PARAM_SPEC)},
        boosting=dict(oof_rmse_at_200=float(va[199]), min_oof_rmse=float(va.min()), trees_at_min=int(va.argmin()) + 1),
        loops=dict(n=len(e), median_e=float(st.median(e)), within_10=sum(x <= 10 for x in e),
                   within_20=sum(x <= 20 for x in e), median_es=float(st.median([r["es"] for r in loops]))),
        peaks=dict(pairs=len(pts), r2=float(1 - np.sum((Mv - Pv) ** 2) / np.sum((Mv - Mv.mean()) ** 2))),
        uncertainty={SYMBOL[k]: dict(raw_coverage=v["raw"][0], raw_width=v["raw"][1], conformal_coverage=v["conformal"][0],
                                     conformal_width=v["conformal"][1]) for k, v in U.items()},
        learners_median_grouped={n[1]: float(np.median([L[nm][n] for nm, *_ in PARAM_SPEC])) for n in names
                                 if n[0] == "grouped"},
    )
    (T / "numbers_in_text.json").write_text(json.dumps(nums, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"tables written to {T}")
    return T


def figures(b):
    Fd = out_dir("figures")
    fig1_workflow(Fd / "Figure_1.png")
    fig2_distributions(b, Fd / "Figure_2.png")
    V = cached("validation", run_validation, b)
    curve = cached("boosting_curve", boosting_curve, b)
    p718 = [p for p in V["panels"] if p["fig"] == "11" and p["tag"] == "a"][0]
    fig3_boosting(curve, peak_pairs(V), p718, Fd / "Figure_3.png")
    S, _ = cached("scenarios", scenarios, b)
    fig4_scenarios(S, Fd / "Figure_4.png")
    fig5_parity(b, Fd / "Figure_5.png")
    fig6_shap(cached("shap", shap_shares, b), Fd / "Figure_6.png")
    fig7_learning(cached("learning_curves", learning_curves, b), Fd / "Figure_7.png")
    validation_figures(V, Fd)
    log(f"figures written to {Fd}")
    return Fd


def cmd_predict(b, a):
    ch, info = predict(b, a.E, a.sy, a.su, a.EL, a.T)
    print(f"\nTensile input: E = {a.E} GPa, σy = {a.sy} MPa, σu = {a.su} MPa, EL = {a.EL}%, T = {a.T}°C")
    for nm, _, k, _ in PARAM_SPEC:
        print(f"  {SYMBOL[nm]:3s} = {ch[k]:.6g}")
    print(f"  Z   = {ch['Z']:.6g} MPa·s^(1/n)\n  n   = {ch['n']:.6g}")
    if info["out_of_domain"]:
        print(f"  Note: the input lies outside the training cloud (nearest-row distance {info['dmin']:.2f} > "
              f"{b['ood_threshold']:.2f}).")
    path = out_dir() / "prediction.json"
    path.write_text(json.dumps(dict(input=vars(a), set=ch, info=info), indent=1, default=str), encoding="utf-8")
    print(f"  saved to {path}")
    return ch


def cmd_simulate(b, a):
    plt = plt_setup()
    ch = cmd_predict(b, a)
    fmx, fmn = (2 * a.amp, 0.0) if a.R == 0 else (a.amp, -a.amp)
    wf = Waveform(fmx, fmn, a.cycles, a.rate, a.dt if a.dt else min(0.02, (fmx - fmn) / a.rate / 200),
                  dwell_max=a.dwell)
    eps, sig = simulate(ch, wf, viscous=not a.rate_independent)
    N, smax, smin = cycle_peaks(sig, wf)
    stem = out_dir() / f"simulation_E{a.E:g}_sy{a.sy:g}_su{a.su:g}_T{a.T:g}"
    np.savetxt(str(stem) + "_history.csv", np.column_stack([eps * 100, sig]), delimiter=",",
               header="strain_percent,stress_MPa", comments="")
    np.savetxt(str(stem) + "_peaks.csv", np.column_stack([N, smax, smin]), delimiter=",",
               header="cycle,stress_max_MPa,stress_min_MPa", comments="")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    e1, s1 = first_cycle(eps, sig, wf)
    a1.plot(e1 * 100, s1, color=NAVY, lw=1.6, label="Cycle 1")
    e2, s2 = cycle(eps, sig, wf, wf.nc)
    a1.plot(e2 * 100, s2, color=GREEN, lw=1.6, ls="--", label=f"Cycle {wf.nc}")
    a1.set(xlabel=r"$\varepsilon$ (%)", ylabel=r"$\sigma$ (MPa)")
    a1.legend(loc="upper left")
    a2.plot(N, smax, color=NAVY, lw=1.6, label=r"$\sigma_{\max}$")
    a2.plot(N, smin, color=GREEN, lw=1.6, ls="--", label=r"$\sigma_{\min}$")
    a2.set(xlabel=r"$N$", ylabel=r"$\sigma$ (MPa)")
    a2.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(str(stem) + ".png", dpi=300)
    plt.close(fig)
    print(f"  cycle 1 peaks {smax[0]:.1f} / {smin[0]:.1f} MPa; cycle {wf.nc} peaks {smax[-1]:.1f} / {smin[-1]:.1f} MPa")
    print(f"  saved {stem}_history.csv, _peaks.csv and .png")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tensile-learned Chaboche model: training, tables, figures, prediction")
    ap.add_argument("command", choices=["all", "train", "tables", "figures", "predict", "simulate"])
    ap.add_argument("--db", type=Path, default=CFG["db"])
    ap.add_argument("--data", type=Path, default=CFG["data"])
    ap.add_argument("--out", type=Path, default=CFG["out"])
    ap.add_argument("--retrain", action="store_true", help="ignore saved model and cached results")
    for k, h in (("E", "modulus (GPa)"), ("sy", "yield strength (MPa)"), ("su", "tensile strength (MPa)"),
                 ("EL", "elongation (%)")):
        ap.add_argument(f"--{k}", type=float, help=h)
    ap.add_argument("--T", type=float, default=20.0, help="temperature (°C), sets the rate pair Z, n")
    ap.add_argument("--amp", type=float, default=0.01, help="strain amplitude εa (fraction)")
    ap.add_argument("--R", type=float, default=-1, choices=[-1, 0], help="strain ratio, −1 or 0")
    ap.add_argument("--rate", type=float, default=1e-3, help="strain rate (1/s)")
    ap.add_argument("--cycles", type=int, default=50)
    ap.add_argument("--dwell", type=float, default=0.0, help="tensile dwell per cycle (s)")
    ap.add_argument("--dt", type=float, default=0.0, help="time step (s); default from the rate")
    ap.add_argument("--rate-independent", action="store_true")
    a = ap.parse_args(argv)
    CFG.update(db=a.db, data=a.data, out=a.out, retrain=a.retrain)
    if a.command in ("predict", "simulate") and None in (a.E, a.sy, a.su, a.EL):
        ap.error("predict and simulate need --E, --sy, --su and --EL")
    b = load_or_train()
    if a.command in ("tables", "all"):
        tables(b)
    if a.command in ("figures", "all"):
        figures(b)
    if a.command == "predict":
        cmd_predict(b, a)
    if a.command == "simulate":
        cmd_simulate(b, a)


if __name__ == "__main__":
    main()
