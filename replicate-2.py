#!/usr/bin/env python3
"""
BUAN / ECON 381 project: Python replication script.

Re-estimates every model on the page from the cleaned CSV files and the partition files that the
page exports (data/partition_*_seed10.csv), then prints each number next to the value the page
shows and flags any difference beyond 3 significant digits.

Usage:   python3 replicate.py [path-to-data-folder]        (default: this folder, ../data or ./data)
Needs:   numpy, pandas, scipy
Method:  every step mirrors the page (same standardization with the n-1 standard deviation computed
         on training rows, same tie rules, same fold assignment read from the partition file).
"""
import sys, os, math
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata

_here = os.path.dirname(os.path.abspath(__file__))
def _find_data():
    """Use the folder given on the command line, else look next to this script, in ../data, and in ./data."""
    for c in ([sys.argv[1]] if len(sys.argv) > 1 else []) + [_here, os.path.join(_here, "..", "data"), os.path.join(_here, "data")]:
        if os.path.exists(os.path.join(c, "airbnb_sd_clean.csv")): return c
    sys.exit("Could not find airbnb_sd_clean.csv. Pass the folder that holds the CSV files as the first argument.")
DATA = _find_data()

# ---------------------------------------------------------------- values printed by the page at seed 10, 70% training, K = 5
PAGE = {'reg': {'Degree 1': {'ins': 180.63082610414486, 'cv': 180.61415017493707, 'ho': 176.48331087338397},
         'Degree 2': {'ins': 180.50370942573835, 'cv': 180.53402398326827, 'ho': 176.68742902566933},
         'Degree 3': {'ins': 179.05458995794146, 'cv': 179.17595035880163, 'ho': 174.84877399222006},
         'Degree 4': {'ins': 178.14061511810763, 'cv': 178.26416400758285, 'ho': 173.76014351545925},
         'Spline': {'ins': 177.9525670936811, 'cv': 178.08722419475885, 'ho': 173.93632024994577},
         'Linear multivariate': {'ins': 169.2051169938007, 'cv': 169.71412723853834, 'ho': 164.6798188996066},
         'kNN k=10': {'ins': 152.25934456943406, 'cv': 169.12267653723438, 'ho': 162.28615013544177}},
 'polybeta': [[343.1182, 174.4836],
              [338.8785, 170.2174, 4.2404],
              [324.7176, 178.0636, 24.6596, -6.2183],
              [322.9369, 202.4273, 29.6061, -19.4567, 2.224]],
 'splknots': [1, 2, 3],
 'splbeta': [146.6206, -17.2241, 555.2456, -1056.0862, 502.2437],
 'mvbeta': [343.1182, 109.8259, 55.951, -42.6089, -22.8441, 12.4108, -0.5586, -22.8552, -10.9818],
 'best': 4,
 'cls': {'M1 Linear probability': {'insacc': 0.722753346080306,
                                   'insauc': 0.7512736660929412,
                                   'cvacc': 0.7235181644359464,
                                   'cvauc': 0.7428393618307692,
                                   'hoacc': 0.7107142857142857,
                                   'hoauc': 0.7366471245419268,
                                   'TN': 754,
                                   'FP': 3,
                                   'FN': 321,
                                   'TP': 42},
         'M2 Logit': {'insacc': 0.7502868068833652,
                      'insauc': 0.755820930781955,
                      'cvacc': 0.7437858508604207,
                      'cvauc': 0.7493153162182841,
                      'hoacc': 0.7428571428571429,
                      'hoauc': 0.7401989148116204,
                      'TN': 707,
                      'FP': 50,
                      'FN': 238,
                      'TP': 125},
         'M3 Probit': {'insacc': 0.7521988527724666,
                       'insauc': 0.7539755661300679,
                       'cvacc': 0.7418738049713194,
                       'cvauc': 0.7470396600017208,
                       'hoacc': 0.7339285714285714,
                       'hoauc': 0.7405009625497192,
                       'TN': 717,
                       'FP': 40,
                       'FN': 258,
                       'TP': 105},
         'M4 Classification tree': {'insacc': 0.7743785850860421,
                                    'insauc': 0.777564037663258,
                                    'cvacc': 0.7564053537284895,
                                    'cvauc': 0.7456197669371097,
                                    'hoacc': 0.74375,
                                    'hoauc': 0.74694768023698,
                                    'TN': 710,
                                    'FP': 47,
                                    'FN': 240,
                                    'TP': 123}},
 'clsbeta': [[0.3174, -0.12586, 0.03017, 0.03363, 0.03495, -0.04685, 0.14606, 0.03641, 0.04979, 0.02997, 0.03812],
             [-1.01481, -1.18292, 0.15864, 0.37838, 0.26411, -0.33478, 0.82875, 0.25044, 0.33294, 0.18495, 0.24524],
             [-0.57433, -0.55052, 0.05355, 0.17919, 0.14205, -0.17611, 0.45896, 0.1461, 0.19129, 0.10607, 0.14291]],
 'iters': [1, 7, 19],
 'clssel': 4,
 'p4': {'poly ridge': {'tuned': 0.001, 'before': 173.7601, 'after': 173.7985, 'zeros': 0},
        'poly lasso': {'tuned': 0.13, 'before': 173.7601, 'after': 173.7769, 'zeros': 0},
        'spline': {'tuned': 2.0, 'before': 173.9363, 'after': 173.9341, 'zeros': 0},
        'mv ridge': {'tuned': 0.016, 'before': 164.6798, 'after': 164.6195, 'zeros': 0},
        'mv lasso': {'tuned': 1.41, 'before': 164.6798, 'after': 164.6535, 'zeros': 1},
        'knn': {'tuned': 100.0, 'before': 162.2862, 'after': 157.8072, 'zeros': 0}},
 'p8': {'M1 Linear probability ridge': {'tuned': 0.00086, 'before': 0.7107, 'acc': 0.7107, 'aucbefore': 0.7366, 'auc': 0.7365, 'zeros': 0},
        'M1 Linear probability lasso': {'tuned': 0.0, 'before': 0.7107, 'acc': 0.7107, 'aucbefore': 0.7366, 'auc': 0.7366, 'zeros': 0},
        'M2 Logit ridge': {'tuned': 0.00086, 'before': 0.7429, 'acc': 0.7375, 'aucbefore': 0.7402, 'auc': 0.7394, 'zeros': 0},
        'M2 Logit lasso': {'tuned': 0.0012, 'before': 0.7429, 'acc': 0.7375, 'aucbefore': 0.7402, 'auc': 0.7383, 'zeros': 0},
        'M3 Probit ridge': {'tuned': 0.00086, 'before': 0.7339, 'acc': 0.7357, 'aucbefore': 0.7405, 'auc': 0.74, 'zeros': 0},
        'M3 Probit lasso': {'tuned': 0.00046, 'before': 0.7339, 'acc': 0.7339, 'aucbefore': 0.7405, 'auc': 0.7399, 'zeros': 0},
        'tree': {'tuned': 4.0, 'before': 0.7438, 'acc': 0.7438, 'aucbefore': 0.7469, 'auc': 0.7469, 'zeros': 0}}}

rows_out = []
def check_lam(label, mine, page):
    """Tuning values are printed on the page rounded to 2 or 3 digits, so compare within 5%."""
    ok = abs(mine - page) <= 0.05 * abs(page) if page else mine == 0
    rows_out.append((label, mine, page, mine - page, ok)); return ok
def check(label, mine, page):
    """Pass when the two numbers agree to 3 significant digits (relative difference below 0.1%, or equal when rounded)."""
    diff = mine - page
    s3 = lambda v: float(f"{v:.3g}")
    ok = (s3(mine) == s3(page)) or (abs(diff) <= 1e-3 * max(abs(page), 1e-12)) or abs(diff) < 5e-5
    rows_out.append((label, mine, page, diff, ok))
    return ok

# ---------------------------------------------------------------- shared tools
def standardizer(X):
    mu = X.mean(0); sd = X.std(0, ddof=1); sd = np.where((sd == 0) | ~np.isfinite(sd), 1.0, sd)
    return mu, sd

def load(name, part):
    d = pd.read_csv(os.path.join(DATA, name)).sort_values("row_id").reset_index(drop=True)
    p = pd.read_csv(os.path.join(DATA, part)).sort_values("row_id").reset_index(drop=True)
    assert (d.row_id.values == p.row_id.values).all()
    tr = np.where(p.set.values == "train")[0]; ho = np.where(p.set.values == "holdout")[0]
    K = int(p.fold.max())
    folds = [tr[p.fold.values[tr] == j + 1] for j in range(K)]
    return d, tr, ho, folds

def solve_lin(A, b, tol=1e-10):
    A = np.array(A, float); b = np.array(b, float); n = len(b)
    for c in range(n):                                    # Gaussian elimination, partial pivoting, as on the page
        p = c + int(np.argmax(np.abs(A[c:, c])))
        A[[c, p]] = A[[p, c]]; b[[c, p]] = b[[p, c]]
        if abs(A[c, c]) < tol:
            A[c, c] = 1; b[c] = 0; A[c + 1:, c] = 0; continue
        f = A[c + 1:, c] / A[c, c]
        A[c + 1:, c:] -= np.outer(f, A[c, c:]); b[c + 1:] -= f * b[c]
    x = np.zeros(n)
    for r in range(n - 1, -1, -1):
        x[r] = (b[r] - A[r, r + 1:] @ x[r + 1:]) / A[r, r]
    return x

def soft(v, t): return np.sign(v) * max(abs(v) - t, 0.0)
def sig3(x, d=2): return float(f"{x:.{d}g}") if x != 0 else 0.0

# ================================================================= TASK 1: REGRESSION
air, trA, hoA, foA = load("airbnb_sd_clean.csv", "partition_airbnb_seed10.csv")
Y = air.price_usd.values
NUM = ["bedrooms", "accommodates", "minimum_nights", "number_of_reviews", "review_scores_rating"]
ROOMS = ["Hotel room", "Private room", "Shared room"]
M = np.column_stack([air[NUM].values] + [(air.room_type == r).values.astype(float) for r in ROOMS])
RID = air.row_id.values
X = air.bedrooms.values.astype(float)               # key input (largest |correlation| with price)

def rmse(idx, pred): return math.sqrt(np.mean((Y[idx] - pred) ** 2))
def ols(F, y): return solve_lin(F.T @ F, F.T @ y)

def poly_fit(d):
    def fit(tr):
        mx = X[tr].mean(); sx = X[tr].std(ddof=1) or 1.0
        f = lambda x: np.column_stack([((x - mx) / sx) ** k for k in range(d + 1)])
        b = ols(f(X[tr]), Y[tr])
        return dict(beta=b, pred=lambda idx: f(X[idx]) @ b)
    return fit

def spline_fit(m):
    def fit(tr):
        mx = X[tr].mean(); sx = X[tr].std(ddof=1) or 1.0
        zs = (X[tr] - mx) / sx; lo, hi = zs.min(), zs.max()
        inner = sorted(set(np.quantile(zs, [j / (m + 1) for j in range(1, m + 1)])))   # type-7 quantiles, as on the page
        inner = [v for v in inner if lo < v < hi]
        xi = [lo] + inner + [hi]; K = len(xi)
        pos = lambda v: np.maximum(v, 0)
        d = lambda k, z: (pos(z - xi[k]) ** 3 - pos(z - xi[K - 1]) ** 3) / (xi[K - 1] - xi[k])
        f = lambda x: np.column_stack([np.ones(len(x)), (x - mx) / sx] +
                                      [d(k, (x - mx) / sx) - d(K - 2, (x - mx) / sx) for k in range(K - 2)])
        b = ols(f(X[tr]), Y[tr])
        return dict(beta=b, knots=[v * sx + mx for v in inner], interior=len(inner), pred=lambda idx: f(X[idx]) @ b)
    return fit

def mv_fit(tr):
    mu, sd = standardizer(M[tr]); F = lambda idx: np.column_stack([np.ones(len(idx)), (M[idx] - mu) / sd])
    b = ols(F(tr), Y[tr]); return dict(beta=b, pred=lambda idx: F(idx) @ b)

KG = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300]
def neighbours(trn, qs, kmax=300):
    """Prices of the kmax nearest training rows for each query row: distance rounded to 9 decimals, ties to the smaller row_id."""
    mu, sd = standardizer(M[trn]); T = (M[trn] - mu) / sd; Q = (M[qs] - mu) / sd
    rid = np.broadcast_to(RID[trn], (200, len(trn))); out = np.empty((len(qs), kmax))
    for s in range(0, len(qs), 200):
        q = Q[s:s + 200]; D = ((q[:, None, :] - T[None, :, :]) ** 2).sum(2)
        D = np.floor(D * 1e9 + 0.5) / 1e9
        o = np.lexsort((rid[:len(q)], D), axis=-1)[:, :kmax]
        out[s:s + 200] = Y[trn][o]
    return out
def knn_err(Ys, qs): return [math.sqrt(np.mean((Y[qs] - Ys[:, :k].mean(1)) ** 2)) for k in KG]

def eval_model(fit, tr, folds, ho):
    f = fit(tr)
    cvs = [rmse(h, fit(np.concatenate([g for t, g in enumerate(folds) if t != j]))["pred"](h)) for j, h in enumerate(folds)]
    return dict(ins=rmse(tr, f["pred"](tr)), cv=float(np.mean(cvs)), ho=rmse(ho, f["pred"](ho)), fit=f)

print("Regression: estimating the Part 3 candidates ...")
polys = [eval_model(poly_fit(d), trA, foA, hoA) for d in (1, 2, 3, 4)]
spl = eval_model(spline_fit(3), trA, foA, hoA)
mvo = eval_model(mv_fit, trA, foA, hoA)
# k-nearest neighbors (k = 10): in-sample, cross-validated and holdout errors from the same neighbour lists
N_tr = neighbours(trA, trA); N_ho = neighbours(trA, hoA)
N_cv = [neighbours(np.concatenate([g for t, g in enumerate(foA) if t != j]), h) for j, h in enumerate(foA)]
k10 = KG.index(10)
knn = dict(ins=knn_err(N_tr, trA)[k10], ho=knn_err(N_ho, hoA)[k10], cv=float(np.mean([knn_err(n, h)[k10] for n, h in zip(N_cv, foA)])))

names = ["Degree 1", "Degree 2", "Degree 3", "Degree 4", "Spline", "Linear multivariate", "kNN k=10"]
for nm, o in zip(names, polys + [spl, mvo, knn]):
    for key, lab in (("ins", "expected in-sample RMSE"), ("cv", "cross-validated RMSE"), ("ho", "holdout RMSE")):
        check(f"{nm}: {lab}", o[key], PAGE["reg"][nm][key])
for d, o in enumerate(polys):
    for k, b in enumerate(o["fit"]["beta"]): check(f"Degree {d+1}: coefficient beta{k}", b, PAGE["polybeta"][d][k])
for k, b in enumerate(spl["fit"]["beta"]): check(f"Spline: coefficient {k}", b, PAGE["splbeta"][k])
for k, b in enumerate(spl["fit"]["knots"]): check(f"Spline: interior knot {k+1}", b, PAGE["splknots"][k])
for k, b in enumerate(mvo["fit"]["beta"]): check(f"Linear multivariate: coefficient {k}", b, PAGE["mvbeta"][k])

cvmin = min(o["cv"] for o in polys); best = [o["cv"] for o in polys].index(cvmin)
for d in range(best):
    if polys[d]["cv"] <= cvmin * 1.005: best = d; break
print(f"Selected polynomial degree: {best+1} (page: {PAGE['best']})"); check("Selected polynomial degree", best + 1, PAGE["best"])

# ----- Part 4: tuning and regularization (regression)
LAM = [0.0] + [10 ** (-3 + 6 * j / 40) for j in range(41)]
def path(feat, typ):
    """feat(trn, ev) -> (Z, Ze); returns beta path, holdout path, cv path (ridge or lasso; y centered, intercept unpenalized)."""
    def prep(trn, ev):
        Z, Ze = feat(trn, ev); yb = Y[trn].mean(); yc = Y[trn] - yb; ye = Y[ev] - yb
        return dict(n=len(trn), G=Z.T @ Z, c=Z.T @ yc, syy=yc @ yc, Ge=Ze.T @ Ze, ce=Ze.T @ ye, sye=ye @ ye, ne=len(ev), w=None)
    full = prep(trA, hoA); fs = [prep(np.concatenate([g for t, g in enumerate(foA) if t != j]), h) for j, h in enumerate(foA)]
    def solve(g, lam):
        n, G, c = g["n"], g["G"], g["c"]; p = len(c)
        if lam == 0: return solve_lin(G, c)
        if typ == "ridge": return solve_lin(G + n * lam * np.eye(p), c)
        b = g["w"].copy() if g["w"] is not None else np.zeros(p); th = n * lam / 2
        for _ in range(20000):
            mx = 0
            for j in range(p):
                if G[j, j] < 1e-12: continue
                r = c[j] - G[j] @ b + G[j, j] * b[j]
                nb = soft(r, th) / G[j, j]; mx = max(mx, abs(nb - b[j])); b[j] = nb
            if mx < 1e-10: break
        return b
    err = lambda g, b: math.sqrt(max(g["sye"] - 2 * b @ g["ce"] + b @ g["Ge"] @ b, 0) / g["ne"])
    beta, ho, cv = [], [], []
    for lam in LAM:
        b = solve(full, lam); full["w"] = b; beta.append(b); ho.append(err(full, b))
        es = []
        for g in fs:
            g["w"] = solve(g, lam); es.append(err(g, g["w"]))
        cv.append(float(np.mean(es)))
    tuned = 0
    for i, v in enumerate(cv):
        if v <= cv[tuned] + 1e-9: tuned = i             # lowest cross-validated error; ties go to the larger lambda
    return dict(beta=beta, ho=ho, cv=cv, tuned=tuned)

def feat_poly(d):
    def f(trn, ev):
        mx = X[trn].mean(); sx = X[trn].std(ddof=1)
        raw = lambda idx: np.column_stack([((X[idx] - mx) / sx) ** k for k in range(1, d + 1)])
        mu, sd = standardizer(raw(trn)); return (raw(trn) - mu) / sd, (raw(ev) - mu) / sd
    return f
def feat_mv(trn, ev):
    mu, sd = standardizer(M[trn]); return (M[trn] - mu) / sd, (M[ev] - mu) / sd

print("Regression: Part 4 tuning paths ...")
P4 = {("poly", t): path(feat_poly(best + 1), t) for t in ("ridge", "lasso")}
P4.update({("mv", t): path(feat_mv, t) for t in ("ridge", "lasso")})
sp = [eval_model(spline_fit(m), trA, foA, hoA) for m in (1, 2, 3, 4, 5)]
spT = 0
for i, o in enumerate(sp):
    if o["cv"] < sp[spT]["cv"] - 1e-9: spT = i
cvk = [np.mean(c) for c in zip(*[knn_err(n, h) for n, h in zip(N_cv, foA)])]; hok = knn_err(N_ho, hoA)
kT = 0
for i, v in enumerate(cvk):
    if v < cvk[kT] - 1e-9: kT = i

def p4row(label, o, before):
    return label, o
for key, nm in ((("poly", "ridge"), "poly ridge"), (("poly", "lasso"), "poly lasso"), (("mv", "ridge"), "mv ridge"), (("mv", "lasso"), "mv lasso")):
    o = P4[key]; t = o["tuned"]
    check_lam(f"Part 4 {nm}: tuned lambda", LAM[t], PAGE["p4"][nm]["tuned"])
    check(f"Part 4 {nm}: holdout RMSE after tuning", o["ho"][t], PAGE["p4"][nm]["after"])
    if "lasso" in nm: check(f"Part 4 {nm}: coefficients set to 0", sum(abs(b) < 1e-9 for b in o["beta"][t]), PAGE["p4"][nm]["zeros"])
check("Part 4 spline: tuned interior knots", spT + 1, PAGE["p4"]["spline"]["tuned"])
check("Part 4 spline: holdout RMSE after tuning", sp[spT]["ho"], PAGE["p4"]["spline"]["after"])
check("Part 4 kNN: tuned k", KG[kT], PAGE["p4"]["knn"]["tuned"])
check("Part 4 kNN: holdout RMSE after tuning", hok[kT], PAGE["p4"]["knn"]["after"])
# acceptance test 4: at lambda = 0 the regularized fit reproduces the unregularized one
check("lambda = 0 (ridge, polynomial) holdout RMSE equals unregularized", P4[("poly", "ridge")]["ho"][0], polys[best]["ho"])
check("lambda = 0 (lasso, linear multivariate) holdout RMSE equals unregularized", P4[("mv", "lasso")]["ho"][0], mvo["ho"])

# ================================================================= TASK 2: CLASSIFICATION
hm, trC, hoC, foC = load("hmda_ca_clean.csv", "partition_hmda_seed10.csv")
YC = hm.denied.values.astype(int); RC = hm.row_id.values
NUMN = ["income", "loan_amount", "property_value", "loan_to_value_ratio", "loan_term"]
PURP = ["Home improvement", "Refinancing", "Cash-out refinancing", "Other purpose"]
FC = np.column_stack([hm[NUMN].values, hm.open_end_loc.values] + [(hm.loan_purpose == q).values.astype(float) for q in PURP]).astype(float)
MODN = ["M1 Linear probability", "M2 Logit", "M3 Probit", "M4 Classification tree"]

def metric(y, p):
    acc = float(np.mean((p >= 0.5).astype(int) == y))
    P = y.sum(); Nn = len(y) - P; r = rankdata(p)                       # AUC = Mann-Whitney statistic; ties count one half
    return dict(acc=acc, auc=float((r[y == 1].sum() - P * (P + 1) / 2) / (P * Nn)))

def solve_quad(A, c, lam, typ, warm):
    p = len(c)
    if lam == 0: return solve_lin(A, c, 1e-12)
    if typ == "ridge":
        D = np.diag([0.0] + [2 * lam] * (p - 1)); return solve_lin(A + D, c, 1e-12)
    b = warm.copy() if warm is not None else np.zeros(p)
    for _ in range(20000):
        mx = 0
        for j in range(p):
            if A[j, j] < 1e-12: continue
            r = c[j] - A[j] @ b + A[j, j] * b[j]
            nb = (r if j == 0 else soft(r, lam)) / A[j, j]; mx = max(mx, abs(nb - b[j])); b[j] = nb
        if mx < 1e-13: break
    return b

def add1(Z): return np.column_stack([np.ones(len(Z)), Z])
def fit_lpm(Z, y, lam, typ, warm=None):
    X1 = add1(Z); n = len(y); return dict(beta=solve_quad(2 * X1.T @ X1 / n, 2 * X1.T @ y / n, lam, typ, warm), iters=1)
def clip(m): return np.clip(m, 1e-12, 1 - 1e-12)
def link_mu(link, e): return clip(1 / (1 + np.exp(-e)) if link == "logit" else norm.cdf(e))
def fit_glm(Z, y, link, lam, typ, warm=None):
    X1 = add1(Z); n, p = X1.shape; b = warm.copy() if warm is not None else np.zeros(p)
    def obj(bb):
        m = link_mu(link, X1 @ bb); s = -np.mean(np.where(y == 1, np.log(m), np.log(1 - m)))
        if lam > 0: s += lam * np.sum(bb[1:] ** 2) if typ == "ridge" else lam * np.sum(np.abs(bb[1:]))
        return s
    cur = obj(b); it = 0
    while it < 100:
        e = X1 @ b; m = link_mu(link, e)
        if link == "logit": w = m * (1 - m); s = y - m
        else: d = norm.pdf(e); w = d * d / (m * (1 - m)); s = d * (y - m) / (m * (1 - m))
        wz = w * e + s
        G = (X1 * (w / n)[:, None]).T @ X1; c = X1.T @ wz / n
        nb = solve_quad(G, c, lam, typ, b)
        t = 1.0; cand = nb; co = obj(cand)
        while co > cur + 1e-14 and t > 1e-4:                       # step halving
            t /= 2; cand = b + t * (nb - b); co = obj(cand)
        d_ = np.max(np.abs(cand - b)); b = cand; cur = co; it += 1
        if d_ < 1e-10: break
    return dict(beta=b, iters=it)

def toprob(kind, e): return e if kind == "lpm" else 1 / (1 + np.exp(-e)) if kind == "logit" else norm.cdf(e)

# ---- classification tree (Gini impurity, binary splits on the raw inputs, minimum leaf 5, maximum depth 10)
ML, MAXD = 5, 10
def grow(rows):
    gi = lambda n, pos: 2 * (pos / n) * (1 - pos / n)
    def node(idx, d):
        n = len(idx); pos = int(YC[idx].sum()); nd = dict(n=n, pos=pos)
        if d >= MAXD or pos == 0 or pos == n or n < 2 * ML: return nd
        best = None; bv = gi(n, pos) - 1e-12
        for f in range(FC.shape[1]):
            o = idx[np.lexsort((RC[idx], FC[idx, f]))]; v = FC[o, f]; lp = np.cumsum(YC[o])
            k = np.arange(n - 1); nl = k + 1; nr = n - nl; lpk = lp[:-1]
            ok = (v[:-1] != v[1:]) & (nl >= ML) & (nr >= ML)
            val = np.full(n - 1, np.inf)
            val[ok] = (nl[ok] * gi(nl[ok], lpk[ok]) + nr[ok] * gi(nr[ok], pos - lpk[ok])) / n
            for kk in np.nonzero(val < bv - 1e-12)[0]:              # same first-better-than-best rule as the page
                if val[kk] < bv - 1e-12: bv = val[kk]; best = (f, (v[kk] + v[kk + 1]) / 2)
        if best is None: return nd
        f, t = best; nd.update(f=f, t=t, l=node(idx[FC[idx, f] <= t], d + 1), r=node(idx[FC[idx, f] > t], d + 1)); return nd
    return node(np.asarray(rows), 0)
def tree_prob(tree, idx, depth):
    out = np.empty(len(idx))
    def go(nd, ii, pos, d):
        if len(ii) == 0: return
        if "l" not in nd or d >= depth: out[pos] = nd["pos"] / nd["n"]; return
        m = FC[ii, nd["f"]] <= nd["t"]; go(nd["l"], ii[m], pos[m], d + 1); go(nd["r"], ii[~m], pos[~m], d + 1)
    go(tree, np.asarray(idx), np.arange(len(idx)), 0); return out

def eval_c(kind, tr, folds, ho, depth=4):
    def fit(trn):
        if kind == "tree":
            t = grow(trn); return dict(pred=lambda idx: tree_prob(t, idx, depth), tree=t)
        mu, sd = standardizer(FC[trn]); Z = (FC[trn] - mu) / sd; y = YC[trn].astype(float)
        f = fit_lpm(Z, y, 0, "ridge") if kind == "lpm" else fit_glm(Z, y, kind, 0, "ridge")
        return dict(beta=f["beta"], iters=f["iters"], pred=lambda idx: toprob(kind, add1((FC[idx] - mu) / sd) @ f["beta"]))
    f = fit(tr); cv = [metric(YC[h], fit(np.concatenate([g for t, g in enumerate(folds) if t != j]))["pred"](h)) for j, h in enumerate(folds)]
    return dict(ins=metric(YC[tr], f["pred"](tr)), ho=metric(YC[ho], f["pred"](ho)), p_ho=f["pred"](ho), fit=f,
                cv=dict(acc=float(np.mean([c["acc"] for c in cv])), auc=float(np.mean([c["auc"] for c in cv]))))

print("Classification: estimating the Part 7 candidates ...")
ms = [eval_c(k, trC, foC, hoC) for k in ("lpm", "logit", "probit", "tree")]
for nm, o in zip(MODN, ms):
    for key, lab in (("ins", "in-sample"), ("cv", "cross-validated"), ("ho", "holdout")):
        for met in ("acc", "auc"):
            check(f"{nm}: {lab} {'accuracy' if met == 'acc' else 'AUC'}", o[key][met], PAGE["cls"][nm][key + met])
    p = o["p_ho"] >= 0.5; y = YC[hoC]
    for lab, val in (("TN", int(((~p) & (y == 0)).sum())), ("FP", int((p & (y == 0)).sum())), ("FN", int(((~p) & (y == 1)).sum())), ("TP", int((p & (y == 1)).sum()))):
        check(f"{nm}: holdout confusion matrix {lab}", val, PAGE["cls"][nm][lab])
for i, nm in enumerate(MODN[:3]):
    for k, b in enumerate(ms[i]["fit"]["beta"]): check(f"{nm}: coefficient {k} (standardized inputs)", b, PAGE["clsbeta"][i][k])
    check(f"{nm}: iterations", ms[i]["fit"]["iters"], PAGE["iters"][i])

best_acc = max(o["cv"]["acc"] for o in ms); sel = next(i for i, o in enumerate(ms) if o["cv"]["acc"] >= best_acc - 0.001 - 1e-12)
print(f"Selected classification model: M{sel+1} (page: M{PAGE['clssel']})"); check("Selected classification model", sel + 1, PAGE["clssel"])

# ----- Part 8: tuning and regularization (classification)
LAMC = [0.0] + [10 ** (-4 + 4 * j / 30) for j in range(31)]
def pathC(kind, typ):
    sets = [(trC, hoC)] + [(np.concatenate([g for t, g in enumerate(foC) if t != j]), h) for j, h in enumerate(foC)]
    res = []
    for trn, ev in sets:
        mu, sd = standardizer(FC[trn]); Z = (FC[trn] - mu) / sd; y = YC[trn].astype(float); Ze = (FC[ev] - mu) / sd; w = None; r = []
        for lam in LAMC:
            f = fit_lpm(Z, y, lam, typ, w) if kind == "lpm" else fit_glm(Z, y, kind, lam, typ, w); w = f["beta"]
            r.append((f["beta"], metric(YC[ev], toprob(kind, add1(Ze) @ f["beta"]))))
        res.append(r)
    cv = [float(np.mean([res[j][i][1]["acc"] for j in range(1, len(res))])) for i in range(len(LAMC))]
    tuned = 0
    for i, v in enumerate(cv):
        if v >= cv[tuned] - 1e-12: tuned = i                       # ties go to the larger lambda
    return dict(beta=[r[0] for r in res[0]], ho=[r[1] for r in res[0]], cv=cv, tuned=tuned)

print("Classification: Part 8 tuning paths ...")
KINDS = ["lpm", "logit", "probit"]
for i, kd in enumerate(KINDS):
    for t in ("ridge", "lasso"):
        o = pathC(kd, t); ti = o["tuned"]; key = f"{MODN[i]} {t}"; pg = PAGE["p8"][key]
        check_lam(f"Part 8 {key}: tuned lambda", LAMC[ti], pg["tuned"])
        check(f"Part 8 {key}: holdout accuracy after tuning", o["ho"][ti]["acc"], pg["acc"])
        check(f"Part 8 {key}: holdout AUC after tuning", o["ho"][ti]["auc"], pg["auc"])
        if t == "lasso": check(f"Part 8 {key}: coefficients set to 0", sum(abs(b) < 1e-9 for b in o["beta"][ti][1:]), pg["zeros"])
        # acceptance test 4: lambda = 0 reproduces the Part 7 coefficients
        if t == "ridge":
            for k, b in enumerate(o["beta"][0]): check(f"{MODN[i]}: lambda = 0 coefficient {k} equals Part 7", b, ms[i]["fit"]["beta"][k])
trees = {}
tr_full = grow(trC); tr_f = [grow(np.concatenate([g for t, g in enumerate(foC) if t != j])) for j in range(len(foC))]
cvT = []; hoT = []
for d in range(1, MAXD + 1):
    cvT.append(float(np.mean([metric(YC[h], tree_prob(tf, h, d))["acc"] for tf, h in zip(tr_f, foC)])))
    hoT.append(metric(YC[hoC], tree_prob(tr_full, hoC, d)))
tT = 0
for i, v in enumerate(cvT):
    if v > cvT[tT] + 1e-12: tT = i
check("Part 8 tree: tuned depth", tT + 1, PAGE["p8"]["tree"]["tuned"])
check("Part 8 tree: holdout accuracy after tuning", hoT[tT]["acc"], PAGE["p8"]["tree"]["acc"])
check("Part 8 tree: holdout AUC after tuning", hoT[tT]["auc"], PAGE["p8"]["tree"]["auc"])

# ================================================================= report
print("\n%-72s %14s %14s %11s  %s" % ("Quantity", "Python", "Page", "Difference", "3 sig. digits"))
for lab, a, b, d, ok in rows_out:
    print("%-72s %14.6g %14.6g %11.2e  %s" % (lab, a, b, d, "OK" if ok else "DIFFERENT"))
bad = [r for r in rows_out if not r[4]]
print(f"\n{len(rows_out) - len(bad)} of {len(rows_out)} quantities agree with the page to 3 significant digits.")
if bad: print("Differences:", *[r[0] for r in bad], sep="\n  ")
sys.exit(1 if bad else 0)
