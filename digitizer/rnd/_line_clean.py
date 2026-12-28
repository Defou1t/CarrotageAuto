r"""_line_clean.py — §6.415: ИЗ ПОЧТИ РАВНЫХ ПО УВЕРЕННОСТИ — САМУЮ ЧИСТУЮ ЛИНИЮ. Выбор трассы учён на «верна / нет», а верные кандидаты слота
различаются по лишнему в сотни раз. Модель P5 = P(кандидат верен И дальше 10 px от эталона ≤ 5% его строк) по признакам выбора + P второго яруса
(вне фолда — фолды стенда); правило `auto.line_choice.clean_pick` (ручка `cv.lc_clean` = «δP,запас») — после дорожки целиком (`lc_joint_set`).
  _line_clean.py --ver v24 --sfx rgx [--grid 0.05:0.2 …] [--save]     --save: line_clean_f0…f4, _all — рядом с моделями выбора (повтор); _prod — для боевой модели
"""
import sys, argparse, json, os, pickle, time; from pathlib import Path; sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from multiprocessing import Pool
import numpy as np, auto
from _rg_all import TS
from auto.line_choice import _clusters, clean_pick, joint_sets

CLEAN = .05


def read(f):
    r = pickle.load(open(f, "rb")); return r["sheet"], {(i, c["k"]): c["ext"] for i, s in enumerate(r["slots"]) for c in s["cands"] if "ext" in c}, _clusters(r["cands"])


def fit(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier as HC
    return [HC(max_iter=300, learning_rate=.06, max_leaf_nodes=31, l2_regularization=1., max_features=.5, random_state=s).fit(X, y) for s in range(3)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ver", default="v24"); ap.add_argument("--sfx", default="rgx"); ap.add_argument("--mu", type=float, default=.15)
    ap.add_argument("--grid", nargs="+", default=["0.02:0.1", "0.05:0.1", "0.05:0.2", "0.1:0.2", "0.1:0.3"]); ap.add_argument("--save", action="store_true"); a = ap.parse_args(); t0 = time.time()
    hA = {l.strip() for l in (TS / "holdoutA_sheets.txt").read_text(encoding="utf-8").splitlines() if l.strip()}; C = TS / "rungraph" / f"clean_labels_{a.sfx}.pkl"; d = TS / f"line_choice_{a.ver}"
    if not C.exists():
        with Pool(4) as p: L = {s: (e, c) for s, e, c in p.imap_unordered(read, [f for q in ("line_choice", "line_choice_out") for f in sorted((TS / f"{q}_{a.sfx}").glob("*.pkl"))], chunksize=16)}
        pickle.dump(L, open(C, "wb"), protocol=4)
    L = pickle.load(open(C, "rb")); D = pickle.load(open(TS / "rungraph" / f"assign_lca_{a.ver}.pkl", "rb")); Z = pickle.load(open(TS / f"lca_{a.ver}.pkl", "rb")); R = [(x[0], x[1], x[2]) for x in Z["rows"]]
    X = np.column_stack([np.asarray(Z["X"], np.float32), np.asarray(Z["P"], np.float32)]); del Z; FO = json.load(open(d / "line_choice_folds.json", encoding="utf-8")); f = np.array([FO.get(r[0], -1) for r in R])
    ext = np.array([L[r[0]][0].get(r[1:], np.nan) for r in R]); has = {s: set(q[1]) for s, q in D.items()}; use = np.array([r[1] in has.get(r[0], ()) for r in R]) & ((X[:, -1] >= .01) | np.isfinite(ext)); y = np.nan_to_num(ext, nan=1.) <= CLEAN
    print(f"строк {len(R)}, в обучении {int(use.sum())}, чистых {int((use & y).sum())}; {time.time() - t0:.0f} с"); q = np.full(len(R), np.nan)
    for k in (0, 1, 2, 3, 4, -1):                                       # −1 — сорт A: модель поля и вне поля
        m = use & (f >= 0) & (f != k); M = fit(X[m], y[m]); te = f == k; q[te] = np.mean([g.predict_proba(X[te])[:, 1] for g in M], 0)
        if a.save: put(d / ("line_clean_all.pkl" if k < 0 else f"line_clean_f{k}.pkl"), M, X.shape[1])
    if a.save: put(d / "line_clean_prod.pkl", fit(X[use], y[use]), X.shape[1]); print("модели сохранены:", d)
    print(f"P5 вне фолда готова; {time.time() - t0:.0f} с"); S = {}; res = {}
    for r, v in zip(R, q.tolist()): S.setdefault(r[0], {})[r[1:]] = v
    G = {}
    for sh, (nm, tr, T, by, ch) in D.items():
        P = {(si, k): v[0] for si, e in by.items() for k, v in e.items()}; g = {si: ch[nm[si]] if nm[si] in ch else max((k for k, v in e.items() if v[2]), key=lambda k: e[k][0], default=None) for si, e in by.items()}; g0 = dict(g)
        for ss, sets in T: g.update(joint_sets([si for si in ss if si in by], sets, g0, P, a.mu))
        G[sh] = (g, P)
    for gr in ["-"] + a.grid:
        dp, mg = (0, 0) if gr == "-" else map(float, gr.split(":")); N = {sh: g if gr == "-" else {**g, **clean_pick(sorted(D[sh][3]), g, P, S[sh], L[sh][1], dp, mg)} for sh, (g, P) in G.items()}; s = f"  {gr:10s}"; res[gr] = N
        for grp in ("поле+вне", "сорт A"):
            e = np.array([L[sh][0][si, g[si]] for sh, g in N.items() if (sh in hA) == (grp == "сорт A") for si in D[sh][1] if (si, g.get(si)) in L[sh][0]]); s += f" | {grp}: верных {len(e)}, лишнего {e.mean():.2%} (медиана {np.median(e):.2%}), ≤ 5% {(e <= .05).sum()}, ≤ 10% {(e <= .1).sum()}"
        print(s + f" | замен {sum(N[sh][si] != G[sh][0][si] for sh in N for si in N[sh])}")
    pickle.dump({"P5": S, "choice": res}, open(TS / "rungraph" / f"clean_{a.ver}.pkl", "wb"), protocol=4)


def put(p, M, n):
    t = p.with_suffix(".tmp"); pickle.dump({"kind": "clean", "ms": M, "n": n, "clean": CLEAN}, open(t, "wb"), protocol=4); os.replace(t, p)


if __name__ == "__main__": main()
