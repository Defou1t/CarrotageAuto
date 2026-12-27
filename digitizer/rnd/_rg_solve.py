r"""_rg_solve.py — §6.411 ШАГ 2: K путей трека сразу по кускам туши. Поток минимальной стоимости + разбор слияний.

  _rg_solve.py [--lam 30] [--restart 6] [--pair hand|gbm|oracle] [--link gbm|oracle]
"""
import sys, argparse, json, pickle, time
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                                  # иначе каждый процесс резервирует 1.6 ГБ под 32 потока
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from _rungraph import OUT, slots_of, sheets_of, TS

FE = OUT / "feats"
BIN = 25


def link_x(r):
    """признаки связи: геометрия и след туши (_rg_link) + вид: разности ручных отпечатков и расстояние по сети"""
    if not len(r["IJ"]): return np.zeros((0, r["F"].shape[1] + 10))
    i, j = r["IJ"].T; d = np.abs(r["V"][i] - r["V"][j]); q = ((r["Q"][i] - r["Q"][j]) ** 2).sum(1) if "Q" in r else np.zeros(len(i)); return np.concatenate([r["F"], d, q[:, None]], 1)


def link_prob(recs, seed=0):
    """вероятность связи для каждого листа — модель, не видевшая его скважину"""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    fo = folds_of(recs, seed); out = [None] * len(recs); X = [link_x(r) for r in recs]
    for k in range(5):
        tr = [q for q, r in enumerate(recs) if fo[r["well"]] != k]; m = H(max_iter=250, learning_rate=.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(np.concatenate([X[q] for q in tr]), np.concatenate([recs[q]["lab"] for q in tr]))
        for q, r in enumerate(recs):
            if fo[r["well"]] == k: out[q] = m.predict_proba(X[q])[:, 1] if len(X[q]) else np.zeros(0)
    return out


def flow(r, p, lam, restart):
    """→ (потоки кусков, связи с потоком [(i, j, m)]; j = −1 — конец, i = −1 — начало; узлы ≥ N — «разрыв» по строкам)"""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    T, IJ, K = r["T"], r["IJ"], r["k"]; N = len(T); Y0 = np.array([t["y0"] for t in T]); Y1 = np.array([t["y1"] for t in T]); L = Y1 - Y0 + 1
    nb = r["H"] // BIN + 2; hub = lambda b: N + b; M = N + nb
    src, dst, c, ub = [], [], [], []
    add = lambda i, j, w, u: (src.append(i), dst.append(j), c.append(w), ub.append(u))
    for (i, j), q in zip(IJ, p): add(int(i), int(j), lam * -np.log(np.clip(q, 1e-4, 1)), K)
    for i in range(N):
        add(i, hub(int(-(-Y1[i] // BIN))), lam * restart, K); add(hub(int(Y0[i] // BIN)), i, 0.0, K)
        add(-1, i, 0.0, K); add(i, -1, 0.0, K)
    for b in range(nb - 1): add(hub(b), hub(b + 1), 0.0, K)
    src, dst, c, ub = map(np.array, (src, dst, c, ub)); A = len(src)
    pbar = np.array([.5 * (e["p"] + b["p"]) for e, b in zip(r["E"], r["B"])]); n1 = A + np.arange(N); n2 = A + N + np.arange(N)
    cost = np.concatenate([c, -L * pbar, .02 * L]); up = np.concatenate([ub, np.ones(N), np.full(N, K)])
    ro, co, va = [], [], []
    inn = np.flatnonzero(dst >= 0); ou = np.flatnonzero(src >= 0)
    ro += [dst[inn], M + src[ou]]; co += [inn, ou]; va += [np.ones(len(inn)), np.ones(len(ou))]             # вход(i) − f(i) = 0; выход(i) − f(i) = 0
    for v in (n1, n2):
        ro += [np.arange(N), M + np.arange(N)]; co += [v, v]; va += [-np.ones(N), -np.ones(N)]
    hb = np.arange(N, M)                                                                                  # у «разрыва»: вход − выход = 0
    io = np.isin(dst, hb); oo = np.isin(src, hb); ro_h = np.concatenate([dst[io], src[oo]]); co_h = np.concatenate([np.flatnonzero(io), np.flatnonzero(oo)])
    va_h = np.concatenate([np.ones(io.sum()), -np.ones(oo.sum())]); RO, CO, VA = np.concatenate(ro), np.concatenate(co), np.concatenate(va)
    kp = ~((RO >= N) & (RO < M)) & ~(RO >= M + N); RO, CO, VA = RO[kp], CO[kp], VA[kp]
    RO = np.concatenate([RO, ro_h, np.full((src == -1).sum(), 2 * M)]); CO = np.concatenate([CO, co_h, np.flatnonzero(src == -1)]); VA = np.concatenate([VA, va_h, np.ones((src == -1).sum())])
    b = np.zeros(2 * M + 1); b[2 * M] = K
    use = np.unique(RO); mp = np.full(2 * M + 1, -1); mp[use] = np.arange(len(use))
    R = linprog(cost, A_eq=coo_matrix((VA, (mp[RO], CO)), shape=(len(use), len(cost))).tocsr(), b_eq=b[use], bounds=np.stack([np.zeros(len(cost)), up], 1), method="highs")
    f = np.round(R.x[:A]).astype(int); s = np.flatnonzero(f > 0)
    return [(int(src[q]), int(dst[q]), int(f[q])) for q in s], N


def folds_of(recs, seed=0):
    W = sorted({r["well"] for r in recs}); return {w: i % 5 for i, w in enumerate(np.random.default_rng(seed).permutation(W))}


def loc_feats(r, i, j):
    """признаки местного перехода «кусок до слияния → кусок после»: ход + вид"""
    e, b = r["E"][i], r["B"][j]; dy = max(r["T"][j]["y0"] - r["T"][i]["y1"], 0); dx = b["x"] - e["x"]; c = lambda s: np.clip(s, -40, 40); u, v = r["V"][i], r["V"][j]
    return [min(abs(dx - c(e["s"]) * dy), abs(dx - c(b["s"]) * dy), abs(dx)), abs(dx), abs(dx - c(e["sl"]) * dy), abs(e["s"] - b["s"]), abs(e["sl"] - b["sl"]), dy, float(np.linalg.norm(u[:3] - v[:3])), float(np.abs(u[:3] - v[:3]).max()),
            float(abs((u[0] - u[2]) - (v[0] - v[2]))), float(np.linalg.norm(u[3:6] - v[3:6])), abs(u[6] - v[6]), abs(u[7] - v[7]), abs(u[8] - v[8]), min(len(r["T"][i]["c"]), 300), min(len(r["T"][j]["c"]), 300), float(((r["Q"][i] - r["Q"][j]) ** 2).sum()) if "Q" in r else 0.0]


def sqd(r, i, j):
    """квадраты разностей отпечатков: 9 ручных чисел и (если есть) расстояние по сети"""
    d = (r["V"][i] - r["V"][j]) ** 2; return np.append(d, ((r["Q"][i] - r["Q"][j]) ** 2).sum()) if "Q" in r else d


def merges(r, cap=400):
    """слияния по эталону: (a1, b1, a2, b2) — переходы двух кривых, пересекающиеся по строкам"""
    T, own = r["T"], r["own"]; by = {}
    for i, o in enumerate(own):
        if len(o) == 1 and len(T[i]["c"]) >= 12: by.setdefault(next(iter(o)), []).append(i)
    tr = {}
    for g, v in by.items():
        L = []
        for i in sorted(v, key=lambda i: T[i]["y0"]):
            if not L or T[i]["y0"] >= T[L[-1]]["y1"] - 4: L.append(i)
        tr[g] = [(i, j) for i, j in zip(L, L[1:]) if 0 <= T[j]["y0"] - T[i]["y1"] + 4 <= 304]
    n = sorted(tr); X = [(a1, b1, a2, b2) for p, A in enumerate(n) for B in n[p + 1:] for a1, a2 in tr[A] for b1, b2 in tr[B] if T[b2]["y0"] >= T[a1]["y1"] - 4 and T[b1]["y1"] <= T[a2]["y0"] + 4]
    return X if len(X) <= cap else [X[k] for k in np.random.default_rng(0).permutation(len(X))[:cap]]


def ident_models(recs, seed=0):
    """вне скважины: веса метрики отпечатка (та же линия — другая, пары кусков трека на любом расстоянии) и модель местного перехода"""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.metrics import roc_auc_score
    fo = folds_of(recs, seed); D = []; rng = np.random.default_rng(1)
    for r in recs:
        S = [i for i, o in enumerate(r["own"]) if len(o) == 1 and len(r["T"][i]["c"]) >= 15]; g = [next(iter(r["own"][i])) for i in S]; X, y = [], []
        if len(set(g)) >= 2:
            for a, b in rng.integers(0, len(S), (1500, 2)):
                if a != b: X.append(sqd(r, S[a], S[b])); y.append(g[a] != g[b])
        M = merges(r); nf = 10 if "Q" in r else 9; D.append((np.array(X).reshape(-1, nf), np.array(y, bool), M, np.array([loc_feats(r, i, j) for a1, b1, a2, b2 in M for i, j in ((a1, a2), (b1, b2), (a1, b2), (b1, a2))]).reshape(-1, 16)))
    out = [None] * len(recs); P, Y, ok = [], [], []
    for k in range(5):
        tr = [q for q, r in enumerate(recs) if fo[r["well"]] != k]; X = np.concatenate([D[q][0] for q in tr]); y = np.concatenate([D[q][1] for q in tr]); s = X.mean(0) + 1e-6
        w = np.zeros(nf); act = list(range(nf))                                                    # веса метрики неотрицательны: отрицательные выбрасываем
        while act:
            m = LR(max_iter=500, class_weight="balanced").fit(X[:, act] / s[act], y)
            if (m.coef_[0] >= 0).all(): w[act] = m.coef_[0] / s[act]; break
            act = [q for q, c in zip(act, m.coef_[0]) if c > 0]
        Z = np.concatenate([D[q][3] for q in tr]); lz = np.tile([1, 1, 0, 0], len(Z) // 4); h = H(max_iter=200, learning_rate=.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(Z, lz)
        for q, r in enumerate(recs):
            if fo[r["well"]] == k:
                out[q] = (w, h); P.append(D[q][0] @ w); Y.append(D[q][1])
                if len(D[q][3]):
                    c = -np.log(np.clip(h.predict_proba(D[q][3])[:, 1], 1e-4, 1)).reshape(-1, 4); ok += (c[:, 0] + c[:, 1] < c[:, 2] + c[:, 3]).tolist()
    return out, roc_auc_score(np.concatenate(Y), np.concatenate(P)), float(np.mean(ok)), len(ok)


def hand_cost(mem, xe, se, b, dy):
    """чем продолжение не похоже на пришедшую линию: ход + стиль"""
    ext = min(abs(b["x"] - xe - np.clip(se, -40, 40) * max(dy, 0)), abs(b["x"] - xe), 80.0)
    return ext / 10 + np.abs(mem["col"] - b["col"]).max() / 15 + abs(np.log((mem["rough"] + .1) / (b["rough"] + .1))) + abs(np.log((mem["amp"] + .1) / (b["amp"] + .1))) + abs(mem["w"] - b["w"]) / 4


def untangle(r, fl, N, pair):
    """поток → K путей (списки узлов); на общем узле пришедшие и уходящие спариваются по непохожести"""
    from scipy.optimize import linear_sum_assignment as lsa
    T, E, B, own = r["T"], r["E"], r["B"], r["own"]; out, st = {}, []
    for i, j, m in fl:
        if i == -1: st += [j] * m
        else: out.setdefault(i, []).extend([j] * m)
    key = lambda v: (T[v]["y0"], 1) if v < N else ((v - N) * BIN, 0)
    paths = [[] for _ in st]; at = {}
    for k, j in enumerate(st): at.setdefault(j, []).append(k)
    import heapq
    hp = [(key(j), j) for j in at]; heapq.heapify(hp); done = set(); mem = [None] * len(st)
    while hp:
        _, v = heapq.heappop(hp)
        if v in done: continue
        done.add(v); ks = at.pop(v); go = out.get(v, [])
        if v < N:
            for k in ks:
                if len(ks) == 1 and (len(T[v]["c"]) >= 15 or mem[k] is None): mem[k] = dict(E[v], y1=T[v]["y1"], own=own[v])
                paths[k].append(v)
        if len(ks) > 1 and len(set(go)) > 1:
            C = np.zeros((len(ks), len(go)))
            for a, k in enumerate(ks):
                for q, j in enumerate(go):
                    if j < 0 or j >= N or mem[k] is None: C[a, q] = 6.0; continue
                    if pair == "oracle": C[a, q] = 0.0 if mem[k]["own"] & own[j] else 5.0
                    else: C[a, q] = hand_cost(mem[k], mem[k]["x"], mem[k]["s"], B[j], T[j]["y0"] - mem[k]["y1"])
            ra, cq = lsa(C); nx = {ks[a]: go[q] for a, q in zip(ra, cq)}
        else: nx = dict(zip(ks, go))
        for k, j in nx.items():
            if j >= 0: at.setdefault(j, []).append(k); heapq.heappush(hp, (key(j), j))
    return paths


def coords(r, path, shared):
    """путь → {строка листа: x}; внутри общего куска линия идёт от места входа к месту выхода"""
    T, y0, x0 = r["T"], r["y0"], r["x0"]; out = {}
    for q, v in enumerate(path):
        t = T[v]; c = t["c"]; n = len(c)
        if shared.get(v, 1) > 1:
            xa = T[path[q - 1]]["c"][-1] if q else c[0]; xb = T[path[q + 1]]["c"][0] if q + 1 < len(path) else c[-1]
            if n <= 12: c = np.clip(np.linspace(xa, xb, n), t["a"], t["b"])
            else:
                w0, w1 = max(1, t["b"][0] - t["a"][0]), max(1, t["b"][-1] - t["a"][-1])
                c = t["a"] + np.linspace(np.clip((xa - t["a"][0]) / w0, 0, 1), np.clip((xb - t["a"][-1]) / w1, 0, 1), n) * (t["b"] - t["a"])
        for k in range(n):
            if t["y0"] + k + y0 not in out: out[t["y0"] + k + y0] = float(c[k]) + x0
    return out


def solve_one(job):
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _cand_ceiling import _tree, dense_tr
    from _line_choice_scan import honest_d
    f, p, a = job; r = pickle.load(open(f, "rb")); t0 = time.time(); r["k"] += a["kplus"]
    if a["emb"]: r["Q"] = np.load(OUT / "emb_vec" / a["emb"] / (Path(f).stem + ".npy"))
    if a["link"] == "oracle": p = np.where(r["lab"], .98, .002)
    fl, N = flow(r, p, a["lam"], a["restart"]); sh = {}
    if a["pair"] == "ident":
        from _rg_ident import identify, reroute
        w, h = a["mod"]; L = np.array([len(t["c"]) for t in r["T"]], float); loc = lambda Q: -np.log(np.clip(h.predict_proba([loc_feats(r, i, j) for i, j in Q])[:, 1], 1e-3, 1))
        sm = dict(E=np.concatenate([r["V"] * np.sqrt(w[:9])] + ([r["Q"] * np.sqrt(w[9])] if "Q" in r else []), 1), L=L, T=a["temp"]); P = identify(r, fl, N, sm, loc, w_id=a["wid"])
        if a["sweeps"]: P = reroute(r, P, p, sm, a["lam"], a["restart"], eta=a["eta"], sweeps=a["sweeps"])
    else:
        P = untangle(r, fl, N, a["pair"])
    for q in P:
        for v in q: sh[v] = sh.get(v, 0) + 1
    D = [dense_tr(c) for c in (coords(r, q, sh) for q in P) if len(c) >= 50]; TR = [_tree(d) for d in D]
    n = next(q for q in sheets_of(str(TS / "segpath_sheets60.txt")) if q.name == r["sheet"]); G = {c["name"]: dense(c) for c in extract(str(n))["curves"]}; res = []
    for nm, s in slots_of(r["sheet"]).items():
        g = G.get(nm)
        if s[1] != r["track"] or not s[4] or not g or len(g) < 50: continue
        tg = _tree(g); h = [honest_d(D[k], TR[k], g, tg) for k in range(len(D))]; b = min(h, key=lambda q: (not q[0], q[2])) if h else (False, 0, 99)
        res.append((r["sheet"], r["track"], nm, bool(s[0]), bool(b[0]), float(b[1]), float(b[2])))
    if a.get("save"): pickle.dump([pack(d) for d in D], open(OUT / a["save"] / (Path(f).stem + ".pkl"), "wb"), protocol=4)
    return res, time.time() - t0


def pack(tr):
    return np.fromiter(tr.keys(), np.int64, len(tr)), np.fromiter(tr.values(), np.float64, len(tr))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lam", type=float, nargs="+", default=[30.0]); ap.add_argument("--restart", type=float, default=60.0)
    ap.add_argument("--pair", default="ident"); ap.add_argument("--link", default="gbm"); ap.add_argument("--save", default=""); ap.add_argument("--procs", default=5); ap.add_argument("--dir", default="feats_b"); ap.add_argument("--kplus", type=int, default=0); ap.add_argument("--temp", type=float, default=60.0); ap.add_argument("--emb", default=""); ap.add_argument("--sweeps", type=int, default=0); ap.add_argument("--eta", type=float, default=1.0); ap.add_argument("--wid", type=float, default=1.0); a = ap.parse_args(); t0 = time.time()
    fs = sorted((OUT / a.dir).glob("*.pkl")); recs = [pickle.load(open(f, "rb")) for f in fs]; ch = OUT / f"models_{a.dir}_{a.emb or 'hand'}.pkl"
    if a.emb:
        for f, r in zip(fs, recs): r["Q"] = np.load(OUT / "emb_vec" / a.emb / (f.stem + ".npy"))
    if ch.exists(): PR, MDI, au, ac, nm = pickle.load(open(ch, "rb"))                                      # модели одни для всех настроек решателя
    else:
        PR = link_prob(recs); MDI, au, ac, nm = ident_models(recs); pickle.dump((PR, MDI, au, ac, nm), open(ch, "wb"), protocol=4)
    from sklearn.metrics import roc_auc_score
    print(f"связь вне скважины: AUC {roc_auc_score(np.concatenate([r['lab'] for r in recs]), np.concatenate(PR)):.4f}; {time.time() - t0:.0f} с")
    MD = [None] * len(recs)
    if a.pair == "ident":
        MD = MDI; print(f"вне скважины: отпечаток «та же линия» на любом расстоянии — AUC {au:.3f}; местный переход на слиянии верен {ac:.1%} из {nm}; {time.time() - t0:.0f} с")
    if a.save: (OUT / a.save).mkdir(parents=True, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = "1"                                                    # у рабочих — один поток (своё обучение выше — на всех)
    with Pool(int(a.procs)) as pool:
        for lam in a.lam:
            jobs = sorted([(str(f), p, dict(vars(a), lam=lam, mod=m)) for f, p, m in zip(fs, PR, MD)], key=lambda j: -len(j[1])); R = list(pool.imap_unordered(solve_one, jobs))
            X = [x for r, _ in R for x in r]; h = lambda had: [x[4] for x in X if x[3] == had]
            print(f"λ {lam:g}, разрыв {a.restart:g}, связь {a.link}, разбор {a.pair}{f" T{a.temp:g} w{a.wid:g} {a.emb} перепроведений {a.sweeps} η{a.eta:g}" if a.pair == "ident" else ""}, K+{a.kplus}: без честного кандидата {sum(h(False))}/{len(h(False))} = {np.mean(h(False)):.1%}; "
                  f"контроль {sum(h(True))}/{len(h(True))} = {np.mean(h(True)):.1%}; {time.time() - t0:.0f} с")
            json.dump(X, open(OUT / f"solve_{a.dir}_{a.link}_{a.pair}_{lam:g}_{a.restart:g}_k{a.kplus}{f"_T{a.temp:g}_w{a.wid:g}_{a.emb}_s{a.sweeps}_e{a.eta:g}" if a.pair == "ident" else ""}.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
