r"""_piece.py — §6.419: КУСКИ — переучённые объезды для линий совместного ведения (стенд).

Лишнее у верных линий NSE30 (10.9% строк): 40% — там, где у эталона линии нет; в 79% остальных строк верный ход уже есть среди найденных путей (решения
совместного ведения 53%, прежние кандидаты 77%). Объезды §6.355 (`auto/detour.py`) учены на прежних линиях и не знают, кто с кем согласен. Здесь: окно, где линия
выдачи w и кандидат t расходятся (> 3 px), а до и после идут вместе (или линия кончается); признаки — карта сети туши под обоими ходами, шаги и стыки, кто из
кандидатов (по источникам) идёт ходом w и ходом t, в том числе среди тех, кто вошёл и вышел вместе с w, занят ли ход другой линией выдачи; бустинг
P(ход t верен) вне фолда скважины; замена окон с P > τ.

  _piece.py extract --mode NSE30 --name rn34x --out F:/nds/output/taskS/piece/a.pkl [--procs 4] [--limit N]
  _piece.py stand --out …/a.pkl [--tau 0.5 0.6 0.7 0.8]
"""
import sys, argparse, pickle, json, os, time, hashlib, zlib; from pathlib import Path; sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "1")      # 28.12: numpy и scipy резервируют буферы на все потоки — по 0.74 ГБ на процесс
from multiprocessing import Pool
import numpy as np
TS = Path(r"F:/nds/output/taskS"); OFF = 10.0
CACHE = r"C:/Users/Defou1t/AppData/Local/Temp/claude/31ad00189879d507/d003c128-f676-40a0-aa41-55f0e2f5257c/scratchpad/pc"
from auto import piece as PC
from auto.piece import FEATS, NEAR, arr, line_of, line_windows, look_of, looks, take


def look_raw(dn, name="rn34", shifted=False):
    """виды дорожек листа из файлов стенда (карты вне фолда, куски, отпечатки) — то же, что в проде отдаёт совместное ведение"""
    A = TS / "rungraph/all"; out = []
    for i in range(8):
        m_, f_, q_ = A / "maps" / f"{dn}__t{i}.npz", A / "feats" / f"{dn}__t{i}.pkl", A / "emb" / name / f"{dn}__t{i}.npy"
        if m_.exists() and f_.exists() and q_.exists():
            z = np.load(m_); r = pickle.load(open(f_, "rb")); out.append((z["P"], [dict(y0=int(t["y0"]), a=np.asarray(t["a"], np.int16), b=np.asarray(t["b"], np.int16)) for t in r["T"]], np.asarray(r["V"], np.float32), np.load(q_), int(z["y0"]), int(z["x0"]), (float(z["xl"]), float(z["xr"])), int(z["k"])))
            if bool(z["shifted"]) and not shifted: return None                       # выдача — в системе скана, карта — в выпрямленной
    return out


def zput(q, r):
    """запись сжатой (координаты — приращениями)"""
    t = q.with_suffix(f".{os.getpid()}.tmp"); t.write_bytes(zlib.compress(pickle.dumps(r, protocol=4), 1)); os.replace(t, q)


def zget(q):
    r = pickle.loads(zlib.decompress(Path(q).read_bytes()))
    if r["LK"]: r["LK"] = [looks(*l) for l in r["LK"]]; un = lambda v: (np.cumsum(v[0]), np.cumsum(v[1]) / 8.); r["C"] = [(*un(c), c[2], c[3]) for c in r["C"]]; r["O"], r["G"] = ({k: un(v) for k, v in r[j].items()} for j in "OG")
    return r


def xy(y, x):
    """строки и x (доли 1/8 px) приращениями"""
    return np.diff(np.asarray(y, np.int64), prepend=0).astype(np.int32), np.diff(np.round(np.asarray(x, np.float64) * 8).astype(np.int64), prepend=0).astype(np.int32)


def cands_of(dn, field, name):
    """пути решений (номер, уверенность) и прежние кандидаты кэша (−1) листа"""
    import _repair_ceiling as RC
    J = []
    for i in range(8):
        e = TS / "rungraph/all/paths" / name / f"{dn}__t{i}.pkl"
        if e.exists(): r = pickle.load(open(e, "rb")); J += [(ys, xs, int(c["set"]), c) for (ys, xs), c in zip(r["paths"], r["conf"])]
    if not J: return None
    base = TS / ("tcache" if field else "tcache_out") / (dn + ".pkl")
    if base.exists(): c = pickle.load(open(base, "rb")); J += [(t[0], t[1], -1, None) for _, t in list(c["traces"]) + list(c.get("alt") or [])]
    for d, fld in RC.XF if field else RC.XO:
        xp = TS / d / (dn + ".pkl")
        if xp.exists(): J += [(t[0], t[1], -1, None) for _, t in (pickle.load(open(xp, "rb")).get(fld) or [])]
    return J


def pack(job):
    """всё, что нужно листу, — одним файлом (кэш на быстром диске): линии выдачи и эталона, пути решений, прежние кандидаты, виды дорожек"""
    nm, field, mode, name, cache = job; from _rg_events import src
    from _segpath_var import sheet_dir
    s = src()[nm]; dn = sheet_dir(s); q = Path(cache) / f"{dn}.pkl"
    if q.exists(): return nm, "есть"
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from auto import meta as M
    f = next(iter(sorted((TS / "rp_lvl" / mode / dn).glob("*_auto.nlgx"))), None); C = cands_of(dn, field, name) if f else None; LK = look_raw(dn) if C else None
    if LK:
        def cur(p):
            d = {c["name"]: dense(c) for c in extract(str(p))["curves"] if M.mnem_root(c["name"]) != "DA"}; return {k: xy(y := sorted(v), [v[i] for i in y]) for k, v in d.items() if len(v) >= 50}
        O = cur(f); r = dict(sheet=nm, dn=dn, O=O, G=cur(s), C=[(*xy(y, x), s_, c) for y, x, s_, c in C if len(y) >= 50], LK=LK)
    else: r = dict(sheet=nm, dn=dn, LK=None)
    zput(q, r); return nm, "ок" if LK else "нет путей"


def lines_of(O):
    return {k: (arr(y, x, int(y[0]), int(y[-1] - y[0] + 1)), int(y[0])) for k, (y, x) in O.items()}


def truth(G):
    from scipy.spatial import cKDTree
    return {k: (y, x, cKDTree(np.stack([y, x], 1).astype(float)), np.stack([y, x], 1)[:: max(1, len(y) // 300)].astype(float)) for k, (y, x) in G.items()}


def judge(W, y0, TG, own):
    """линия против эталона: (своим именем верна, верна какой-то, {кривая: доля лишнего}, лишних строк у лучшей, строк, прыжков > 150)"""
    from _line_choice_scan import honest_d
    from scipy.spatial import cKDTree
    r = np.flatnonzero(~np.isnan(W)); ys, xs = r + y0, W[r].astype(float); xy = np.stack([ys, xs], 1); t = cKDTree(xy); d = dict(zip(ys.tolist(), xs.tolist())); H = {}
    for g, (gy, gx, tg, sg) in TG.items():
        if np.median(t.query(sg, distance_upper_bound=30.0)[0]) <= 6 and honest_d(d, t, dict(zip(gy.tolist(), gx.tolist())), tg)[0]: H[g] = float((tg.query(xy, distance_upper_bound=11.0)[0] > OFF).mean())
    return own in H, bool(H), H, len(r), int((np.abs(np.diff(xs))[np.diff(ys) == 1] > 150).sum())


def model_of(models, nm, hA):
    return PC.resolve("oof:" + models, nm) if nm not in hA else str(Path(models) / "piece_all.pkl")


def one(job):
    f, models, tau, jump, hA = job; r = zget(f)
    if not r["LK"]: return None
    O, TG = lines_of(r["O"]), truth(r["G"]); out, XS = [], []
    if models:                                                       # линии после прохода моделью вне фолда — выборка для второго прохода
        N, _ = PC.sheet(O, r["C"], r["LK"], PC.load(model_of(models, r["sheet"], hA)), tau, jump); O = {k: (N.get(k, W), y0) for k, (W, y0) in O.items()}
        if not N: return None
    LN = {k: line_of(W, y0, look_of(r["LK"], W)) for k, (W, y0) in O.items()}
    for k, (W, y0) in O.items():
        n = len(W); own, hon, H, nr, nj_ = judge(W, y0, TG, k); ov = {g: float((np.abs(arr(y, x, y0, n) - W) <= NEAR).sum()) / nr for g, (y, x, _, _) in TG.items()}
        g = k if own else min(H, key=H.get) if hon else max(ov, key=ov.get) if ov and max(ov.values()) >= .3 else None; gt = arr(*TG[g][:2], y0, n) if g else None
        far = lambda X, a, b: int((TG[g][2].query(np.stack([(q := np.flatnonzero(~np.isnan(X[a:b + 1])) + a) + y0, X[q]], 1).astype(float), distance_upper_bound=11.0)[0] > OFF).sum()); dw = np.abs(np.diff(W)); dw = dw[~np.isnan(dw)]
        L = dict(slot=k, g=g, own=own, hon=hon, n=nr, off=far(W, 0, n - 1) if g else -1, win=[], mj=float(dw.max()) if len(dw) else 0.); out.append(L)
        for a, b, T, x, nj in line_windows(LN[k], r["C"], [l for q, l in LN.items() if q != k]):
            lab, ow, ot, nq = np.nan, 0, 0, 0
            if g:
                X = np.full(n, np.nan); X[a:b + 1] = T; ow, ot = far(W, a, b), far(X, a, b); gg, w_ = gt[a:b + 1], W[a:b + 1]; q = ~np.isnan(gg) & ~np.isnan(w_) & ~np.isnan(T); nq = int(q.sum())
                if q.sum() >= .5 * (b - a + 1): ew, et = np.abs(w_[q] - gg[q]), np.abs(T[q] - gg[q]); lab = 1. if (et <= 3).mean() >= .7 and (ew > OFF).mean() >= .7 else 0. if (ew <= 3).mean() >= .7 and (et > OFF).mean() >= .7 else np.nan
            L["win"].append((a, b, nq, lab, ow, ot, nj)); XS.append(x)
    for l in out: l["win"] = np.array(l["win"], np.float64).reshape(-1, len(WC))
    return r["sheet"], out, np.array(XS, np.float32).reshape(-1, len(FEATS))


WC = ["a", "b", "nq", "lab", "ow", "ot", "nj"]


def sheets_of(a):
    from _segpath_var import sheet_dir
    from _rg_events import src
    lst = lambda f: {l.strip() for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()}
    RP = TS / "rp_lvl" / a.mode; have = {e.name for e in os.scandir(RP) if e.is_dir() and (RP / e.name / "_replay_ok.txt").exists()}; fld = lst(TS / "tcache_sheets.txt"); L = [(n, n in fld, sheet_dir(p)) for n, p in src().items() if sheet_dir(p) in have]
    return L[:: max(1, len(L) // a.limit)] if a.limit else L


def quiet():
    """фоновый режим: ввод-вывод и память — самым низким приоритетом (диск общий с повтором)"""
    import ctypes; k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00100000)


def pack_(a):
    lim, a.limit = a.limit, 0; L = sheets_of(a); a.limit = lim; Path(a.cache).mkdir(parents=True, exist_ok=True); have = {e.name for e in os.scandir(a.cache)}; L = [q for q in L if f"{q[2]}.pkl" not in have]; t0 = time.time(); c = {}; print("листов к упаковке", len(L))
    L = L[: a.limit] if a.limit else L
    with Pool(a.procs, initializer=quiet if a.quiet else None) as p:
        for i, (_, m) in enumerate(p.imap(pack, [(n, f, a.mode, a.name, a.cache) for n, f, _ in L], chunksize=1)):
            c[m] = c.get(m, 0) + 1
            if i % 100 == 99: print(f"  {i + 1} / {len(L)}, {time.time() - t0:.0f} с")
    print("★ упаковано", c, f"{time.time() - t0:.0f} с")


def follow_(a):
    """следом за повтором: только что готовые листы (их кэши ещё в памяти — диск почти не трогаем); конец — когда повтор дописал «готово» и свежих листов нет"""
    from _segpath_var import sheet_dir
    from _rg_events import src
    fld = {l.strip() for l in (TS / "tcache_sheets.txt").read_text(encoding="utf-8").splitlines()}; by = {sheet_dir(p): n for n, p in src().items()}; RP = TS / "rp_lvl" / a.mode; Path(a.cache).mkdir(parents=True, exist_ok=True); n = 0; t0 = time.time()
    while time.time() - t0 < a.hours * 3600:
        have = {e.name[:-4] for e in os.scandir(a.cache) if e.name.endswith(".pkl")}; now = time.time(); q = sorted(((e.stat().st_mtime, e.name) for e in os.scandir(RP) if e.is_dir() and e.name in by and e.name not in have), reverse=True); q = [d for m, d in q if now - m < a.fresh * 60 and (RP / d / "_replay_ok.txt").exists()]
        for d in q[:8]:
            try: _, m = pack((by[d], by[d] in fld, a.mode, a.name, a.cache))
            except Exception as e: m = f"{type(e).__name__}: {e}"
            n += 1
            if m != "ок" or n % 50 == 0: print(f"  {n}: {by[d][:50]} — {m}, {time.time() - t0:.0f} с")
        if not q:
            if Path(a.stop).exists(): break
            time.sleep(10)
    print("★ упаковано следом", n)


def extract_(a):
    os.environ["OMP_NUM_THREADS"] = "1"; hA = {l.strip() for l in (TS / "holdoutA_sheets.txt").read_text(encoding="utf-8").splitlines()}; fs = sorted(str(p) for p in Path(a.cache).glob("*.pkl")); fs = fs[:: max(1, len(fs) // a.limit)] if a.limit else fs; t0 = time.time(); Z, XX = [], []; print("листов", len(fs)); Path(a.out).parent.mkdir(exist_ok=True)
    with Pool(a.procs) as p:
        for i, z in enumerate(p.imap_unordered(one, [(f, a.after, a.tau[0], a.jump, hA) for f in fs], chunksize=2)):
            if z: Z.append(z[:2]); XX.append(z[2])
            if i % 200 == 199: print(f"  {i + 1} / {len(fs)}, {time.time() - t0:.0f} с")
    n = sum(len(x) for x in XX); q = np.lib.format.open_memmap(a.out + ".tmp.npy", mode="w+", dtype=np.float32, shape=(n, len(FEATS))); at = 0      # признаки — отдельным файлом: читаются отображением, без копии в памяти
    while XX: x = XX.pop(0); q[at:at + len(x)] = x; at += len(x)
    q.flush(); del q; os.replace(a.out + ".tmp.npy", a.out + ".npy"); t = a.out + ".tmp"; pickle.dump(Z, open(t, "wb"), protocol=4); os.replace(t, a.out)
    lab = np.concatenate([l["win"][:, 3] for _, o in Z for l in o]); print(f"★ листов {len(Z)}, линий {sum(len(o) for _, o in Z)}, окон {n}, с меткой {(~np.isnan(lab)).sum()}, ход кандидата верен {np.nanmean(lab):.0%}, {time.time() - t0:.0f} с → {a.out}")


def relabel(Y, W, kind):
    """gain: ещё и окна, где ход верен не целиком: 1 — лишних строк меньше на ≥ 30% окна, 0 — не меньше (эталон есть у ≥ половины строк); reg — сам выигрыш, доля строк окна"""
    if not kind: return Y
    n = W[:, 1] - W[:, 0] + 1; d = (W[:, 4] - W[:, 5]) / n
    if kind == "reg": return np.where(W[:, 2] >= .5 * n, d, np.nan)
    G = np.where(d >= .3, 1., np.where(d <= .05, 0., np.nan)); return np.where(np.isnan(Y) & (W[:, 2] >= .5 * n), G, Y)


def data(path, drop="", kind=""):
    """окна файла extract → линии L [(лист, линия)], W — таблица окон (столбцы WC), I — номер линии окна, X — признаки (отображение файла), Y — метки, F — фолд окна (−1 — сорт A), скрытые столбцы"""
    FO = json.loads((TS / "line_choice_v24/line_choice_folds.json").read_text(encoding="utf-8")); hA = {l.strip() for l in (TS / "holdoutA_sheets.txt").read_text(encoding="utf-8").splitlines()}; Z = pickle.load(open(path, "rb")); L = [(nm, l) for nm, o in Z for l in o]
    W = np.concatenate([l["win"] for _, l in L]); I = np.repeat(np.arange(len(L)), [len(l["win"]) for _, l in L]); X = np.load(path + ".npy", mmap_mode="r"); assert len(X) == len(W)
    fd = np.array([-1 if nm in hA else FO.get(nm, int(hashlib.md5(nm.encode()).hexdigest(), 16) % 5) for nm, _ in L]); return L, W, I, X, relabel(W[:, 3].copy(), W, kind), fd[I], fd, FO, [j for j, f in enumerate(FEATS) if drop and __import__("re").search(drop, f)]


def rows(X, q, hide):
    x = np.array(X[q][:, :len(FEATS)]); x[:, hide] = np.nan; return x


def model(a, **kw):
    import auto                                              # обход утечки np.unique
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    return (HistGradientBoostingRegressor if a.lab == "reg" else HistGradientBoostingClassifier)(max_iter=a.iters, learning_rate=a.lr, max_leaf_nodes=a.leaves, l2_regularization=1., random_state=0, **kw)


def stand(a):
    from sklearn.metrics import roc_auc_score
    L, W, I, X, Y, F, fd, FO, hide = data(a.out, a.drop, a.lab); ok = ~np.isnan(Y); P = np.zeros(len(Y)); lab = W[:, 3]; old = ~np.isnan(lab)
    for f in sorted(set(F.tolist())):
        q = np.flatnonzero(ok & (F != f) & (F != -1)); q = q if a.sub <= 1 else np.sort(np.random.default_rng(f + 1).choice(q, int(len(q) / a.sub), replace=False)); m = model(a).fit(rows(X, q, hide), Y[q]); te = np.flatnonzero(F == f)
        for i in range(0, len(te), 200000): x = rows(X, te[i:i + 200000], hide); P[te[i:i + 200000]] = m.predict(x) if a.lab == "reg" else m.predict_proba(x)[:, 1]
    np.save(a.out + f".P{a.lab}{a.tag}.npy", P)                                     # вероятности вне фолда — для опытов с отбором окон
    for nm, m in (("поле+вне", (F >= 0) & old), ("сорт A", (F < 0) & old)):
        if m.sum() and len(set(lab[m])) == 2: print(f"★ {nm}: окон с меткой {m.sum()}, ход кандидата верен {lab[m].mean():.0%}, AUC вне фолда {roc_auc_score(lab[m], P[m]):.4f}")
    H = np.array([l["hon"] for _, l in L]); own = np.array([l["own"] for _, l in L]); n = np.array([l["n"] for _, l in L], float); off = np.array([l["off"] for _, l in L], float); e = np.searchsorted(I, np.arange(len(L) + 1))
    for nm, m in (("поле+вне", (fd >= 0) & H), ("сорт A", (fd < 0) & H)): print(f"{nm}: верных линий {m.sum()} (своим именем {(own & m).sum()}), чистых {(off[m] / n[m] <= .05).sum()}, лишнего {np.mean(off[m] / n[m]):.2%}")
    for tau in a.tau + ["оракул"]:
        d = np.zeros(len(L)); c = np.zeros(len(L), int)
        for i in range(len(L)):
            w = W[e[i]:e[i + 1]]; g = w[:, 4] - w[:, 5]; v = g if tau == "оракул" else P[e[i]:e[i + 1]]; q = np.flatnonzero((v > 0) if tau == "оракул" else (v > tau) & (w[:, 6] <= a.jump)); tk = []
            for j in q[np.argsort(-v[q], kind="stable")]:
                if all(w[j, 1] < a_ or w[j, 0] > b_ for a_, b_ in tk): tk.append((w[j, 0], w[j, 1])); d[i] += g[j]; c[i] += 1
        o2 = off - d; s = [f"τ {tau}: "]
        for nm, m in (("поле+вне", (fd >= 0) & H), ("сорт A", (fd < 0) & H)): e0, e1 = off[m] / n[m], o2[m] / n[m]; s.append(f"{nm} чистых {(e0 <= .05).sum()} → {(e1 <= .05).sum()} (↑{((e0 > .05) & (e1 <= .05)).sum()}/↓{((e0 <= .05) & (e1 > .05)).sum()}), лишнего {e0.mean():.2%} → {e1.mean():.2%}, линий с заменой {(c[m] > 0).sum()}; ")
        m = ~H & (off >= 0); s.append(f"неверные линии: лишнего {np.mean(off[m] / n[m]):.1%} → {np.mean(o2[m] / n[m]):.1%}"); print("".join(s))
    if a.imp:
        from sklearn.inspection import permutation_importance
        tr, te = np.flatnonzero(old & (F != 0) & (F != -1)), np.flatnonzero(old & (F == 0)); r = permutation_importance(model(a).fit(rows(X, tr, hide), lab[tr]), rows(X, te, hide), lab[te], scoring="roc_auc", n_repeats=2, random_state=0); print("важность:", ", ".join(f"{FEATS[j]} {r.importances_mean[j]:.4f}" for j in np.argsort(-r.importances_mean)[:18]))


def fit(a):
    """модели: фолды (без сорта A), all — без сорта A, prod — на всём → каталог a.models"""
    D = [data(p, a.drop, a.lab) for p in a.train]; FO, hide = D[0][7], D[0][8]; d = Path(a.models); d.mkdir(parents=True, exist_ok=True); print("окон с меткой", sum(int((~np.isnan(t[4])).sum()) for t in D))
    for nm, use in [(f"piece_f{f}", lambda F, f=f: (F != f) & (F != -1)) for f in range(5)] + [("piece_all", lambda F: F != -1), ("piece_prod", lambda F: F > -9)]:
        q = [np.flatnonzero(~np.isnan(t[4]) & use(t[5])) for t in D]; q = q if a.sub <= 1 else [np.sort(np.random.default_rng(7).choice(k, int(len(k) / a.sub), replace=False)) for k in q]; m = model(a).fit(np.concatenate([rows(t[3], k, hide) for t, k in zip(D, q)]), np.concatenate([t[4][k] for t, k in zip(D, q)]))
        pickle.dump(m, open(d / f"{nm}.pkl", "wb"), protocol=4)
    (d / "piece_folds.json").write_text(json.dumps(FO, ensure_ascii=False), encoding="utf-8"); print("★ модели →", d)


def merged(O):
    """строк, где две линии листа идут в одном месте (≤ 3 px) участком ≥ 50 строк"""
    n = 0; L = list(O.values())
    for i, (A, ya) in enumerate(L):
        for B, yb in L[i + 1:]:
            lo, hi = max(ya, yb), min(ya + len(A), yb + len(B))
            if hi - lo < 50: continue
            e = np.flatnonzero(np.diff(np.pad((np.abs(np.nan_to_num(A[lo - ya:hi - ya] - B[lo - yb:hi - yb], nan=1e9)) <= 3).astype(np.int8), 1))); w = e[1::2] - e[::2]; n += int(w[w >= 50].sum())
    return n


def sim1(job):
    """лист: линии выдачи после 0, 1, …, p проходов — против эталона"""
    f, models, tau, passes, hA, jump, vote, price, pair = job
    r = zget(f)
    if not r["LK"]: return None
    nm = r["sheet"]; clf = PC.load(model_of(models, nm, hA)); O, TG = lines_of(r["O"]), truth(r["G"]); out = []
    if vote:                                                         # §6.418 — голосование решений до кусков (проход 0 — уже после него)
        from auto import trace_vote as TV
        J = [(y, x, c) for y, x, s_, c in r["C"] if s_ >= 0]
        for k, (W, y0) in O.items():
            q = np.flatnonzero(~np.isnan(W)); v, fr = TV.vote(dict(zip((q + y0).tolist(), W[q].tolist())), J)
            if fr > 0: ys = np.array(sorted(v)); O[k] = (arr(ys, [v[int(y)] for y in ys], y0, len(W)), y0)
    mg = []
    for p in range(passes + 1):
        if p:
            N, log = PC.sheet(O, r["C"], r["LK"], clf, tau, jump, price, pair); O = {k: (N.get(k, W), y0) for k, (W, y0) in O.items()}
        out.append([(k, *judge(W, y0, TG, k)) for k, (W, y0) in O.items()]); mg.append(merged(O))
        if p and not N: out += [out[-1]] * (passes - p); mg += [mg[-1]] * (passes - p); break
    N, log = PC.law(O, r["LK"]); O = {k: (N.get(k, W), y0) for k, (W, y0) in O.items()}; out.append([(k, *judge(W, y0, TG, k)) for k, (W, y0) in O.items()] if N else out[-1]); mg.append(merged(O))      # закон T1 ≤ T2
    return nm, out, sorted(r["G"]), mg


def sim(a):
    os.environ["OMP_NUM_THREADS"] = "1"                              # потоки — по листам, а не внутри бустинга
    hA = {l.strip() for l in (TS / "holdoutA_sheets.txt").read_text(encoding="utf-8").splitlines()}; fs = sorted(str(p) for p in Path(a.cache).glob("*.pkl")); fs = fs[:: max(1, len(fs) // a.limit)] if a.limit else fs
    if a.skip or a.only:
        from _segpath_var import sheet_dir
        from _rg_events import src
        S = src(); ls = lambda q: {sheet_dir(S[l.strip()]) for l in Path(q).read_text(encoding="utf-8").splitlines() if l.strip() in S}; sk, on = ls(a.skip) if a.skip else set(), ls(a.only) if a.only else None; fs = [f for f in fs if Path(f).stem not in sk and (on is None or Path(f).stem in on)]
    for tau in a.tau:
        t0 = time.time()
        with Pool(a.procs) as p: Z = [z for z in p.imap_unordered(sim1, [(f, a.models, tau, a.passes, hA, a.jump, a.vote, a.price, not a.nopair) for f in fs], chunksize=2) if z]
        if a.dump: pickle.dump(Z, open(f"{a.dump}_{tau}.pkl", "wb"), protocol=4)
        for grp in ("поле+вне", "сорт A"):
            z = [q for q in Z if (q[0] in hA) == (grp == "сорт A")]; print(f"τ {tau} {grp}: листов {len(z)}, слотов эталона {sum(len(q[2]) for q in z)}, {time.time() - t0:.0f} с"); b0 = None
            for j in range(a.passes + 2):
                own = sum(x[1] for q in z for x in q[1][j]); un = cl = 0; e, b = [], {}
                for i, q in enumerate(z):
                    for g in q[2]:
                        v = [x[3][g] for x in q[1][j] if g in x[3]]
                        if v: un += 1; cl += min(v) <= .05; e.append(min(v)); b[i, g] = min(v)
                b0 = b0 or b; c = [k for k in b if k in b0]; m = [min(1, x[3][x[0]]) if x[0] in x[3] else None for q in z for x in q[1][j]]
                print(f"  {'закон T1 ≤ T2' if j > a.passes else f'проход {j}'}: своим именем {own}, верных {un}, чистых ≤ 5% {cl} (↑{sum(b[k] <= .05 < b0[k] for k in c)}/↓{sum(b0[k] <= .05 < b[k] for k in c)}), лишнего {np.mean(e):.2%} (общие: {np.mean([b0[k] for k in c]):.2%} → {np.mean([b[k] for k in c]):.2%}), прыжков {1000 * sum(x[5] for q in z for x in q[1][j]) / max(1, sum(x[4] for q in z for x in q[1][j])):.3f}, слипшихся строк {1000 * sum(q[3][j] for q in z) / max(1, sum(x[4] for q in z for x in q[1][j])):.1f} на 1000")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--price", type=float, default=0.); ap.add_argument("--nopair", action="store_true"); ap.add_argument("--sub", type=float, default=1., help="учить на доле 1/N окон"); ap.add_argument("--tag", default=""); ap.add_argument("cmd", choices=["pack", "follow", "extract", "stand", "fit", "sim"]); ap.add_argument("--mode", default="NSE30"); ap.add_argument("--name", default="rn34x"); ap.add_argument("--out", default="F:/nds/output/taskS/piece/a.pkl"); ap.add_argument("--cache", default=CACHE); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tau", type=float, nargs="+", default=[.5, .6, .7, .8, .9]); ap.add_argument("--wpow", type=float, default=0., help="вес окна — длина в этой степени"); ap.add_argument("--train", nargs="+", default=[]); ap.add_argument("--models", default="F:/nds/output/taskS/piece/oof"); ap.add_argument("--jump", type=float, default=80.); ap.add_argument("--after", default="", help="каталог моделей: окна — по линиям после прохода ими"); ap.add_argument("--vote", action="store_true"); ap.add_argument("--only", default="", help="список листов"); ap.add_argument("--lab", default=""); ap.add_argument("--lr", type=float, default=.06); ap.add_argument("--leaves", type=int, default=31); ap.add_argument("--iters", type=int, default=300); ap.add_argument("--passes", type=int, default=2); ap.add_argument("--skip", default=""); ap.add_argument("--dump", default=""); ap.add_argument("--imp", action="store_true"); ap.add_argument("--quiet", action="store_true"); ap.add_argument("--fresh", type=float, default=8, help="минут после готовности листа"); ap.add_argument("--hours", type=float, default=3); ap.add_argument("--stop", default="F:/nds/output/taskS/piece/STOP"); ap.add_argument("--drop", default="", help="выражение: эти признаки погасить"); a = ap.parse_args()
    {"pack": pack_, "follow": follow_, "extract": extract_, "stand": stand, "fit": fit, "sim": sim}[a.cmd](a)
