r"""§6.403 — маршрутизатор по точкам схождения: Витерби по {своя трасса, кандидаты кэша} с P(строка верна) от бустинга без эталона.

Проход 1 — обучающие строки (каждая 5-я выборка) со всех листов, 2 модели по фолдам скважин. Проход 2 — путь для каждой кривой выдачи
моделью чужого фолда при λ ∈ LAMS, мера в пикселях по строкам против эталона (с поправками).

  _junction_router.py [--mode NSE28] [--workers 4] [--step 10]
"""
import sys, json, argparse, hashlib, pickle, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")
LAMS = (2.0, 5.0, 10.0)
FN = ["own", "dark", "col", "dup", "j_in", "j_out", "dec", "avail"]


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def fold(well):
    return int(hashlib.md5(well.encode("utf-8")).hexdigest(), 16) % 2


def todict(tr):
    if isinstance(tr, dict):
        return {int(y): float(x) for y, x in tr.items()}
    if isinstance(tr, tuple) and len(tr) == 2:
        return {int(y): float(x) for y, x in zip(tr[0], tr[1])}
    return {}


def sheet_feats(mode, src, step):
    """→ список кривых: dict(name, ys, X [S,R], F [S,R,nf], gt [R] (nan — нет эталона), own=0)"""
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from auto import imaging as im
    import _truth_fixes as TF
    im.EXIF_TRANSPOSE = False
    st = src.stem
    od = TS / "rp_lvl" / mode / sdir(st)
    pk = next((TS / d / (sdir(st) + ".pkl") for d in ("tcache", "tcache_out") if (TS / d / (sdir(st) + ".pkl")).exists()), None)
    if pk is None or not od.is_dir():
        return []
    try:
        mo = extract(str(next(od.glob("*_auto.nlgx")))); mt = TF.apply(extract(str(src)), src)
        pick = json.loads(next(od.glob("*_pick.json")).read_text(encoding="utf-8"))
        cache = pickle.load(open(pk, "rb"))
        rgb = im.load_rgb(cache["image"]).astype(np.float32)
    except Exception:
        return []
    gray = rgb.mean(2)
    H, W = gray.shape
    slots = {s["name"] for s in pick.get("slots", [])}
    ours = {c["name"]: dense(c) for c in mo["curves"] if c["name"] in slots}
    ours = {k: v for k, v in ours.items() if len(v) >= 200}
    cands = [(src_, d) for src_, L_ in (("prod", cache.get("traces") or []), ("dec", cache.get("alt") or []))
             for _, tr in L_ for d in [todict(tr)] if len(d) >= 50]
    gt = {c["name"]: dense(c) for c in mt["curves"]}
    out = []
    for n, own in ours.items():
        ys = np.array(sorted(own)[::step])
        lo, hi = min(own.values()) - 300, max(own.values()) + 300
        S = [("own", own)] + [(s_, d) for s_, d in cands if any(lo <= v <= hi for v in list(d.values())[::50])
                               and np.median([abs(d[y] - own[y]) for y in list(d)[::20] if y in own] or [99]) > 0.5]
        X = np.full((len(S), len(ys)), np.nan, np.float32)
        for i, (_, d) in enumerate(S):
            X[i] = [d.get(int(y), np.nan) for y in ys]
        yi = np.clip(ys, 0, H - 1).astype(int)
        ok = ~np.isnan(X)
        xi = np.clip(np.nan_to_num(X, nan=0).round().astype(int), 1, W - 2)
        g3 = np.stack([gray[yi[None, :], np.clip(xi + o, 0, W - 1)] for o in (-1, 0, 1)])
        mn = g3.min(0)
        bg = np.array([np.percentile(gray[y, max(0, int(np.nanmedian(X[:, r] if ok[:, r].any() else [W / 2])) - 80):
                                         int(np.nanmedian(X[:, r] if ok[:, r].any() else [W / 2])) + 81], 90) for r, y in enumerate(yi)],
                      np.float32)
        dark = bg[None, :] - mn
        am = np.argmin(g3, 0) - 1
        pix = rgb[yi[None, :], np.clip(xi + am, 0, W - 1)]                 # [S, R, 3]
        ref_rows = ok[0] & (dark[0] >= 40)
        ref = np.median(pix[0][ref_rows], 0) if ref_rows.sum() >= 20 else np.median(pix[0][ok[0]], 0)
        col = np.linalg.norm(pix - ref[None, None], axis=2)
        others = [v for k, v in ours.items() if k != n]
        dup = np.full(X.shape, 30.0, np.float32)
        for o in others:
            ox = np.array([o.get(int(y), np.nan) for y in ys], np.float32)
            dup = np.fmin(dup, np.abs(X - ox[None]))
        dx = np.abs(np.diff(X, axis=1))
        j_in = np.c_[np.zeros((len(S), 1)), dx]; j_out = np.c_[dx, np.zeros((len(S), 1))]
        F = np.stack([np.broadcast_to((np.arange(len(S)) == 0)[:, None], X.shape).astype(np.float32),
                      dark, col, dup, np.nan_to_num(j_in, nan=99), np.nan_to_num(j_out, nan=99),
                      np.broadcast_to(np.array([s_ == "dec" for s_, _ in S])[:, None], X.shape).astype(np.float32),
                      ok.astype(np.float32)], 2).astype(np.float32)
        F[~ok] = 0; F[..., 7][~ok] = 0
        g = gt.get(n)
        G = np.array([g.get(int(y), np.nan) for y in ys], np.float32) if g and len(g) >= 200 else np.full(len(ys), np.nan, np.float32)
        out.append(dict(name=n, ys=ys, X=X, F=F, gt=G, g_rows=len(g) if g else 0))
    return out


def job_train(args):
    mode, src, step, every = args
    rows = []
    for c in sheet_feats(mode, src, step):
        if np.isnan(c["gt"]).all():
            continue
        X, F, G = c["X"], c["F"], c["gt"]
        r = np.arange(0, X.shape[1], every)
        m = ~np.isnan(X[:, r]) & ~np.isnan(G[r])[None]
        s_, rr = np.nonzero(m)
        if len(s_):
            hit = (np.abs(X[s_, r[rr]] - G[r[rr]]) <= 3).astype(np.int8)
            rows.append((F[s_, r[rr]].astype(np.float16), hit))
    if not rows:
        return src.parent.parent.name, None
    return src.parent.parent.name, (np.concatenate([a for a, _ in rows]), np.concatenate([b for _, b in rows]))


def viterbi(X, P, lam, dup_forbid):
    S, R = X.shape
    sc = np.where(np.isnan(X), -1.0, P - 0.5); sc[dup_forbid] = -1.0
    V = sc[:, 0].copy(); BP = np.zeros((S, R), np.int32); BP[:, 0] = np.arange(S)
    for r in range(1, R):
        prev = np.arange(S)
        x = X[:, r]; okr = ~np.isnan(x) & ~np.isnan(X[:, r - 1])
        idx = np.flatnonzero(okr)
        if len(idx) > 1:
            o = idx[np.argsort(x[idx])]; xs = x[o]
            brk = np.flatnonzero(np.diff(xs) > 3) + 1
            for a0, b0 in zip(np.r_[0, brk], np.r_[brk, len(o)]):
                if b0 - a0 < 2:
                    continue
                g_ = o[a0:b0]; k = g_[np.argmax(V[g_])]
                upd = g_[(g_ != k) & (V[k] - lam > V[g_])]
                V[upd] = V[k] - lam; prev[upd] = k
        BP[:, r] = prev
        V = V + sc[:, r]
    s = int(np.argmax(V)); path = np.zeros(R, np.int32)
    for r in range(R - 1, -1, -1):
        path[r] = s; s = BP[s, r]
    return path


def hon(x, G, g_rows, step):
    m = ~np.isnan(G)
    if m.sum() < 20:
        return None
    d = np.abs(x[m] - G[m]); dd = d[~np.isnan(d)]
    cov = len(dd) / max(1, m.sum())
    return bool(len(dd) and np.median(dd) <= 3 and cov >= 0.9)


def job_eval(args):
    mode, src, step, models = args
    M = pickle.load(open(models, "rb"))
    well = src.parent.parent.name
    clf = M[1 - fold(well)]                       # модель, обученная на другом фолде
    out = []
    for c in sheet_feats(mode, src, step):
        X, F, G = c["X"], c["F"], c["gt"]
        P = clf.predict_proba(F.reshape(-1, F.shape[2]))[:, 1].reshape(X.shape)
        forbid = (F[..., 3] <= 3); forbid[0] = False
        rec = dict(sheet=src.name, well=well, name=c["name"], own=hon(X[0], G, c["g_rows"], step), n_states=X.shape[0])
        for lam in LAMS:
            p = viterbi(X, P, lam, forbid)
            xr = X[p, np.arange(X.shape[1])]
            rec[f"r{lam:g}"] = hon(xr, G, c["g_rows"], step)
            rec[f"sw{lam:g}"] = int((np.diff(p) != 0).sum())
            rec[f"chg{lam:g}"] = float(np.mean(p != 0))
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    files = sorted(Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx"))
    files = [f for f in files if (TS / "rp_lvl" / a.mode / sdir(f.stem)).is_dir()]
    mp = TS / "junction_router_models.pkl"
    if not mp.exists():
        D = {0: [], 1: []}
        with ProcessPoolExecutor(a.workers) as ex:
            for i, (well, r) in enumerate(ex.map(job_train, [(a.mode, f, a.step, a.every) for f in files], chunksize=4)):
                if r is not None:
                    D[fold(well)].append(r)
                if (i + 1) % 300 == 0:
                    print(f"  проход 1: листов {i + 1}", flush=True)
        from sklearn.ensemble import HistGradientBoostingClassifier
        M = {}
        for k in (0, 1):
            Xk = np.concatenate([x for x, _ in D[k]]).astype(np.float32); yk = np.concatenate([y for _, y in D[k]])
            if len(yk) > 3_000_000:
                sel = np.random.default_rng(k).choice(len(yk), 3_000_000, replace=False); Xk, yk = Xk[sel], yk[sel]
            M[k] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0).fit(Xk, yk)
            print(f"  модель фолда {k}: строк {len(yk)}, доля верных {yk.mean():.3f}", flush=True)
        pickle.dump(M, open(mp, "wb"))
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job_eval, [(a.mode, f, a.step, str(mp)) for f in files], chunksize=4)):
            R += r
            if (i + 1) % 300 == 0:
                print(f"  проход 2: листов {i + 1}", flush=True)
    (TS / "junction_router.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    lst = lambda f: {l.strip() for l in (TS / f).read_text(encoding="utf-8").splitlines() if l.strip()}
    HLD = lst("holdoutA_sheets.txt")
    E = [r for r in R if r["own"] is not None]
    print(f"кривых {len(R)}, с эталоном {len(E)}, честных своих {sum(r['own'] for r in E)}")
    ok_any = False
    for lam in LAMS:
        k = f"r{lam:g}"
        fx = sum(1 for r in E if not r["own"] and r[k]); br = sum(1 for r in E if r["own"] and not r[k])
        A = [r for r in E if r["sheet"] in HLD]
        dA = sum(1 for r in A if not r["own"] and r[k]) - sum(1 for r in A if r["own"] and not r[k])
        sw = np.median([r[f"sw{lam:g}"] for r in E]); chg = np.mean([r[f"chg{lam:g}"] for r in E])
        ok = fx - br >= 60 and br <= fx / 3 and dA >= 0
        ok_any |= ok
        print(f"λ {lam:g}: исправлено {fx}, испорчено {br}, Δ {fx - br:+d}; сорт A Δ {dA:+d} (из {len(A)}); переключений медиана {sw:.0f}, "
              f"строк не на своей {chg:.1%} → {'✓' if ok else '✗'}")
    print(f"★ КРИТЕРИЙ §6.403 → {'РУЧКА + A/B' if ok_any else '⛔'}")


if __name__ == "__main__":
    main()
