r"""§6.402 — (файл §6.275 `_stitch_ceiling.py` — другой опыт) оракульный потолок сшивки {своя трасса, кандидаты кэша} с переходами только в точках схождения (≤ 3 px).

  _stitch_ceiling.py [--mode NSE28] [--workers 6] [--step 5]
"""
import sys, json, argparse, hashlib, pickle, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def todict(tr):
    if isinstance(tr, dict):
        return {int(y): float(x) for y, x in tr.items()}
    if isinstance(tr, tuple) and len(tr) == 2:
        return {int(y): float(x) for y, x in zip(tr[0], tr[1])}
    return {}


LAM = 0.0


def ceiling(states, g, step):
    """states: список {строка: x}; g — эталон. → доля строк эталона, покрытых оракульным путём"""
    ys = np.array(sorted(g)[::step])
    if len(ys) < 10 or not states:
        return 0.0, 0
    X = np.full((len(states), len(ys)), np.nan)
    for i, s in enumerate(states):
        X[i] = [s.get(int(y), np.nan) for y in ys]
    G = np.array([g[int(y)] for y in ys])
    HIT = (np.abs(X - G[None]) <= 3).astype(float)
    sc = HIT[:, 0].copy(); NSW = np.zeros(len(states))
    for r in range(1, len(ys)):
        x = X[:, r]
        ok = ~np.isnan(x)
        if ok.sum() > 1:
            idx = np.flatnonzero(ok); o = idx[np.argsort(x[idx])]
            xs = x[o]; brk = np.flatnonzero(np.diff(xs) > 3) + 1
            ends = np.r_[brk, len(o)]; st0 = np.r_[0, brk]
            for a0, b0 in zip(st0, ends):
                if b0 - a0 < 2:
                    continue
                g_ = o[a0:b0]; k = g_[np.argmax(sc[g_])]
                best, bsw = sc[k] - LAM, NSW[k] + 1
                upd = g_[(g_ != k) & (best > sc[g_])]
                sc[upd] = best; NSW[upd] = bsw
        sc = sc + HIT[:, r]
    i = int(np.argmax(sc))
    return float((sc[i] + LAM * NSW[i]) / len(ys)), int(NSW[i])


def job(args):
    mode, src, names, step, lam = args
    global LAM
    LAM = lam
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    import _truth_fixes as TF
    st = src.stem
    od = TS / "rp_lvl" / mode / sdir(st)
    pk = next((TS / d / (sdir(st) + ".pkl") for d in ("tcache", "tcache_out") if (TS / d / (sdir(st) + ".pkl")).exists()), None)
    if pk is None or not od.is_dir():
        return []
    try:
        mo = extract(str(next(od.glob("*_auto.nlgx")))); mt = TF.apply(extract(str(src)), src)
        cache = pickle.load(open(pk, "rb"))
    except Exception:
        return []
    ours = {c["name"]: dense(c) for c in mo["curves"]}
    cands = [d for L_ in (cache.get("traces") or [], cache.get("alt") or []) for _, tr in L_ for d in [todict(tr)] if len(d) >= 50]
    gt = {c["name"]: dense(c) for c in mt["curves"]}
    out = []
    for n in names:
        g = gt.get(n)
        if not g:
            continue
        lo, hi = min(g.values()) - 300, max(g.values()) + 300
        S = [c for c in cands if any(lo <= v <= hi for v in list(c.values())[::50])]
        own = ours.get(n)
        c0 = ceiling([own] if own else [], g, step)
        c1 = ceiling(([own] if own else []) + S, g, step)
        out.append(dict(sheet=src.name, name=n, own=c0[0], stitch=c1[0], nsw=c1[1], nstates=len(S) + (1 if own else 0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--lam", type=float, default=0.0)
    a = ap.parse_args()
    global LAM
    LAM = a.lam
    C = json.loads((TS / "miss_ink_census.json").read_text(encoding="utf-8"))
    want = collections.defaultdict(list)
    for r in C:
        want[r["sheet"]].append(r["name"])
    files = {f.name: f for f in Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx")}
    jobs = [(a.mode, files[s], v, a.step, a.lam) for s, v in sorted(want.items()) if s in files]
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=4)):
            R += r
            if (i + 1) % 200 == 0:
                print(f"  листов {i + 1}", flush=True)
    (TS / f"junction_stitch_lam{a.lam:g}.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    n50 = sum(r["stitch"] >= 0.5 for r in R); n70 = sum(r["stitch"] >= 0.7 for r in R)
    print(f"кривых {len(R)}; своя ≥ 50%: {sum(r['own'] >= 0.5 for r in R)}; сшивка ≥ 50%: {n50}, ≥ 70%: {n70}, ≥ 90%: "
          f"{sum(r['stitch'] >= 0.9 for r in R)}; средняя доля {np.mean([r['own'] for r in R]):.1%} → {np.mean([r['stitch'] for r in R]):.1%}; "
          f"состояний на кривую (медиана) {np.median([r['nstates'] for r in R]):.0f}; переключений у ≥ 50% (медиана) "
          f"{np.median([r['nsw'] for r in R if r['stitch'] >= 0.5] or [0]):.0f}")
    print(f"★ §6.402: сшивка ≥ 50% у {n50} {'≥' if n50 >= 300 else '<'} 300 → {'маршрутизатор' if n50 >= 300 else '⛔, рычаг — свободная тушь'}")


if __name__ == "__main__":
    main()
