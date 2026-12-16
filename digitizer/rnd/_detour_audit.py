r"""§6.400 — разведка: вредны ли короткие объезды §6.355 с большим прыжком на границе («скачки» Rybal_146).

  _detour_audit.py [--mode NSE28] [--workers 6]
"""
import sys, json, argparse, hashlib, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")
NB = 10


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def job(args):
    mode, src = args
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    import _truth_fixes as TF
    od = TS / "rp_lvl" / mode / sdir(src.stem)
    dj = next(od.glob("*_detour.json"), None)
    if dj is None:
        return []
    D = json.loads(dj.read_text(encoding="utf-8"))
    if not D:
        return []
    try:
        mo = extract(str(next(od.glob("*_auto.nlgx")))); mt = TF.apply(extract(str(src)), src)
    except Exception:
        return []
    ours = {c["name"]: dense(c) for c in mo["curves"]}
    gt = {c["name"]: dense(c) for c in mt["curves"]}
    well = src.parent.parent.name
    out = []
    for d in D:
        o, g = ours.get(d["curve"]), gt.get(d["curve"])
        if o is None or g is None:
            continue
        a, b = d["a"], d["b"]
        ok = lambda ys: [abs(o[y] - g[y]) <= 3 for y in ys if y in o and y in g]
        ins = ok(range(a, b + 1)); outs = ok(list(range(a - NB, a)) + list(range(b + 1, b + 1 + NB)))
        if not ins or not outs:
            continue
        J = max(abs(o[a] - o[a - 1]) if a - 1 in o and a in o else 0, abs(o[b] - o[b + 1]) if b + 1 in o and b in o else 0)
        out.append(dict(sheet=src.name, well=well, curve=d["curve"], n=b - a + 1, p=d["p"], J=float(J),
                        inside=float(np.mean(ins)), outside=float(np.mean(outs))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    files = sorted(Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx"))
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, [(a.mode, f) for f in files], chunksize=8):
            R += r
    (TS / "detour_audit.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    harm = lambda r: r["inside"] < 0.3 and r["outside"] >= 0.7
    good = lambda r: r["inside"] >= 0.7
    print(f"объездов {len(R)} на {len({r['sheet'] for r in R})} листах; вредных {sum(map(harm, R))}, полезных {sum(map(good, R))}, "
          f"прочих {len(R) - sum(map(harm, R)) - sum(map(good, R))}")
    for lo, hi in ((0, 40), (40, 80), (80, 150), (150, 1e9)):
        S = [r for r in R if lo <= r["J"] < hi]
        print(f"  J {lo}–{hi:g}: {len(S)}, вредных {sum(map(harm, S))}, полезных {sum(map(good, S))}")
    par = lambda r: int(hashlib.md5(r["well"].encode("utf-8")).hexdigest(), 16) % 2
    TR = [r for r in R if par(r) == 0]; TE = [r for r in R if par(r) == 1]
    best = None
    for J, n, p in itertools.product((40, 80, 150), (5, 10, 30), (0.8, 0.9, 1.01)):
        drop = [r for r in TR if r["J"] >= J and r["n"] <= n and r["p"] < p]
        h, g = sum(map(harm, drop)), sum(map(good, drop))
        sc = h - 2 * g
        if best is None or sc > best[0]:
            best = (sc, J, n, p, len(drop), h, g)
    _, J, n, p, nd, h, g = best
    drop = [r for r in TE if r["J"] >= J and r["n"] <= n and r["p"] < p]
    h2, g2 = sum(map(harm, drop)), sum(map(good, drop))
    print(f"выбрано на чётных: J ≥ {J}, n ≤ {n}, p < {p} → отброшено {nd}, вредных {h}, полезных {g}")
    print(f"проверка на нечётных: отброшено {len(drop)}, вредных {h2}, полезных {g2}")
    ok = h2 >= 2 * max(1, g2) and len(drop) >= 150
    print(f"★ КРИТЕРИЙ §6.400: вредных {h2} ≥ 2 × {g2}, отброшено {len(drop)} ≥ 150 → {'РУЧКА + A/B' if ok else '⛔'}")


if __name__ == "__main__":
    main()
