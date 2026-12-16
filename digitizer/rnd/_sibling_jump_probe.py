r"""§6.399 — разведка: короткие уходы нашей трассы на соседнюю НАШУ кривую → хорда. Только выдача (правило) + эталон (оценка).

  _sibling_jump_probe.py [--mode NSE28] [--L 60] [--workers 6]
"""
import sys, json, argparse, hashlib, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")
ON, FAR, PRE, SAME = 2.0, 15.0, 10, 10.0


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def fix_curve(c, sibs, L):
    """c, sibs — {строка: x}; → (новая трасса, [(y0, y1)] заменённых отрезков)"""
    out = dict(c); runs = []
    ys = sorted(c)
    for s in sibs:
        on = [y for y in ys if y in s and abs(out[y] - s[y]) <= ON]
        if not on:
            continue
        # отрезки подряд идущих строк «на соседе»
        grp, cur = [], [on[0]]
        for y in on[1:]:
            if y - cur[-1] <= 2:
                cur.append(y)
            else:
                grp.append(cur); cur = [y]
        grp.append(cur)
        for g in grp:
            y0, y1 = g[0], g[-1]
            if y1 - y0 + 1 > L:
                continue
            a, b = y0 - PRE, y1 + PRE
            if a not in out or b not in out or a not in s or b not in s:
                continue
            if abs(out[a] - s[a]) < FAR or abs(out[b] - s[b]) < FAR or abs(out[a] - out[b]) > SAME:
                continue
            for y in range(a + 1, b):
                if y in out:
                    out[y] = out[a] + (out[b] - out[a]) * (y - a) / (b - a)
            runs.append((a + 1, b - 1))
    return out, runs


def stats(t, g):
    com = [y for y in t if y in g]
    if len(com) < 50:
        return None
    d = np.array([abs(t[y] - g[y]) for y in com])
    return dict(med=float(np.median(d)), cov=len(com) / len(g), extra=float(np.mean(d > 10)))


def job(args):
    mode, src, L = args
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    import _truth_fixes as TF
    od = TS / "rp_lvl" / mode / sdir(src.stem)
    try:
        mo = extract(str(next(od.glob("*_auto.nlgx")))); mt = TF.apply(extract(str(src)), src)
        pick = json.loads(next(od.glob("*_pick.json")).read_text(encoding="utf-8"))
    except Exception:
        return []
    slots = {s["name"] for s in pick.get("slots", [])}
    ours = {c["name"]: dense(c) for c in mo["curves"] if c["name"] in slots}
    ours = {k: v for k, v in ours.items() if len(v) >= 200}
    gt = {c["name"]: dense(c) for c in mt["curves"]}
    out = []
    for n, c in ours.items():
        new, runs = fix_curve(c, [v for k, v in ours.items() if k != n], L)
        g = gt.get(n)
        rec = dict(sheet=src.name, name=n, nruns=len(runs), rows=sum(b - a + 1 for a, b in runs))
        if g is not None and len(g) >= 200:
            b0, b1 = stats(c, g), stats(new, g)
            if b0 and b1:
                rec.update(before=b0, after=b1)
                fx = br = 0
                for a, b in runs:
                    for y in range(a, b + 1):
                        if y in g and y in c and y in new:
                            d0, d1 = abs(c[y] - g[y]), abs(new[y] - g[y])
                            fx += d0 > 6 and d1 <= 3; br += d0 <= 3 and d1 > 6
                rec.update(fixed=fx, broken=br)
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--L", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    files = sorted(Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx"))
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, [(a.mode, f, a.L) for f in files], chunksize=8)):
            R += r
            if (i + 1) % 500 == 0:
                print(f"  листов {i + 1}", flush=True)
    (TS / "sibling_jump_probe.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    E = [r for r in R if "before" in r]
    hon = lambda s: s["med"] <= 3 and s["cov"] >= 0.9
    clean = lambda s: hon(s) and s["extra"] <= 0.05
    touched = [r for r in E if r["nruns"]]
    fx = sum(r["fixed"] for r in E); br = sum(r["broken"] for r in E)
    dc = sum(clean(r["after"]) for r in E) - sum(clean(r["before"]) for r in E)
    lost = sum(1 for r in E if hon(r["before"]) and not hon(r["after"]))
    gain = sum(1 for r in E if not hon(r["before"]) and hon(r["after"]))
    print(f"кривых выдачи {len(R)}, с эталоном {len(E)}; тронуто кривых {len(touched)} на {len({r['sheet'] for r in touched})} листах, "
          f"отрезков {sum(r['nruns'] for r in R)}, строк {sum(r['rows'] for r in R)}")
    print(f"строки отрезков: исправлено {fx}, испорчено {br}; чистых (честна и лишнего ≤ 5%) {sum(clean(r['before']) for r in E)} → "
          f"{sum(clean(r['after']) for r in E)} ({dc:+d}); честность: потеряли {lost}, приобрели {gain}; лишних строк у тронутых "
          f"{np.mean([r['before']['extra'] for r in touched if 'before' in r]):.2%} → {np.mean([r['after']['extra'] for r in touched if 'before' in r]):.2%}")
    ok = dc >= 30 and lost <= 3 and fx >= 4 * max(1, br)
    print(f"★ КРИТЕРИЙ §6.399: чистых {dc:+d} ≥ +30, потерь {lost} ≤ 3, исправлено {fx} ≥ 4 × {br} → {'РУЧКА + A/B' if ok else '⛔'}")
    W = collections.Counter()
    for r in touched:
        W[r["sheet"]] += r["rows"]
    print("больше всего строк заменено:", "; ".join(f"{s[:45]} {v}" for s, v in W.most_common(6)))


if __name__ == "__main__":
    main()
