r"""§6.407 — «короткая (покрытие < 0.9)»: где теряются строки эталона (верх / низ / внутри) и что на них (кандидат кэша, продолжающий
нашу трассу / другая наша кривая / свободная тушь / пусто). Оракул продления по кандидату и правило без эталона.

  _short_cov_probe.py [--mode NSE28] [--tsv pop_curves.tsv] [--all]
     --all — правило продления на ВСЕХ кривых выдачи (вред на верных), мера — plane2 в пикселях (без уровней)
"""
import sys, json, argparse, hashlib, pickle, collections, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")
K, AGREE, JUMP = 20, 15, 30


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def todict(tr):
    if isinstance(tr, dict):
        return {int(y): float(x) for y, x in tr.items()}
    if isinstance(tr, tuple) and len(tr) == 2:
        return {int(y): float(x) for y, x in zip(tr[0], tr[1])}
    return {}


def extend(tr, cands, others):
    """продление концов трассы по кандидату, совпадающему с ней на ≥ AGREE из последних K строк; стоп — конец кандидата, рывок > JUMP,
    строка, занятая другой нашей кривой (≤ 3 px)"""
    if len(tr) < K:
        return dict(tr), 0
    out = dict(tr); added = 0
    ys = sorted(tr)
    for end, sgn in ((ys[-1], 1), (ys[0], -1)):
        win = [end - sgn * i for i in range(K)]
        best = None
        for c in cands:
            ag = sum(1 for y in win if y in c and y in tr and abs(c[y] - tr[y]) <= 3)
            if ag < AGREE or (end + sgn) not in c:
                continue
            n = 0; y = end + sgn; px = tr[end]
            while y in c and abs(c[y] - px) <= JUMP and y not in out and not any(y in o and abs(o[y] - c[y]) <= 3 for o in others):
                px = c[y]; n += 1; y += sgn
            if n and (best is None or n > best[0]):
                best = (n, c)
        if best:
            n, c = best; y = end + sgn
            for _ in range(n):
                out[y] = c[y]; y += sgn
            added += n
    return out, added


def job(args):
    mode, src, names, allc = args
    import _sample_review as SR
    from auto import imaging as im
    st = src.stem
    od = TS / "rp_lvl" / mode / sdir(st)
    pk = next((TS / d / (sdir(st) + ".pkl") for d in ("tcache", "tcache_out") if (TS / d / (sdir(st) + ".pkl")).exists()), None)
    got = next(iter(sorted(od.glob("*_auto.nlgx"))), None) if od.is_dir() else None
    if pk is None or got is None:
        return []
    try:
        _, _, gts, wr = SR.curves(src, got)
        cache = pickle.load(open(pk, "rb"))
    except Exception:
        return []
    cands = [d for L_ in (cache.get("traces") or [], cache.get("alt") or []) for _, tr in L_ for d in [todict(tr)] if len(d) >= 50]
    out = []
    for n in (names if not allc else [w for w in wr if w in gts]):
        if n not in wr or n not in gts:
            continue
        tr, g = wr[n], gts[n]
        SR._TREES.clear()
        d0, c0 = SR.err(tr, g)
        miss = [y for y in g if y not in tr]
        ys = sorted(tr) or [0]
        pos = collections.Counter("верх" if y < ys[0] else "низ" if y > ys[-1] else "внутри" for y in miss)
        others = [v for k, v in wr.items() if k != n]
        lab = collections.Counter()
        for y in miss[::2]:
            x = g[y]
            if any(y in o and abs(o[y] - x) <= 3 for o in others):
                lab["занята"] += 1
            elif any(y in c and abs(c[y] - x) <= 3 for c in cands):
                lab["кандидат"] += 1
            else:
                lab["нет"] += 1
        ext, added = extend(tr, cands, others)
        SR._TREES.clear()
        d1, c1 = SR.err(ext, g)
        out.append(dict(sheet=src.name, name=n, d0=d0, c0=c0, d1=d1, c1=c1, added=added, miss=len(miss), **{"p_" + k: v for k, v in pos.items()},
                        **{"l_" + k: v for k, v in lab.items()}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--tsv", default=r"F:/nds/output/sample_2026-11-24/pop_curves.tsv")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    R0 = list(csv.DictReader(open(a.tsv, encoding="utf-8"), delimiter="\t"))
    want = collections.defaultdict(list)
    for r in R0:
        if a.all or r["причина"].startswith("короткая"):
            want[r["лист"]].append(r["кривая"])
    files = {f.name: f for f in Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx")}
    jobs = [(a.mode, files[s], v, a.all) for s, v in sorted(want.items()) if s in files]
    print(f"листов {len(jobs)}, кривых {sum(len(j[2]) for j in jobs)}")
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=2)):
            R += r
            if (i + 1) % 300 == 0:
                print(f"  листов {i + 1}", flush=True)
    tag = "all" if a.all else "short"
    (TS / f"short_cov_{tag}.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    H = lambda d, c: d is not None and d <= 3 and c >= 0.9
    print(f"кривых {len(R)}; честных до {sum(H(r['d0'], r['c0']) for r in R)}, после продления {sum(H(r['d1'], r['c1']) for r in R)}")
    print(f"  исправлено {sum(H(r['d1'], r['c1']) and not H(r['d0'], r['c0']) for r in R)}, испорчено {sum(H(r['d0'], r['c0']) and not H(r['d1'], r['c1']) for r in R)}, "
          f"продлено кривых {sum(r['added'] > 0 for r in R)}, строк {sum(r['added'] for r in R)}")
    if not a.all:
        P = collections.Counter(); L = collections.Counter()
        for r in R:
            for k in ("верх", "низ", "внутри"):
                P[k] += r.get("p_" + k, 0)
            for k in ("занята", "кандидат", "нет"):
                L[k] += r.get("l_" + k, 0)
        print("потерянные строки эталона:", dict(P), "; на них (шаг 2):", dict(L))
        cv = np.array([r["c0"] for r in R]); print(f"покрытие: медиана {np.median(cv):.3f}, квартили {np.percentile(cv, 25):.3f} / {np.percentile(cv, 75):.3f}")


if __name__ == "__main__":
    main()
