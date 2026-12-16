r"""§6.401 — перепись туши под трассой эталона у неверных кривых NSE28: занята / кандидат / свободная тушь / пусто.

  _miss_ink_census.py [--mode NSE28] [--workers 4] [--step 5]
"""
import sys, json, argparse, hashlib, pickle, collections, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")
BAD = {"не та линия", "на другой кривой эталона", "близко (3–6 px)"}
KINDS = ("своя верна", "занята", "кандидат", "свободная тушь", "пусто")


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def todict(tr):
    if isinstance(tr, dict):
        return {int(y): float(x) for y, x in tr.items()}
    if isinstance(tr, tuple) and len(tr) == 2:
        return {int(y): float(x) for y, x in zip(tr[0], tr[1])}
    return {}


def job(args):
    mode, src, names, step = args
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
        gray = im.load_rgb(cache["image"]).mean(2)
    except Exception:
        return []
    H, W = gray.shape
    slots = {s["name"] for s in pick.get("slots", [])}
    ours = {c["name"]: dense(c) for c in mo["curves"] if c["name"] in slots}
    cands = [d for L_ in (cache.get("traces") or [], cache.get("alt") or []) for _, tr in L_ for d in [todict(tr)] if len(d) >= 50]
    gt = {c["name"]: dense(c) for c in mt["curves"]}
    out = []
    for n in names:
        g = gt.get(n)
        if not g:
            continue
        cnt = collections.Counter()
        others = [v for k, v in ours.items() if k != n]
        mine = ours.get(n, {})
        for y in sorted(g)[::step]:
            x = g[y]; yi, xi = int(y), int(round(x))
            if not (0 <= yi < H and 2 <= xi < W - 2):
                continue
            row = gray[yi, max(0, xi - 60):xi + 61]
            dark = float(np.percentile(row, 90)) - float(gray[yi, xi - 2:xi + 3].min())
            if y in mine and abs(mine[y] - x) <= 3:
                cnt["своя верна"] += 1
            elif dark < 40:
                cnt["пусто"] += 1
            elif any(y in o and abs(o[y] - x) <= 3 for o in others):
                cnt["занята"] += 1
            elif any(y in c and abs(c[y] - x) <= 3 for c in cands):
                cnt["кандидат"] += 1
            else:
                cnt["свободная тушь"] += 1
        out.append(dict(sheet=src.name, name=n, **cnt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--step", type=int, default=5)
    a = ap.parse_args()
    R0 = list(csv.DictReader(open(r"F:/nds/output/sample_2026-11-24/pop_curves.tsv", encoding="utf-8"), delimiter="\t"))
    want = collections.defaultdict(list)
    for r in R0:
        if r["причина"] in BAD:
            want[r["лист"]].append(r["кривая"])
    files = {f.name: f for f in Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx")}
    jobs = [(a.mode, files[s], v, a.step) for s, v in sorted(want.items()) if s in files]
    print(f"листов {len(jobs)}, кривых {sum(len(j[2]) for j in jobs)}")
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=4)):
            R += r
            if (i + 1) % 200 == 0:
                print(f"  листов {i + 1}", flush=True)
    (TS / "miss_ink_census.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    tot = collections.Counter()
    for r in R:
        for k in KINDS:
            tot[k] += r.get(k, 0)
    S = sum(tot.values()) or 1
    print(f"кривых разобрано {len(R)}, строк {S}")
    for k in KINDS:
        print(f"  {k:15s} {tot[k]:8d}  {tot[k] / S:6.1%}")
    dom = collections.Counter()
    for r in R:
        s = sum(r.get(k, 0) for k in KINDS)
        if s:
            dom[max(KINDS, key=lambda k: r.get(k, 0))] += 1
    print("по кривым (что преобладает):", dict(dom))


if __name__ == "__main__":
    main()
