r"""§6.404 — анатомия свободной туши: крутизна, разрывы, пересечения, бледность (неверные кривые NSE28, эталон с поправками).

  _free_ink_anatomy.py [--mode NSE28] [--workers 4] [--step 2] [--limit 0]
"""
import sys, json, argparse, hashlib, pickle, collections, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")
BAD = {"не та линия", "на другой кривой эталона", "близко (3–6 px)"}
# O своя верна, B занята, C кандидат, F свободная тушь, E пусто, S «крутизна»: своя/кандидат в размахе эталона ±1 строка
CODES = "OBCFES"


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
        others = [v for k, v in ours.items() if k != n]
        ogt = [v for k, v in gt.items() if k != n]
        mine = ours.get(n, {})
        lab, slo, con, ngt, dmine = [], [], [], [], []
        for y in sorted(g)[::step]:
            x = g[y]; yi, xi = int(y), int(round(x))
            if not (0 <= yi < H and 2 <= xi < W - 2):
                continue
            xs = [g[t] for t in (y - 1, y, y + 1) if t in g]
            lo, hi = min(xs) - 3, max(xs) + 3
            sl = (max(xs) - min(xs)) / max(1, len(xs) - 1)
            row = gray[yi, max(0, xi - 60):xi + 61]
            dark = float(np.percentile(row, 90)) - float(gray[yi, xi - 2:xi + 3].min())
            near = lambda d: y in d and abs(d[y] - x) <= 3
            span = lambda d: y in d and lo <= d[y] <= hi
            if near(mine):
                c = "O"
            elif dark < 40:
                c = "E"
            elif any(near(o) for o in others):
                c = "B"
            elif any(near(d) for d in cands):
                c = "C"
            elif span(mine) or any(span(d) for d in cands):
                c = "S"
            else:
                c = "F"
            dg = min((abs(o[y] - x) for o in ogt if y in o), default=999.0)
            lab.append(c); slo.append(round(sl, 2)); con.append(round(dark)); ngt.append(round(min(dg, 999.0), 1))
            dmine.append(round(abs(mine[y] - x), 1) if y in mine else -1)
        out.append(dict(sheet=src.name, name=n, lab="".join(lab), slope=slo, con=con, ngt=ngt, dmine=dmine))
    return out


def runs(s):
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        yield s[i], i, j
        i = j


def report(R, step):
    tot = collections.Counter(c for r in R for c in r["lab"])
    S = sum(tot.values()) or 1
    print(f"кривых {len(R)}, строк (шаг {step}) {S}")
    for c, nm in zip(CODES, ("своя верна", "занята", "кандидат", "свободная тушь", "пусто", "крутизна (в размахе)")):
        print(f"  {nm:22s} {tot[c]:8d} {tot[c] / S:6.1%}")
    F = tot["F"] or 1
    # (а) крутизна
    sf = np.array([s for r in R for c, s in zip(r["lab"], r["slope"]) if c == "F"])
    so = np.array([s for r in R for c, s in zip(r["lab"], r["slope"]) if c == "O"])
    print(f"(а) |dx/dy| > 2: свободная {np.mean(sf > 2):.1%}, своя верна {np.mean(so > 2):.1%}; медианы {np.median(sf):.2f} / {np.median(so):.2f}")
    # (г) бледность
    cf = np.array([v for r in R for c, v in zip(r["lab"], r["con"]) if c == "F"])
    co = np.array([v for r in R for c, v in zip(r["lab"], r["con"]) if c == "O"])
    print(f"(г) контраст < 60: свободная {np.mean(cf < 60):.1%}, своя верна {np.mean(co < 60):.1%}; медианы {np.median(cf):.0f} / {np.median(co):.0f}")
    # куски
    L, ends, cross, rl = collections.Counter(), collections.Counter(), 0, []
    short_rows = cross_rows = 0
    for r in R:
        s = r["lab"]
        for c, i, j in runs(s):
            if c != "F":
                continue
            n = (j - i) * step
            rl.append(n)
            a = s[i - 1] if i > 0 else "|"
            b = s[j] if j < len(s) else "|"
            ends["".join(sorted(a + b))] += 1
            if n <= 30 and a in "OCS" and b in "OCS":
                short_rows += j - i
            ng = r["ngt"]
            cr = min(ng[max(0, i - 3):i + 3] + ng[max(0, j - 3):j + 3]) <= 10
            if cr:
                cross_rows += j - i
                cross += 1
    rl = np.array(rl)
    print(f"кусков свободной туши {len(rl)}; длина строк: медиана {np.median(rl):.0f}, квартили {np.percentile(rl, 25):.0f}/{np.percentile(rl, 75):.0f}, "
          f"доля строк в кусках > 200: {rl[rl > 200].sum() / max(1, rl.sum()):.1%}")
    print(f"(б) куски ≤ 30 строк между своей/кандидатом: {short_rows / F:.1%} строк свободной")
    print(f"(в) другая линия эталона ≤ 10 px у конца куска: {cross_rows / F:.1%} строк свободной ({cross} кусков)")
    print("концы кусков (пара соседних меток, | — край):", ", ".join(f"{k}:{v}" for k, v in ends.most_common(12)))
    # где наша трасса этой кривой на свободных строках
    dm = np.array([d for r in R for c, d in zip(r["lab"], r["dmine"]) if c == "F"])
    print(f"наша трасса той же кривой на свободных строках: нет {np.mean(dm < 0):.1%}; расстояние (где есть) медиана {np.median(dm[dm >= 0]):.0f} px, "
          f"≤ 20 px {np.mean((dm >= 0) & (dm <= 20)):.1%}")
    gf = np.array([v for r in R for c, v in zip(r["lab"], r["ngt"]) if c == "F"])
    go = np.array([v for r in R for c, v in zip(r["lab"], r["ngt"]) if c == "O"])
    print(f"другая линия эталона ≤ 10 px на самой строке: свободная {np.mean(gf <= 10):.1%}, своя верна {np.mean(go <= 10):.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report", action="store_true", help="только отчёт по готовому json")
    a = ap.parse_args()
    outp = TS / "free_ink_anatomy.json"
    if a.report:
        report(json.loads(outp.read_text(encoding="utf-8")), a.step)
        return
    R0 = list(csv.DictReader(open(r"F:/nds/output/sample_2026-11-24/pop_curves.tsv", encoding="utf-8"), delimiter="\t"))
    want = collections.defaultdict(list)
    for r in R0:
        if r["причина"] in BAD:
            want[r["лист"]].append(r["кривая"])
    files = {f.name: f for f in Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx")}
    jobs = [(a.mode, files[s], v, a.step) for s, v in sorted(want.items()) if s in files]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"листов {len(jobs)}, кривых {sum(len(j[2]) for j in jobs)}")
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=4)):
            R += r
            if (i + 1) % 200 == 0:
                print(f"  листов {i + 1}", flush=True)
    tmp = outp.with_suffix(".tmp")
    tmp.write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    tmp.replace(outp)
    report(R, a.step)


if __name__ == "__main__":
    main()
