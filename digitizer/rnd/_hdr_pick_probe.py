r"""§6.394 — разведка: слоту с хроматическим цветом шапки, у трассы которого другой цвет туши, — свободный кандидат цвета шапки.

  _hdr_pick_probe.py [--mode NSE28] [--workers 4]

Листы — `header_cloud/header_colors.json` (615). Кандидаты — кэш ведения (`tcache` / `tcache_out`: прод `traces` + декодер `alt`).
Цвет туши — `auto/header_swap.ink_rgb / family` (мера прода). Оценка — пиксели против эталона (медиана |dx| ≤ 3, покрытие ≥ 0.9).
"""
import sys, json, argparse, hashlib, pickle, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")
HDR = TS / "header_cloud" / "header_colors.json"


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def cmp(a, b, base_rows):
    com = [y for y in a if y in b]
    if len(com) < 50:
        return 999.0, 0.0
    return float(np.median([abs(a[y] - b[y]) for y in com])), len(com) / max(1, base_rows)


def job(args):
    mode, sheet, hdr, src = args
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from auto import imaging as im, header_swap as HS
    im.EXIF_TRANSPOSE = False
    st = Path(sheet).stem
    od = TS / "rp_lvl" / mode / sdir(st)
    fs = sorted(od.glob("*_auto.nlgx")) if od.is_dir() else []
    pk = next((TS / d / (sdir(st) + ".pkl") for d in ("tcache", "tcache_out") if (TS / d / (sdir(st) + ".pkl")).exists()), None)
    if not fs or pk is None:
        return sheet, None
    try:
        mt = extract(str(src)); mo = extract(str(fs[0]))
        pick = json.loads(next(od.glob("*_pick.json")).read_text(encoding="utf-8"))
        cache = pickle.load(open(pk, "rb"))
    except Exception as e:
        return sheet, None
    trk = {s["name"]: s.get("track", 0) for s in pick.get("slots", [])}
    rgb = im.load_rgb(cache["image"]); gray = rgb.mean(2)
    fam = lambda tr: HS.family(HS.ink_rgb(rgb, gray, {y: float(int(round(x))) for y, x in tr.items()})) if len(tr) >= 200 else None
    cands = []
    for src_, L_ in (("prod", cache.get("traces") or []), ("dec", cache.get("alt") or [])):
        for L, tr in L_:
            d = ({int(y): float(x) for y, x in tr.items()} if isinstance(tr, dict) else
                 {int(y): float(x) for y, x in zip(tr[0], tr[1])} if isinstance(tr, tuple) and len(tr) == 2 else {})
            if len(d) >= 200:
                cands.append(dict(src=src_, track=int(getattr(L, "track_index", 0)), d=d, fam=fam(d)))
    ours = {c["name"]: dense(c) for c in mo["curves"] if c["name"] in trk}
    gt = {c["name"]: dense(c) for c in mt["curves"]}
    H = {n: HS.WORD.get(c) for n, c in hdr.items()}
    recs = []
    # проверка координат: наша трасса совпадает с каким-то кандидатом
    sanity = []
    for n, d in ours.items():
        if len(d) >= 200:
            sanity.append(min([cmp(d, c["d"], len(d))[0] for c in cands] or [999.0]) <= 1.5)
    for n, d in ours.items():
        h = H.get(n)
        if h is None or h < 0 or len(d) < 200:
            continue
        f = fam(d)
        g = gt.get(n)
        hon_our = None
        if g is not None and len(g) >= 200:
            md, cv = cmp(d, g, len(g)); hon_our = md <= 3 and cv >= 0.9
        rec = dict(sheet=sheet, name=n, hfam=h, ofam=f, hon_our=hon_our, cand=None, hon_cand=None)
        if f != h:
            others = [ours[m] for m in ours if m != n]
            y0, y1 = min(d), max(d)
            best = None
            for c in cands:
                if c["track"] != trk[n] or c["fam"] != h:
                    continue
                if any(cmp(c["d"], o, len(c["d"]))[0] <= 3 for o in others):
                    continue
                cov = sum(1 for y in c["d"] if y0 <= y <= y1) / max(1, y1 - y0 + 1)
                if cov >= 0.5 and (best is None or cov > best[0]):
                    best = (cov, c)
            if best is not None:
                rec["cand"] = best[1]["src"]
                if g is not None and len(g) >= 200:
                    md, cv = cmp(best[1]["d"], g, len(g)); rec["hon_cand"] = md <= 3 and cv >= 0.9
                rec["same_as_our"] = cmp(best[1]["d"], d, len(d))[0] <= 3
        if hon_our is False and g is not None and len(g) >= 200:      # §6.396: потолок — честный кандидат, его цвет и держатель
            hc = [c for c in cands if c["track"] == trk[n] and (lambda r: r[0] <= 3 and r[1] >= 0.9)(cmp(c["d"], g, len(g)))]
            rec["c_hon"] = len(hc) > 0
            hcol = [c for c in hc if c["fam"] == h]
            rec["c_hon_col"] = len(hcol) > 0
            hold = "none"
            if hcol:
                c = hcol[0]
                holders = [m for m in ours if m != n and len(ours[m]) >= 200 and cmp(c["d"], ours[m], len(c["d"]))[0] <= 3]
                if holders:
                    hm = H.get(holders[0])
                    hold = "same" if hm == h else "other"
            rec["c_hold"] = hold
        recs.append(rec)
    return sheet, dict(recs=recs, sanity=sanity)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    hdr = json.loads(HDR.read_text(encoding="utf-8"))
    SRC = {q.name: q for q in Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx")}
    jobs = [(a.mode, s, h, SRC[s]) for s, h in hdr.items() if s in SRC]
    print(f"листов с цветами шапки {len(hdr)}, с эталоном в архиве {len(jobs)}", flush=True)
    R, S = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (s, r) in enumerate(ex.map(job, jobs, chunksize=4)):
            if r:
                R += r["recs"]; S += r["sanity"]
            if (i + 1) % 100 == 0:
                print(f"  листов {i + 1}", flush=True)
    (TS / "hdr_pick_probe.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    print(f"сверка координат: наша трасса = кандидат кэша у {np.mean(S):.1%} из {len(S)}")
    mis = [r for r in R if r["ofam"] != r["hfam"]]
    print(f"слотов с хроматическим цветом шапки {len(R)}; цвет туши не совпал {len(mis)} (из них наша неверна "
          f"{sum(1 for r in mis if r['hon_our'] is False)}, верна {sum(1 for r in mis if r['hon_our'])})")
    act = [r for r in mis if r["cand"] is not None and not r.get("same_as_our")]
    fix = sum(1 for r in act if r["hon_our"] is False and r["hon_cand"])
    brk = sum(1 for r in act if r["hon_our"] and not r["hon_cand"])
    print(f"есть свободный кандидат цвета шапки: {len(act)} (прод {sum(1 for r in act if r['cand'] == 'prod')}, декодер "
          f"{sum(1 for r in act if r['cand'] == 'dec')}); неверно → верно {fix}, верно → неверно {brk}, неверно → неверно "
          f"{sum(1 for r in act if r['hon_our'] is False and not r['hon_cand'])}, верно → верно {sum(1 for r in act if r['hon_our'] and r['hon_cand'])}")
    W = [r for r in R if r["hon_our"] is False and "c_hon" in r]
    if W:
        adr = [r for r in W if r["c_hon"] and r["c_hon_col"] and r["c_hold"] in ("none", "other")]
        print(f"§6.396 потолок: неверных хроматических слотов {len(W)}; честный кандидат в пуле трека {sum(r['c_hon'] for r in W)}; "
              f"из них цвета шапки {sum(r['c_hon_col'] for r in W)}; держатель: никто {sum(1 for r in W if r['c_hon_col'] and r['c_hold'] == 'none')}, "
              f"слот с другим цветом шапки {sum(1 for r in W if r['c_hon_col'] and r['c_hold'] == 'other')}, с тем же "
              f"{sum(1 for r in W if r['c_hon_col'] and r['c_hold'] == 'same')}; цвет туши нашей ≠ шапке у адресуемых "
              f"{sum(1 for r in adr if r['ofam'] != r['hfam'])}")
        print(f"★ КРИТЕРИЙ §6.396: адресуемых {len(adr)} ≥ 80 → {'СТЕНД РАСКЛАДКИ' if len(adr) >= 80 else '⛔'}")
    ok = fix - brk >= 15 and brk <= fix / 4
    print(f"★ КРИТЕРИЙ §6.394: {fix} − {brk} = {fix - brk:+d} ≥ +15, испорченных ≤ ¼ → {'РУЧКА + A/B' if ok else '⛔'}")


if __name__ == "__main__":
    main()
