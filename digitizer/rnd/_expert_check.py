r"""_expert_check.py — лист проверки для эксперта (20.12): где итоговая оцифровка (FINAL) и НЕПРОВЕРЕННЫЙ эталон сорта B ведут РАЗНЫЕ линии.

Зачем: эталон сорта B (выгрузка из телеграма) делали до экспертной проверки. Там, где наша линия и линия эталона расходятся, неизвестно,
кто прав. Ответ эксперта по каждому месту: (1) правит эталон (`taskS/truth_fixes.json`), (2) даёт проверенные метки выбора ветви.
Берём только расхождения ЛИНИИ («не та линия», «на другой кривой эталона»), не имени и не уровня масштаба (приоритет 18.12).

  _expert_check.py --n 40 --out F:/nds/output/check_2026-12-20
"""
import sys, argparse, json, base64, csv
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
for _p in (r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"):
    sys.path.insert(0, _p)
from pathlib import Path
from collections import Counter
import numpy as np
import _sample_review as SR
from extract_nlgx import depth_of

LINE = ("не та линия", "на другой кривой эталона")


def tier_b():
    R = csv.DictReader(open(r"F:/nds/projects/Archive/_intake_merged.tsv", encoding="utf-8"), delimiter="\t")
    return {r["sheet"] for r in R if r["tier"] == "B"}


def worst_run(g, w):
    """самый длинный кусок, где наша линия дальше 6 px от эталона → (y0, y1)"""
    com = sorted(y for y in g if y in w)
    bad = [y for y in com if abs(w[y] - g[y]) > 6]
    if not bad:
        return None
    runs, st = [], 0
    for i in range(1, len(bad) + 1):
        if i == len(bad) or bad[i] - bad[i - 1] > 20:
            runs.append((bad[st], bad[i - 1])); st = i
    return max(runs, key=lambda t: t[1] - t[0]), len(bad), len(com)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default=r"F:/nds/output/check_2026-12-20")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    B = tier_b(); TRACK = SR.load_tracks()
    SRC = {q.name: q for q in SR.ARCH.glob("*/wlg/*.nlgx")}
    cand = []
    for nm, src in sorted(SRC.items()):
        if Path(nm).stem not in B:
            continue
        got = next(iter(sorted((SR.FINAL / SR.sheet_dir(nm)).glob("*_auto.nlgx"))), None)
        if got is None:
            continue
        recs, extra, cnt = SR.diagnose(src, got, TRACK.get(nm, {}))
        L = [r for r in recs if r["cat"] in LINE]
        if L:
            cand.append((nm, src.parent.parent.name, len(L), max(r["d"] or 0 for r in L), cnt))
    print(f"★ листов сорта B с расхождением линии: {len(cand)}")
    # понятные вопросы: 1–2 расхождения на лист, большое расстояние (видно, что линии разные); не больше 2 листов со скважины
    cand.sort(key=lambda t: (t[2] > 2, -t[3]))
    pick, per = [], Counter()
    for c in cand:
        if per[c[1]] >= 2:
            continue
        pick.append(c); per[c[1]] += 1
        if len(pick) >= a.n:
            break
    from PIL import Image
    import _final_exif
    from dataset_build import find_image
    rows, meta = [], []
    for i, (nm, well, k, dmax, cnt) in enumerate(pick, 1):
        src = SRC[nm]; img = find_image(src)
        got = next(iter(sorted((SR.FINAL / SR.sheet_dir(nm)).glob("*_auto.nlgx"))))
        if img is None:
            continue
        with Image.open(img) as im:
            if im.size[0] * im.size[1] > 400e6:
                continue
        recs, extra, cnt = SR.diagnose(src, got, TRACK.get(nm, {}))
        mt, mw, gts, wr = SR.curves(src, got)
        rgb = _final_exif.load_rgb(str(img)); tag = f"{i:02d}"
        files = SR.render(rgb, mt, mw, gts, wr, recs, f"{tag}. {nm}  (скв. {well})", out, tag)
        del rgb
        qs = []
        for r in recs:
            if r["cat"] not in LINE:
                continue
            wr_ = worst_run(gts[r["curve"]], wr[r["curve"]])
            if wr_ is None:
                continue
            (y0, y1), nb, nc = wr_
            d0, d1 = depth_of(mt, y0), depth_of(mt, y1)
            dep = f"{d0:.0f}–{d1:.0f} м" if np.isfinite(d0) and np.isfinite(d1) else f"строки {y0}–{y1}"
            qs.append({"curve": r["curve"], "depth": dep, "share": round(nb / max(1, nc), 2),
                       "on": r.get("on", "")})
            rows.append([tag, nm, well, r["curve"], dep, f"{nb / max(1, nc):.0%}", r.get("on", ""), "", ""])
        meta.append({"tag": tag, "sheet": nm, "well": well, "files": files, "q": qs, "truth": str(src), "final": str(got)})
        print(f"  {tag} {nm}: {[q['curve'] + ' ' + q['depth'] for q in qs]}")
    hdr = ["№", "лист", "скважина", "кривая", "где расходятся (худший кусок)", "доля строк врозь", "наша легла на линию эталона",
           "ОТВЕТ: эталон / наша / обе неверны", "комментарий"]
    with open(out / "ПРОВЕРКА.tsv", "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, delimiter="\t").writerows([hdr] + rows)
    json.dump(meta, open(out / "check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    b64 = lambda fn: base64.b64encode((out / fn).read_bytes()).decode()
    H = ["<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>",
         "<title>Проверка: эталон против оцифровки</title><style>body{font:15px/1.45 system-ui,sans-serif;margin:16px}"
         "img{max-width:100%;border:1px solid #ccc;margin:4px 0}td,th{border:1px solid #ccc;padding:3px 8px}table{border-collapse:collapse}"
         "h2{margin-top:2em}.q{background:#fff6d6;padding:6px 10px;border-left:4px solid #e0a000}</style>",
         f"<h1>Что проверить: {len(meta)} листов, {len(rows)} кривых</h1>",
         "<p>Это листы сорта B — эталон из телеграма, сделанный до проверки эксперта. На каждом наша оцифровка и эталон ведут "
         "<b>разные линии</b> (не имя и не масштаб — именно линию). Толстая полупрозрачная — эталон, тонкая того же цвета — наша.</p>"
         "<p><b>По каждой кривой нужен один ответ:</b> <i>эталон</i> (прав эталон, ошиблись мы), <i>наша</i> (ошибся эталон), "
         "<i>обе неверны</i>. Ответ можно вписать в ПРОВЕРКА.tsv (колонка «ОТВЕТ») или прислать строкой: «03 GZ1 — наша».</p>"]
    for m in meta:
        H.append(f"<h2>{m['tag']}. {m['sheet']} <small>(скв. {m['well']})</small></h2>")
        for q in m["q"]:
            H.append(f"<div class=q><b>{q['curve']}</b>: расходятся на {q['share']:.0%} строк, худший кусок {q['depth']}"
                     + (f"; наша легла на линию эталона <b>{q['on']}</b>" if q["on"] else "")
                     + " — <b>кто прав: эталон / наша / обе неверны?</b></div>")
        for fn in [m["files"]["overview"]] + [z[2] for z in m["files"].get("zoom", [])]:
            H.append(f"<img src='data:image/jpeg;base64,{b64(fn)}'>")
    (out / "ПРОВЕРКА.html").write_text("\n".join(H), encoding="utf-8")
    print(f"★ {out / 'ПРОВЕРКА.html'}: {len(meta)} листов, {len(rows)} вопросов")


if __name__ == "__main__":
    main()
