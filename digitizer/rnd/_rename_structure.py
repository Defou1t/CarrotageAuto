r"""§6.406 — устройство «верно под другим именем» (NSE28, эталон с поправками): обмен парой / цикл / цепочка / имя вне эталона.

  _rename_structure.py [--mode NSE28] [--workers 4]
"""
import sys, json, argparse, collections, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")


def job(args):
    mode, src, track = args
    import _sample_review as SR
    SR.MODE = mode; SR.OOF = SR.TS / "rp_lvl" / mode
    got = next(iter(sorted((SR.OOF / SR.sheet_dir(src.name)).glob("*_auto.nlgx"))), None)
    if got is None:
        return []
    try:
        recs, extra, cnt = SR.diagnose(src, got, track)
    except Exception as ex:
        return [dict(sheet=src.name, err=repr(ex))]
    gts = {r["curve"] for r in recs}
    _, _, gtd, wr = SR.curves(src, got)
    ours_of = {r["as"]: r["curve"] for r in recs if "as" in r}          # наша кривая (имя) → кривая эталона, которую она честно ведёт
    for r in recs:
        if r["cat"] == "верно":
            ours_of[r["curve"]] = r["curve"]
    cat_of = {r["curve"]: r["cat"] for r in recs}
    out = []
    for r in recs:
        if r["cat"] != "верно под другим именем":
            continue
        g, w = r["curve"], r["as"]
        g_ours = ours_of.get(g)                                      # что ведёт НАША кривая с именем g
        if w not in gts:
            kind = "наше имя вне эталона" + (", имени g у нас нет" if g_ours is None and g not in extra and cat_of.get(g) == "нет кривой с этим именем" else "")
        elif g_ours == w:
            kind = "обмен парой"
        elif g_ours is not None:
            kind = "цикл ≥ 3"
        elif cat_of.get(g) == "нет кривой с этим именем":
            kind = "цепочка: имени g у нас нет"
        else:
            on = [g2 for g2 in gts if g2 not in (g, w) and SR.HON(*SR.err(wr[g], gtd[g2]))] if g in wr else []
            kind = "цепочка: наша g — дубль чужой кривой эталона" if on else ("цепочка: наша g — мимо" if g in wr else "цепочка: имени g у нас нет")
        out.append(dict(sheet=src.name, g=g, w=w, kind=kind, w_cat=cat_of.get(w)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    import _sample_review as SR
    TRACK = SR.load_tracks()
    R0 = list(csv.DictReader(open(r"F:/nds/output/sample_2026-11-24/pop_curves.tsv", encoding="utf-8"), delimiter="\t"))
    sheets = sorted({r["лист"] for r in R0 if r["причина"] == "верно под другим именем"})
    files = {f.name: f for f in Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx")}
    jobs = [(a.mode, files[s], TRACK.get(s, {})) for s in sheets if s in files]
    print(f"листов {len(jobs)}")
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, jobs, chunksize=2):
            R += r
    (TS / "rename_structure.json").write_text(json.dumps(R, ensure_ascii=False, indent=0), encoding="utf-8")
    errs = [r for r in R if "err" in r]
    R = [r for r in R if "err" not in r]
    print(f"кривых «верно под другим именем» {len(R)} (ошибок листов {len(errs)})")
    for k, v in collections.Counter(r["kind"] for r in R).most_common():
        print(f"  {k:45s} {v:4d}")
    print("что с эталоном w (имя, под которым наша трасса):", dict(collections.Counter(r["w_cat"] for r in R if r["w_cat"]).most_common()))


if __name__ == "__main__":
    main()
