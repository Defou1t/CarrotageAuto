r"""§6.407 — обрез по высоте: строки кривых эталона вне общего размаха НАШЕЙ выдачи листа (все наши кривые кончаются раньше / начинаются
позже), по всем листам дампа NSE28 с поправками; чего стоит в именных (кривая честна по медиане, но покрытие < 0.9 из-за обреза).

  _span_cut_probe.py [--mode NSE28]
"""
import sys, json, argparse, pickle, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")


def job(args):
    mode, src = args
    import _sample_review as SR
    od = TS / "rp_lvl" / mode / SR.sheet_dir(src.name)
    got = next(iter(sorted(od.glob("*_auto.nlgx"))), None) if od.is_dir() else None
    if got is None:
        return None
    try:
        mt, mw, gts, wr = SR.curves(src, got)
    except Exception:
        return None
    if not wr or not gts:
        return None
    oy0 = min(min(v) for v in wr.values() if v); oy1 = max(max(v) for v in wr.values() if v)
    fr = (mw.get("depth_axis") or {})
    out = dict(sheet=src.name, oy0=oy0, oy1=oy1, ftop=fr.get("top_y"), fbot=fr.get("bottom_y"), curves=[])
    for n, g in gts.items():
        if not g:
            continue
        lost_top = sum(1 for y in g if y < oy0); lost_bot = sum(1 for y in g if y > oy1)
        rec = dict(name=n, rows=len(g), gy0=min(g), gy1=max(g), lt=lost_top, lb=lost_bot)
        if n in wr:
            SR._TREES.clear()
            d, c = SR.err(wr[n], g)
            rec.update(d=d, c=c)
        out["curves"].append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dump = pickle.load(open(TS / f"rp_lvl_NS_{a.mode}_tf.pkl", "rb"))[a.mode]
    files = {f.name: f for f in Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx")}
    jobs = [(a.mode, files[s]) for s in sorted(dump) if s in files]
    print(f"листов {len(jobs)}")
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=4)):
            if r:
                R.append(r)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}", flush=True)
    (TS / "span_cut.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    C = [c for r in R for c in r["curves"]]
    rows = sum(c["rows"] for c in C); lt = sum(c["lt"] for c in C); lb = sum(c["lb"] for c in C)
    print(f"листов {len(R)}, кривых эталона {len(C)}, строк {rows}: вне размаха выдачи сверху {lt / rows:.2%}, снизу {lb / rows:.2%}")
    cut = [r for r in R if any((c["lt"] + c["lb"]) > 0.1 * c["rows"] for c in r["curves"])]
    print(f"листов, где хоть одна кривая теряет > 10% строк на обрезе: {len(cut)}")
    hon_med = [c for c in C if c.get("d") is not None and c["d"] <= 3 and c["c"] < 0.9]
    blame = [c for c in hon_med if (c["c"] + (c["lt"] + c["lb"]) / c["rows"]) >= 0.9]
    print(f"медиана ≤ 3, покрытие < 0.9 (пиксели, без уровней): {len(hon_med)}; из них обрез добирает до 0.9: {len(blame)}")
    # где кончается выдача относительно рамки
    gap_top = [r["oy0"] - min(c["gy0"] for c in r["curves"]) for r in cut]
    gap_bot = [max(c["gy1"] for c in r["curves"]) - r["oy1"] for r in cut]
    print(f"на листах с обрезом: сверху теряется > 500 строк — {sum(g > 500 for g in gap_top)}, снизу — {sum(g > 500 for g in gap_bot)}")


if __name__ == "__main__":
    main()
