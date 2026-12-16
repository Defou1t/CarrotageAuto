r"""§6.407 — где сработает ручка `line_span_frame`: по линиям и рамке из кэшей трасс (tcache, tcache_out) — доля высоты рамки, не покрытая
общим размахом линий трека сверху / снизу; сверка с обрезом выдачи против эталона (`span_cut.json`).

  _span_trigger.py [--thr 0.05]   → taskS/span_trigger.json, лист(ы) срабатывания — taskS/span_trigger_<thr>.txt
"""
import sys, json, argparse, pickle
from pathlib import Path

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.05)
    a = ap.parse_args()
    cut = {r["sheet"]: r for r in json.loads((TS / "span_cut.json").read_text(encoding="utf-8"))}
    cutset = {s for s, r in cut.items() if any((c["lt"] + c["lb"]) > 0.1 * c["rows"] for c in r["curves"])}
    out = TS / "span_trigger.json"
    R = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for d in ("tcache", "tcache_out"):
        for f in sorted((TS / d).glob("*.pkl")):
            if f.stem in R:
                continue
            try:
                c = pickle.load(open(f, "rb"))
            except Exception:
                continue
            fr = c["frame"]; fh = max(1, fr.bottom_y - fr.top_y)
            tr = {}
            LL = list(c.get("lines") or []) + [L for k in ("traces", "alt") for L, _ in (c.get(k) or [])]   # в tcache поля линий нет — ключи трасс
            for L in LL:
                t = tr.setdefault(L.track_index, [L.y0, L.y1]); t[0] = min(t[0], L.y0); t[1] = max(t[1], L.y1)
            name = Path(str(c.get("frame_nlgx", ""))).name
            R[f.stem] = dict(sheet=name, top=fr.top_y, bot=fr.bottom_y,
                             tracks={str(k): [(v[0] - fr.top_y) / fh, (fr.bottom_y - v[1]) / fh] for k, v in tr.items()})
        out.write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    trig = {r["sheet"] for r in R.values() if any(max(g) > a.thr for g in r["tracks"].values())}
    print(f"листов в кэшах {len(R)}; срабатывает (зазор > {a.thr:.0%} высоты рамки хоть у одного трека): {len(trig)}")
    print(f"листов с обрезом выдачи (> 10% строк кривой): {len(cutset)}; из них ловит ручка: {len(cutset & trig)}")
    for thr in (0.02, 0.05, 0.1, 0.2):
        t2 = {r["sheet"] for r in R.values() if any(max(g) > thr for g in r["tracks"].values())}
        print(f"  порог {thr:.0%}: срабатывает {len(t2)}, ловит обрезанных {len(cutset & t2)}")
    (TS / f"span_trigger_{a.thr}.txt").write_text("\n".join(sorted(trig)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
