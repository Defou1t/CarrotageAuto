r"""_track_mismatch_probe.py — §6.408: «не та линия» / «на другой кривой эталона» — сколько из них наша кривая ВНЕ трека эталона
(раскладка по трекам), а сколько внутри трека (выбор линии). Трек эталона — x-диапазон его шкалы (curve_desc → scale_axes).

Вход: `pop_curves.tsv` (разложение NSE28 с поправками), выдача вне фолда `taskS/rp_lvl/NSE28`, эталон архива (+ truth_fixes).
Для кривой g: доля строк нашей трассы того же имени с x вне [x_left − 5%, x_right + 5%] шкалы g у эталона («вне трека»).
Классы: внутри (≤ 10% строк вне), вне (≥ 70%), частично. И для «на другой кривой эталона» — та кривая g2 в том же треке или нет.
Пишет `taskS/track_mismatch.json`, `taskS/_track_mismatch.log`.
"""
import sys, json
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
for _p in (r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"):
    sys.path.insert(0, _p)
from pathlib import Path
from collections import Counter
import numpy as np
from extract_nlgx import extract, NULL
import _truth_fixes as _TF
from _multi_replica_probe import dense

TS = Path(r"F:/nds/output/taskS")
ARCH = Path(r"F:/nds/projects/Archive")
OOF = TS / "rp_lvl" / "NSE28"
POP = Path(r"F:/nds/output/sample_2026-12-16/pop_curves.tsv")


def sheet_dir(nm):
    import hashlib
    st = Path(nm).stem
    return f"{st[:40]}_{hashlib.md5(st.encode('utf-8')).hexdigest()[:8]}"


def axis_range(m, name):
    ax = {a["idx"]: a for a in m["scale_axes"]}
    for d in m.get("curve_desc", []):
        if d["name"] == name and d["axis_idx"] in ax:
            a = ax[d["axis_idx"]]
            lo, hi = sorted((a["x_left"], a["x_right"]))
            return lo, hi
    return None


def main():
    rows = [l.rstrip("\n").split("\t") for l in POP.read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
    want = [r for r in rows if r[4] in ("не та линия", "на другой кривой эталона")]
    SRC = {q.name: q for q in ARCH.glob("*/wlg/*.nlgx")}
    by = {}
    for r in want:
        by.setdefault(r[1], []).append(r)
    agg = {k: Counter() for k in ("поле+вне", "сорт A")}
    out = []
    for i, (nm, RR) in enumerate(sorted(by.items())):
        got = next(iter(sorted((OOF / sheet_dir(nm)).glob("*_auto.nlgx"))), None)
        if got is None or nm not in SRC:
            continue
        mt = extract(str(SRC[nm])); _TF.apply(mt, SRC[nm]); mw = extract(str(got))
        W = {c["name"]: dense(c) for c in mw["curves"]}
        G = {c["name"]: dense(c) for c in mt["curves"]}
        for r in RR:
            g = r[2]; part = "сорт A" if r[0] == "сорт A" else "поле+вне"
            rg = axis_range(mt, g)
            if rg is None or g not in W or not W[g]:
                agg[part]["нет шкалы / трассы"] += 1; continue
            lo, hi = rg; pad = 0.05 * (hi - lo)
            xs = np.array([x for x in W[g].values()], float)
            fo = float(np.mean((xs < lo - pad) | (xs > hi + pad)))
            cls = "внутри" if fo <= 0.10 else ("вне" if fo >= 0.70 else "частично")
            # где лежит эталон g2 ближайший к нашей трассе (для «на другой»): та же ли шкала по x
            same = None
            if r[4] == "на другой кривой эталона":
                best, bd = None, 1e18
                for g2, gt2 in G.items():
                    if g2 == g or not gt2:
                        continue
                    com = [y for y in W[g] if y in gt2]
                    if len(com) < 20:
                        continue
                    d = float(np.median([abs(W[g][y] - gt2[y]) for y in com]))
                    if d < bd:
                        bd, best = d, g2
                r2 = axis_range(mt, best) if best else None
                if r2:
                    same = not (r2[1] < lo or r2[0] > hi)
            agg[part][f"{r[4]}: {cls}"] += 1
            if same is not None:
                agg[part][f"{r[4]}: сосед {'в том же треке' if same else 'в другом треке'}"] += 1
            out.append({"part": r[0], "sheet": nm, "curve": g, "cat": r[4], "frac_out": round(fo, 3), "cls": cls, "same_track": same})
        if (i + 1) % 200 == 0:
            print(f"  {i + 1} листов")
    (TS / "track_mismatch.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    L = []
    for part, c in agg.items():
        L.append(f"## {part}")
        L += [f"  {k:52s} {v:5d}" for k, v in sorted(c.items())]
    tot = sum(v for k, v in agg["поле+вне"].items() if k.endswith(("внутри", "вне", "частично")))
    vne = sum(v for k, v in agg["поле+вне"].items() if k.endswith(": вне"))
    L.append(f"★ поле+вне: вне трека {vne} из {tot} ({vne / max(tot, 1):.1%})")
    (TS / "_track_mismatch.log").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
