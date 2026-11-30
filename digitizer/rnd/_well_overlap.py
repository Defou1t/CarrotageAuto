r"""§6.391 — разведка осуществимости: уровень масштаба по соседним листам той же скважины на общих глубинах (только эталон).

  _well_overlap.py [--workers 6] [--min-overlap 20] [--out F:/nds/output/taskS/well_overlap.json]

Кривая эталона → значение по строке (цепочка масштабов + сегменты уровня эксперта) и глубина по строке (ось глубин листа).
Пары листов одной скважины (Archive/<скв>/wlg) с тем же первым словом имени кривой и общим интервалом ≥ min-overlap м.
(а) доля кривых «уровень масштаба» (pop 24.11) с такой парой; (б) согласие значений пар на общих глубинах.
"""
import sys, json, argparse, math
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"F:/nds/projects/Archive")
POP = Path(r"F:/nds/output/sample_2026-11-24/pop_curves.tsv")


def load(q):
    from extract_nlgx import extract, NULL
    from _multi_replica_probe import dense
    import decode_levels as DL
    try:
        m = extract(str(q))
    except Exception:
        return []
    da = m.get("depth_axis") or {}
    try:
        ty, by, td, bd = float(da["top_y"]), float(da["bottom_y"]), float(da["top_depth"]), float(da["bottom_depth"])
    except Exception:
        return []
    if by == ty or bd == td:
        return []
    out = []
    for c in m["curves"]:
        if sum(1 for x in c["xs"] if x != NULL) < 50:
            continue
        ch = DL.build_family(m, c)
        if not ch:
            continue
        d = dense(c)
        if len(d) < 50:
            continue
        lv = {}
        for y0, y1, l in c.get("segments") or []:
            for y in range(int(y0), int(y1) + 1):
                lv[y] = int(l)
        ys = np.array(sorted(d), float)
        vals = []
        ok = True
        for y in ys:
            k = lv.get(int(y), 0)
            if k >= len(ch):
                ok = False; break
            s = ch[k]
            xl, xr, vl, vr = float(s["x_left"]), float(s["x_right"]), float(s["v_left"]), float(s["v_right"])
            vals.append(vl + (d[int(y)] - xl) * (vr - vl) / ((xr - xl) or 1.0))
        if not ok:
            continue
        dep = td + (ys - ty) * (bd - td) / (by - ty)
        o = np.argsort(dep)
        s0 = ch[0]
        out.append(dict(sheet=q.name, well=q.parent.parent.name, name=c["name"], tok=c["name"].split()[0],
                        nlev=len(ch), span0=abs(float(s0["v_right"]) - float(s0["v_left"])) or 1.0,
                        dep=dep[o].tolist(), val=np.array(vals)[o].tolist(),
                        lvl_rows=int(sum(1 for y in ys if lv.get(int(y), 0) > 0))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-overlap", type=float, default=20.0)
    ap.add_argument("--out", default=r"F:/nds/output/taskS/well_overlap.json")
    a = ap.parse_args()
    files = [q for wlg in ROOT.glob("*/wlg") for q in wlg.glob("*.nlgx")]
    print(f"листов эталона: {len(files)}", flush=True)
    C = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(load, files, chunksize=8)):
            C.extend(r)
            if (i + 1) % 500 == 0:
                print(f"  прочитано {i + 1}", flush=True)
    print(f"кривых с цепочкой масштабов: {len(C)}", flush=True)
    G = defaultdict(list)
    for i, c in enumerate(C):
        G[(c["well"], c["tok"])].append(i)
    pairs = []          # (i, j, overlap_m, med|log ratio|, med|Δv|/span0, n)
    has_pair = set()
    for (w, t), idx in G.items():
        for ii in range(len(idx)):
            for jj in range(ii + 1, len(idx)):
                A, B = C[idx[ii]], C[idx[jj]]
                if A["sheet"] == B["sheet"]:
                    continue
                da, db = np.array(A["dep"]), np.array(B["dep"])
                lo, hi = max(da[0], db[0]), min(da[-1], db[-1])
                if hi - lo < a.min_overlap:
                    continue
                m = (da >= lo) & (da <= hi)
                x = da[m]
                if len(x) < 30:
                    continue
                # значения B на глубинах A — только где ближайшая точка B не дальше 1 м
                k = np.clip(np.searchsorted(db, x), 1, len(db) - 1)
                near = np.minimum(np.abs(db[k] - x), np.abs(db[k - 1] - x)) <= 1.0
                if near.sum() < 30:
                    continue
                va = np.array(A["val"])[m][near]; vb = np.interp(x[near], db, np.array(B["val"]))
                pos = (va > 0) & (vb > 0)
                lr = float(np.median(np.abs(np.log(va[pos] / vb[pos])))) if pos.sum() >= 30 else float("nan")
                dv = float(np.median(np.abs(va - vb))) / max(A["span0"], B["span0"])
                pairs.append((idx[ii], idx[jj], float(hi - lo), lr, dv, int(near.sum())))
                has_pair.add((A["sheet"], A["name"])); has_pair.add((B["sheet"], B["name"]))
    print(f"пар (скважина, кривая) с общим интервалом ≥ {a.min_overlap:g} м: {len(pairs)}; кривых с парой: {len(has_pair)} из {len(C)}")
    # (б) согласие на парах с цепочкой ≥ 2
    P2 = [p for p in pairs if C[p[0]]["nlev"] >= 2 and C[p[1]]["nlev"] >= 2]
    lr = np.array([p[3] for p in P2 if not math.isnan(p[3])])
    dv = np.array([p[4] for p in P2])
    fb = float(np.mean(lr <= 0.35)) if len(lr) else float("nan")
    print(f"★ (б) пар с цепочкой ≥ 2: {len(P2)}, с положительными значениями: {len(lr)}; медиана |log v1/v2| ≤ 0.35 у {fb:.1%} "
          f"(медиана {np.median(lr) if len(lr) else float('nan'):.3f}); справка |Δv| / шаг шкалы ≤ 0.25 у {np.mean(dv <= 0.25):.1%}")
    # (а) кривые «уровень масштаба» pop 24.11
    lvl = []
    for ln in POP.read_text(encoding="utf-8").splitlines()[1:]:
        f = ln.split("\t")
        if len(f) >= 5 and f[4] == "уровень масштаба":
            lvl.append((f[1], f[2]))
    hit = sum(1 for s in lvl if s in has_pair)
    fa = hit / max(1, len(lvl))
    print(f"★ (а) кривых «уровень масштаба»: {len(lvl)}, с парой на соседнем листе скважины: {hit} ({fa:.1%})")
    ok = fa >= 0.30 and fb >= 0.80
    print(f"★ КРИТЕРИЙ §6.391: (а) {fa:.1%} ≥ 30% {'✓' if fa >= 0.30 else '✗'}; (б) {fb:.1%} ≥ 80% {'✓' if fb >= 0.80 else '✗'} → "
          f"{'СТЕНД' if ok else '⛔'}")
    Path(a.out).write_text(json.dumps(dict(
        pairs=[dict(a=C[p[0]]["sheet"], b=C[p[1]]["sheet"], name_a=C[p[0]]["name"], name_b=C[p[1]]["name"], well=C[p[0]]["well"],
                    overlap_m=p[2], med_logratio=p[3], med_dv_span=p[4], n=p[5], nlev=min(C[p[0]]["nlev"], C[p[1]]["nlev"]))
               for p in pairs],
        level_curves_with_pair=[list(s) for s in lvl if s in has_pair]), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
