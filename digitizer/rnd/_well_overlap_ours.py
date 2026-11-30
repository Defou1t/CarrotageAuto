r"""§6.392 — разведка: различает ли НАША выдача соседнего листа скважины верный уровень масштаба от неверного.

  _well_overlap_ours.py [--mode NSE28] [--workers 6] [--min-overlap 20]

Для кривой листа S (выдача режима) — значения по строкам x выдачи в трёх вариантах уровней (цепочка масштабов ЭТАЛОНА):
наши сегменты / сегменты эталона / всё на уровне 0. Сосед — наша выдача (наши сегменты) другого листа той же скважины с тем же первым
словом имени и общим интервалом ≥ min-overlap м. Близость — медиана |log v/v_соседа| по общим глубинам, по соседям — медиана.
"""
import sys, argparse, hashlib, math
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"F:/nds/projects/Archive")
RP = Path(r"F:/nds/output/taskS/rp_lvl")
POP = Path(r"F:/nds/output/sample_2026-11-24/pop_curves.tsv")


def lvmap(c):
    out = {}
    for y0, y1, l in c.get("segments") or []:
        for y in range(int(y0), int(y1) + 1):
            out[y] = int(l)
    return out


def vals(ys, xd, lv, ch):
    v = np.full(len(ys), np.nan)
    for i, y in enumerate(ys):
        k = lv.get(int(y), 0)
        if k >= len(ch):
            continue
        s = ch[k]
        xl, xr, vl, vr = float(s["x_left"]), float(s["x_right"]), float(s["v_left"]), float(s["v_right"])
        v[i] = vl + (xd[int(y)] - xl) * (vr - vl) / ((xr - xl) or 1.0)
    return v


def load(job):
    src, got = job
    from extract_nlgx import extract, NULL
    from _multi_replica_probe import dense
    import decode_levels as DL
    try:
        mt = extract(str(src)); mw = extract(str(got))
    except Exception:
        return []
    da = mt.get("depth_axis") or {}
    try:
        ty, by, td, bd = float(da["top_y"]), float(da["bottom_y"]), float(da["top_depth"]), float(da["bottom_depth"])
    except Exception:
        return []
    if by == ty or bd == td:
        return []
    T = {c["name"]: c for c in mt["curves"]}
    out = []
    for c in mw["curves"]:
        t = T.get(c["name"])
        if t is None or sum(1 for x in c["xs"] if x != NULL) < 50:
            continue
        ch = DL.build_family(mt, t)
        if not ch:
            continue
        xd = dense(c)
        if len(xd) < 50:
            continue
        ys = np.array(sorted(xd), float)
        lt = lvmap(t)
        dep = td + (ys - ty) * (bd - td) / (by - ty)
        o = np.argsort(dep)
        out.append(dict(sheet=src.name, well=src.parent.parent.name, name=c["name"], tok=c["name"].split()[0], nlev=len(ch),
                        dep=dep[o], v_our=vals(ys, xd, lvmap(c), ch)[o], v_tru=vals(ys, xd, lt, ch)[o],
                        v_zero=vals(ys, xd, {}, ch)[o],
                        tru_lvl_rows=int(sum(1 for y in ys if lt.get(int(y), 0) > 0))))
    return out


def close(A_dep, A_v, B_dep, B_v, mino):
    lo, hi = max(A_dep[0], B_dep[0]), min(A_dep[-1], B_dep[-1])
    if hi - lo < mino:
        return None
    m = (A_dep >= lo) & (A_dep <= hi)
    x = A_dep[m]
    if len(x) < 30:
        return None
    k = np.clip(np.searchsorted(B_dep, x), 1, len(B_dep) - 1)
    near = np.minimum(np.abs(B_dep[k] - x), np.abs(B_dep[k - 1] - x)) <= 1.0
    va = A_v[m]; vb = np.interp(x, B_dep, B_v)
    ok = near & (va > 0) & (vb > 0) & np.isfinite(va) & np.isfinite(vb)
    if ok.sum() < 30:
        return None
    return float(np.median(np.abs(np.log(va[ok] / vb[ok]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-overlap", type=float, default=20.0)
    a = ap.parse_args()
    jobs = []
    for wlg in ROOT.glob("*/wlg"):
        for q in wlg.glob("*.nlgx"):
            d = RP / a.mode / f"{q.stem[:40]}_{hashlib.md5(q.stem.encode('utf-8')).hexdigest()[:8]}"
            got = next(iter(sorted(d.glob("*_auto.nlgx"))), None) if d.is_dir() else None
            if got is not None:
                jobs.append((q, got))
    print(f"листов с выдачей {a.mode}: {len(jobs)}", flush=True)
    C = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(load, jobs, chunksize=8)):
            C.extend(r)
            if (i + 1) % 500 == 0:
                print(f"  прочитано {i + 1}", flush=True)
    print(f"кривых выдачи с цепочкой эталона: {len(C)}", flush=True)
    G = defaultdict(list)
    for i, c in enumerate(C):
        G[(c["well"], c["tok"])].append(i)
    reason = {}
    for ln in POP.read_text(encoding="utf-8").splitlines()[1:]:
        f = ln.split("\t")
        if len(f) >= 5:
            reason[(f[1], f[2])] = f[4]
    res = defaultdict(list)       # группа → [(вариант-победитель?)]
    for i, A in enumerate(C):
        r = reason.get((A["sheet"], A["name"]))
        if r == "уровень масштаба":
            grp, alt, ref = "уровень", "v_tru", "v_our"            # (1): эталонные уровни ближе нашего?
        elif r == "верно" and A["tru_lvl_rows"] > 0:
            grp, alt, ref = "верно", "v_our", "v_zero"             # (2): наш (= эталону) ближе «всё на 0»?
        else:
            continue
        sa, sb = [], []
        for j in G[(A["well"], A["tok"])]:
            B = C[j]
            if B["sheet"] == A["sheet"]:
                continue
            x = close(A["dep"], A[alt], B["dep"], B["v_our"], a.min_overlap)
            y = close(A["dep"], A[ref], B["dep"], B["v_our"], a.min_overlap)
            if x is None or y is None:
                continue
            sa.append(x); sb.append(y)
        if sa:
            res[grp].append((float(np.median(sa)), float(np.median(sb))))
    out = {}
    for grp in ("уровень", "верно"):
        L = res[grp]
        n = len(L); w = sum(1 for x, y in L if x < y); tie = sum(1 for x, y in L if x == y)
        f = w / max(1, n - tie)
        out[grp] = f
        tot = sum(1 for k, v in reason.items() if v == ("уровень масштаба" if grp == "уровень" else "верно"))
        print(f"★ {grp}: кривых с соседом {n} (из {tot} в pop), выигрывает {'вариант эталона' if grp == 'уровень' else 'наш вариант'} "
              f"у {w} ({f:.1%}), ничьих {tie}; медианы {np.median([x for x, _ in L]) if L else float('nan'):.3f} против "
              f"{np.median([y for _, y in L]) if L else float('nan'):.3f}")
    ok = out.get("уровень", 0) >= 0.70 and out.get("верно", 0) >= 0.70
    print(f"★ КРИТЕРИЙ §6.392: (1) {out.get('уровень', 0):.1%} ≥ 70%, (2) {out.get('верно', 0):.1%} ≥ 70% → {'ПРИЗНАК' if ok else '⛔'}")


if __name__ == "__main__":
    main()
