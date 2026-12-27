r"""_rg_link.py — §6.411 ШАГ 2: сшивка кусков. Связи «кусок i → кусок j» с признаками, модель связи (вне скважины), K путей трека сразу
(поток минимальной стоимости), затем разбор общих кусков (кто куда после слияния).

  _rg_link.py feats            → taskS/rungraph/feats/<карта>.pkl (куски, связи, признаки, метки по эталону)
  _rg_link.py solve [--lam 30] → честные пути у слотов без кандидата / с кандидатом
"""
import sys, argparse, json, pickle, time
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                                  # иначе каждый процесс резервирует 1.6 ГБ под 32 потока
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from pathlib import Path
import numpy as np
from multiprocessing import Pool
from _rungraph import MAPS, OUT, sheets_of, sheet_dir, slots_of, TS

FE = OUT / "feats"


from auto.joint_trace import links, style, vec                                          # один код для стенда и прода


def truth_runs(T, G, y0, x0, tol=4.0, need=8):
    """ход каждой кривой эталона по кускам: {кривая: [[кусок, первая строка, последняя]]} — ближайший кусок в строке, касания < need строк не в счёт"""
    at = {}
    for i, p in enumerate(T):
        for k, x in enumerate(p["c"]): at.setdefault(p["y0"] + k, []).append((float(x), i))
    out = {}
    for s, g in G.items():
        q = []
        for y in sorted(g):
            h = at.get(y - y0)
            if not h: continue
            d, i = min((abs(x - (g[y] - x0)), i) for x, i in h)
            if d > tol: continue
            if q and q[-1][0] == i: q[-1][2] = y - y0
            else: q.append([i, y - y0, y - y0])
        out[s] = [v for v in q if v[2] - v[1] >= need]
    return out


def over_labels(T, G, y0, x0):
    """{(кусок i, кривая): {куски j}} — эталон перешёл с i на j, который уже шёл, когда i кончался"""
    Y0, Y1 = np.array([t["y0"] for t in T], int), np.array([t["y1"] for t in T], int); over = {}
    for g, q in truth_runs(T, G, y0, x0).items():
        for a, b in zip(q, q[1:]):
            i, j = a[0], b[0]
            if i != j and Y0[j] < Y1[i] - 8 and Y1[j] > Y1[i] + 8: over.setdefault((i, g), set()).add(j)
    return over


def core(P, rgb, G, ED, K, y0, x0, a_low=0.0):
    """куски, связи с признаками (`auto.joint_trace.links`), метки по эталону (G может быть пуст) — общее для стенда и всех листов"""
    from _rg_core import owners
    r = links(P, rgb, ED, K); T, IJ = r["T"], r["IJ"]; N = len(T); own = owners(T, G, y0, x0); Y0, Y1 = np.array([t["y0"] for t in T], int), np.array([t["y1"] for t in T], int)
    # метка: j — ближайший следующий кусок той же кривой эталона; внахлёст — эталон сам перешёл с i на j
    lab = np.zeros(len(IJ), bool); by = {}
    for i in range(N):
        for g in own[i]: by.setdefault(g, []).append(i)
    first = {}
    for g, v in by.items():
        for i in v:
            nx = [j for j in v if Y0[j] > Y0[i] and Y1[j] > Y1[i] + 2 and Y0[j] >= Y1[i] - 8]
            if nx: m = min(Y0[j] for j in nx); first[(i, g)] = {j for j in nx if Y0[j] <= m + 3}
    over = over_labels(T, G, y0, x0); ovs = {(i, j) for (i, g), s in over.items() for j in s}
    for q, (i, j) in enumerate(IJ):
        lab[q] = (i, j) in ovs if Y0[j] < Y1[i] - 8 else any(j in first.get((i, g), ()) for g in own[i] & own[j])
    return dict(r, y0=y0, x0=x0, own=own, lab=lab, ED=ED, first=first, over=over)


def edges(mt, names, W, x0):
    """края шкал слотов трека (координаты карты): там бывает перенос линии"""
    from decode_levels import build_family
    return np.array(sorted({float(v) - x0 for c in mt["curves"] if c["name"] in names for a in build_family(mt, c) for v in (a["x_left"], a["x_right"]) if v is not None} or {24.0, W - 24.0}))


def build(job):
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    path, a_low, fdir = job
    z = np.load(path); P, rgb = z["P"], z["rgb"]; y0, x0, tr = int(z["y0"]), int(z["x0"]), int(z["track"]); nm = str(z["sheet"])
    n = next(q for q in sheets_of(str(TS / "segpath_sheets60.txt")) if q.name == nm); mt = extract(str(n)); S = slots_of(nm); names = {k for k, s in S.items() if s[1] == tr}
    G = {c["name"]: dense(c) for c in mt["curves"] if c["name"] in names}; rec = core(P, rgb, G, edges(mt, names, P.shape[1], x0), int(z["k"]), y0, x0, a_low); first, over = rec.pop("first"), rec.pop("over"); rec.update(sheet=nm, track=tr, well=n.parent.parent.name)
    T, IJ, lab, N = rec["T"], rec["IJ"], rec["lab"], len(rec["T"])
    fd = OUT / fdir; fd.mkdir(parents=True, exist_ok=True); pickle.dump(rec, open(fd / (Path(path).stem + ".pkl"), "wb"), protocol=4)
    tru = sum(1 for (i, g) in first); hit = sum(1 for (i, g), s in first.items() if any(int(j) in s for j in IJ[IJ[:, 0] == i, 1])) if len(IJ) else 0
    S_ = {(int(i), int(j)) for i, j in IJ}; return Path(path).stem, N, len(IJ), int(lab.sum()), tru, hit, sum(len(s) for s in over.values()), sum((i, j) in S_ for (i, g), s in over.items() for j in s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["feats"]); ap.add_argument("--low", type=float, default=0.0); ap.add_argument("--dir", default="feats"); a = ap.parse_args(); t0 = time.time()
    fs = sorted((str(f) for f in MAPS.glob("*.npz") if ".tmp" not in f.name), key=lambda f: -Path(f).stat().st_size)
    with Pool(8) as p: R = list(p.imap_unordered(build, [(f, a.low, a.dir) for f in fs]))
    N, M, L, tr, hi, ov, oh = (sum(r[k] for r in R) for k in (1, 2, 3, 4, 5, 6, 7))
    print(f"карт {len(R)}, кусков {N}, связей {M}, верных связей {L}; переходов эталона {tr}, верный есть среди связей у {hi / max(tr, 1):.1%}; внахлёст {ov}, связь есть у {oh / max(ov, 1):.1%}; {time.time() - t0:.0f} с")
