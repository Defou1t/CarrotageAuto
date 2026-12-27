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

THR, MINL, REACH = 0.5, 5, 200
FE = OUT / "feats"
NAMES = ["dy", "adx", "touch", "ext_a", "ext_c", "ext_a_long", "ext_c_long", "dslope", "dw", "rw", "dcol", "dlum", "rrough", "ramp", "pa", "pc",
         "la", "lc", "edge_a", "edge_c", "wrap", "rank_a", "rank_c", "na", "k", "bp", "bq", "bd", "bdq", "sdir", "steep"]


def style(t, P, rgb, tail, n=250):
    """стиль куска у конца (tail) или у начала: x, наклоны, ширина, цвет, шероховатость"""
    c = t["c"]; L = len(c); s = slice(max(0, L - n), L) if tail else slice(0, min(L, n))
    cc, yy = c[s], np.arange(t["y0"], t["y1"] + 1)[s]
    e = (lambda m: (np.polyfit(np.arange(m), (c[-m:] if tail else c[:m]), 1)[0] if m > 1 else 0.0))
    ci = np.clip(np.round(cc).astype(int), 0, P.shape[1] - 1); col = np.median(rgb[yy, ci], 0)
    d2 = np.abs(np.diff(cc, 2)) if len(cc) > 2 else np.zeros(1); d1 = np.abs(np.diff(cc)) if len(cc) > 1 else np.zeros(1)
    return dict(x=float(np.median(c[-3:] if tail else c[:3])), s=float(e(min(L, 6))), sl=float(e(min(L, 30))), w=float(np.median(t["w"][s])), col=col,
                rough=float(d2.mean()), amp=float(d1.mean()), p=float(P[yy, ci].mean() / 255))


def vec(T, rgb):
    """ручной отпечаток куска: средний цвет всей ширины линии (3) и его разброс (3), ширина, шероховатость, размах — разом по всем точкам туши"""
    if not T: return np.zeros((0, 9), np.float32)
    n = np.array([len(t["c"]) for t in T]); a, b = np.concatenate([t["a"] for t in T]), np.concatenate([t["b"] for t in T]); y = np.concatenate([np.arange(t["y0"], t["y1"] + 1) for t in T]); w = b - a + 1; e = np.cumsum(w); s = e - w
    X = rgb[np.repeat(y, w), np.repeat(a - s, w) + np.arange(e[-1])].astype(np.float32); cut = np.concatenate([[0], np.cumsum(n)[:-1]]); c0 = s[cut]; N = np.add.reduceat(w, cut)[:, None]
    m = np.add.reduceat(X, c0, axis=0) / N; q = np.add.reduceat(X ** 2, c0, axis=0) / N; r = np.array([[t["w"].mean(), np.log((np.abs(np.diff(t["c"], 2)).mean() if len(t["c"]) > 2 else 0) + .1), np.log((np.abs(np.diff(t["c"])).mean() if len(t["c"]) > 1 else 0) + .1)] for t in T])
    return np.concatenate([m, np.sqrt(np.maximum(q - m ** 2, 0)), r], 1).astype(np.float32)


def core(P, rgb, G, ED, K, y0, x0, a_low=0.0):
    """куски, связи с признаками, метки по эталону (G может быть пуст) — общее для стенда и всех листов"""
    from _rg_core import tracklets, owners
    import cv2
    P5 = cv2.dilate(P, np.ones((5, 5), np.uint8)).astype(np.float32) / 255; g0 = rgb.min(2); sm = cv2.resize(g0, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    pap = cv2.resize(cv2.medianBlur(sm, 21), (g0.shape[1], g0.shape[0])); D5 = cv2.dilate(cv2.subtract(pap, g0), np.ones((3, 3), np.uint8)).astype(np.float32)
    u = np.linspace(0, 1, 32)

    def bridge(ya, xa, yc, xc):
        """след туши вдоль прямого мостика: карта сети и сам скан — среднее и нижние 20%"""
        yy = np.clip(np.round(ya + (yc[:, None] - ya) * u).astype(int), 0, P.shape[0] - 1); xx = np.clip(np.round(xa + (xc[:, None] - xa) * u).astype(int), 0, P.shape[1] - 1)
        p_, d_ = np.sort(P5[yy, xx], 1), np.sort(D5[yy, xx], 1); return p_.mean(1), p_[:, 6], d_.mean(1), d_[:, 6]
    T, arcs = tracklets(P, THR, a_low); keep = [i for i, t in enumerate(T) if len(t["c"]) >= MINL]; new = {i: k for k, i in enumerate(keep)}
    # касания через короткие куски (< MINL) продолжаются насквозь
    nxt = {}
    for i, j in arcs: nxt.setdefault(i, []).append(j)
    touch = set()
    for i in keep:
        st, seen = list(nxt.get(i, [])), set()
        while st:
            j = st.pop()
            if j in seen: continue
            seen.add(j)
            if j in new: touch.add((new[i], new[j]))
            else: st += nxt.get(j, [])
    T = [T[i] for i in keep]; N = len(T); own = owners(T, G, y0, x0)
    E = [style(t, P, rgb, True) for t in T]; B = [style(t, P, rgb, False) for t in T]
    Y0, Y1 = np.array([t["y0"] for t in T]), np.array([t["y1"] for t in T]); XS = np.array([b["x"] for b in B]); L = Y1 - Y0 + 1
    order = np.argsort(Y0); ys = Y0[order]; F, IJ = [], []
    ed = lambda x: float(np.abs(ED - x).min())
    for i in range(N):
        e = E[i]; lo, hi = np.searchsorted(ys, Y1[i] - 8), np.searchsorted(ys, Y1[i] + REACH, "right"); C = order[lo:hi]
        C = C[(Y1[C] > Y1[i] + 2) & (Y0[C] > Y0[i])]; tc = np.array([(i, int(j)) in touch for j in C], bool)
        if not len(C): continue
        dy = Y0[C] - Y1[i]; dyp = np.maximum(dy, 0); dx = XS[C] - e["x"]; cl = lambda s: np.clip(s, -40, 40)
        bs, bl = np.array([B[j]["s"] for j in C]), np.array([B[j]["sl"] for j in C])
        ea, ec, eal, ecl = np.abs(dx - cl(e["s"]) * dyp), np.abs(dx - cl(bs) * dyp), np.abs(dx - cl(e["sl"]) * dyp), np.abs(dx - cl(bl) * dyp)
        geo = np.minimum.reduce([ea, ec, eal, ecl, np.abs(dx)]) + .15 * np.abs(dy); g = np.where(tc, geo * .3, geo)
        w = (np.abs(dx) > 100) & (np.abs(dy) <= 60) & ((np.array([ed(XS[j]) for j in C]) < 30) | (ed(e["x"]) < 30))
        sel = set(np.argsort(g)[:8][np.sort(g)[:8] < 80].tolist()) | set(np.flatnonzero(tc).tolist())
        wi = np.flatnonzero(w); sel |= set(wi[np.argsort(np.abs(dy[wi]))[:4]].tolist())
        bp, bq, bd, bdq = bridge(Y1[i], e["x"], Y0[C], XS[C]); sd = np.sign(dx) * np.sign(e["s"]) + np.sign(dx) * np.sign(bs)
        sp = np.abs(dy) / 60 + np.abs(dx) / 400 - 3 * bp - .5 * sd; fl = np.flatnonzero((np.abs(dx) > 30) & (np.abs(dx) < 1500)); sel |= set(fl[np.argsort(sp[fl])[:8]].tolist())
        for r, q in enumerate(sorted(sel, key=lambda q: g[q])):
            j = int(C[q]); b = B[j]
            IJ.append((i, j)); F.append([dy[q], abs(dx[q]), tc[q], ea[q], ec[q], eal[q], ecl[q], abs(e["s"] - b["s"]), abs(e["w"] - b["w"]),
                np.log((e["w"] + 1) / (b["w"] + 1)), np.abs(e["col"] - b["col"]).max(), abs(e["col"].mean() - b["col"].mean()), abs(np.log((e["rough"] + .1) / (b["rough"] + .1))),
                abs(np.log((e["amp"] + .1) / (b["amp"] + .1))), e["p"], b["p"], min(L[i], 500), min(L[j], 500), min(ed(e["x"]), 200), min(ed(b["x"]), 200), w[q], r, 0, len(sel), K, bp[q], bq[q], bd[q], bdq[q], sd[q], abs(dx[q]) / max(1.0, abs(dy[q]))])
    IJ = np.array(IJ, int).reshape(-1, 2); F = np.array(F, float).reshape(-1, len(NAMES))
    # ранг среди предшественников куска j
    if len(IJ):
        g2 = np.minimum.reduce([F[:, 3], F[:, 4], F[:, 1]]) + .15 * np.abs(F[:, 0])
        for j in np.unique(IJ[:, 1]):
            q = np.flatnonzero(IJ[:, 1] == j); F[q[np.argsort(g2[q])], 22] = np.arange(len(q))
    # метка: j — ближайший следующий кусок той же кривой эталона
    lab = np.zeros(len(IJ), bool); by = {}
    for i in range(N):
        for g in own[i]: by.setdefault(g, []).append(i)
    first = {}
    for g, v in by.items():
        for i in v:
            nx = [j for j in v if Y0[j] > Y0[i] and Y1[j] > Y1[i] + 2 and Y0[j] >= Y1[i] - 8]
            if nx: m = min(Y0[j] for j in nx); first[(i, g)] = {j for j in nx if Y0[j] <= m + 3}
    for q, (i, j) in enumerate(IJ):
        lab[q] = any(j in first.get((i, g), ()) for g in own[i] & own[j])
    return dict(k=K, y0=y0, x0=x0, H=P.shape[0], T=T, E=E, B=B, own=own, IJ=IJ, F=F, lab=lab, ED=ED, V=vec(T, rgb), first=first)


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
    G = {c["name"]: dense(c) for c in mt["curves"] if c["name"] in names}; rec = core(P, rgb, G, edges(mt, names, P.shape[1], x0), int(z["k"]), y0, x0, a_low); first = rec.pop("first"); rec.update(sheet=nm, track=tr, well=n.parent.parent.name)
    T, IJ, lab, N = rec["T"], rec["IJ"], rec["lab"], len(rec["T"])
    fd = OUT / fdir; fd.mkdir(parents=True, exist_ok=True); pickle.dump(rec, open(fd / (Path(path).stem + ".pkl"), "wb"), protocol=4)
    tru = sum(1 for (i, g) in first); hit = sum(1 for (i, g), s in first.items() if any(int(j) in s for j in IJ[IJ[:, 0] == i, 1])) if len(IJ) else 0
    return Path(path).stem, N, len(IJ), int(lab.sum()), tru, hit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["feats"]); ap.add_argument("--low", type=float, default=0.0); ap.add_argument("--dir", default="feats"); a = ap.parse_args(); t0 = time.time()
    fs = sorted((str(f) for f in MAPS.glob("*.npz") if ".tmp" not in f.name), key=lambda f: -Path(f).stat().st_size)
    with Pool(8) as p: R = list(p.imap_unordered(build, [(f, a.low, a.dir) for f in fs]))
    N, M, L, tr, hi = (sum(r[k] for r in R) for k in (1, 2, 3, 4, 5))
    print(f"карт {len(R)}, кусков {N}, связей {M}, верных связей {L}; переходов эталона {tr}, верный есть среди связей у {hi / max(tr, 1):.1%}; {time.time() - t0:.0f} с")
