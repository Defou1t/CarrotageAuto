r"""joint_trace.py — СОВМЕСТНОЕ ВЕДЕНИЕ K ЛИНИЙ ТРЕКА ПО КУСКАМ ТУШИ (27.12, §6.411).

Прежние пути брались жадно по одному (Витерби по строкам): занятые пики исключались, и следующая линия прыгала на чужую. Здесь трек решается
целиком: карта сети туши (`ink_seg`) → отрезки туши в строках → куски от слияния до разделения (`tracklets`); связи «кусок → кусок» с вероятностью
(`links`, градиентный бустинг); K путей сразу — поток минимальной стоимости (`flow`), K = число слотов трека; на слияниях линию узнают ПО ВИДУ —
один «отпечаток» на линию сверху донизу (`identify`: 9 ручных чисел + 64 числа своей сети `Net`); затем каждая линия перепроводится по одной
(`reroute`). Прыжок без туши невозможен по построению. С `swap` (§6.412) пары линий ещё и меняются хвостами (`exchange`).

`candidates()` отдаёт пути как (Line, {строка: x}) — новые кандидаты выбора трассы (`traces.extra`, последними; уверенность — в `Line.joint`).
Веса — один файл на фолд: {net, kind, link: (модель связи, веса метрики, модель местного перехода), opt}; torch и sklearn грузятся лениво.
⚠ Стенд (`digitizer/rnd/_rg_*.py`) считает этими же функциями; менять — вместе с пересчётом путей.
"""
import copy
import heapq
import json
import pickle
from itertools import permutations
from pathlib import Path
import numpy as np

SPUR, MINL, REACH, THR, BIN, PAD = 4, 5, 200, 0.5, 25, 24
OPT = dict(lam=5.0, restart=60.0, eta=4.0, sweeps=3, swap=0,                                # swap — раундов обмена хвостами (§6.412); 0 — нет
           gate=None, pass2=0,                                                              # «чужая тушь» (§6.413): (d0, d1, g) — награда за тушь падает с 1 до g при расстоянии куска до вида линии d0…d1; pass2 — повторов потока с этой наградой
           sets=((0, 1, 15.0), (1, 1, 4.0), (0, 0, 4.0)))                                   # решения: (лишних путей сверх K, связи внахлёст разрешены, T отпечатка: меньше — больше доверия)
NF = 35                                                                                    # признаков у связи (до разностей отпечатков)
_CK = {}


# ---------------------------------------------------------------- куски
def mask_of(P, thr=THR):
    import cv2
    M = (cv2.GaussianBlur(P, (3, 3), 0) >= int(round(thr * 255))).astype(np.uint8)
    return cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def runs(M):
    D = np.diff(np.pad(M, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    ys, xa = np.nonzero(D == 1); xb = np.nonzero(D == -1)[1] - 1; ok = (xb - xa) >= 1
    return ys[ok].astype(np.int64), xa[ok].astype(np.int64), xb[ok].astype(np.int64)


def _links(ys, xa, xb, H):
    """пары (i, j): отрезки соседних строк, перекрывающиеся с учётом диагонали"""
    st = np.searchsorted(ys, np.arange(H + 1)).tolist(); A, B = xa.tolist(), xb.tolist(); I, J = [], []
    for r in range(H - 1):
        i, i1, j, j1 = st[r], st[r + 1], st[r + 1], st[r + 2]
        while i < i1 and j < j1:
            if A[j] <= B[i] + 1 and B[j] >= A[i] - 1:
                I.append(i); J.append(j)
            if B[i] < B[j]:
                i += 1
            else:
                j += 1
    return np.array(I, np.int64), np.array(J, np.int64)


def tracklets(P, thr=THR):
    """→ (T, arcs): T — dict(y0, y1, c, w, a, b) в координатах карты, arcs — [(i, j)]: i кончается, j начинается сразу под ним.
    Шпоры ≤ SPUR строк без продолжения (рваный край линии) выброшены, мелкие дырки в туши закрыты."""
    H = P.shape[0]; ys, xa, xb = runs(mask_of(P, thr)); ti = tj = np.zeros(0, int); n = 0
    for it in range(3):
        n = len(ys); I, J = _links(ys, xa, xb, H); ns, npd = np.bincount(I, minlength=n), np.bincount(J, minlength=n)
        ok = (ns[I] == 1) & (npd[J] == 1); nxt = np.full(n, -1); nxt[I[ok]] = J[ok]; head = np.ones(n, bool); head[J[ok]] = False
        tid = np.full(n, -1); hs = np.flatnonzero(head)
        for t, h in enumerate(hs.tolist()):
            k = h
            while k >= 0:
                tid[k] = t; k = nxt[k]
        ln = np.bincount(tid, minlength=len(hs)); io = np.zeros(len(hs), int); oo = np.zeros(len(hs), int)
        ti, tj = tid[I[~ok]], tid[J[~ok]]; np.add.at(oo, ti, 1); np.add.at(io, tj, 1)
        spur = (ln <= SPUR) & ((io == 0) | (oo == 0))
        if it == 2 or not spur.any():
            break
        keep = ~spur[tid]; ys, xa, xb = ys[keep], xa[keep], xb[keep]
    if not n:
        return [], []
    order = np.lexsort((ys, tid)); cut = np.flatnonzero(np.diff(tid[order])) + 1
    T = [dict(y0=int(ys[g[0]]), y1=int(ys[g[-1]]), a=xa[g], b=xb[g], c=(xa[g] + xb[g]) / 2.0, w=(xb[g] - xa[g] + 1)) for g in np.split(order, cut)]
    return T, sorted({(int(p), int(q)) for p, q in zip(ti, tj)})


# ---------------------------------------------------------------- вид куска и связи
def style(t, P, rgb, tail, n=250):
    """стиль куска у конца (tail) или у начала: x, наклоны, ширина, цвет, шероховатость"""
    c = t["c"]; L = len(c); s = slice(max(0, L - n), L) if tail else slice(0, min(L, n)); cc, yy = c[s], np.arange(t["y0"], t["y1"] + 1)[s]
    e = (lambda m: (np.polyfit(np.arange(m), (c[-m:] if tail else c[:m]), 1)[0] if m > 1 else 0.0))
    ci = np.clip(np.round(cc).astype(int), 0, P.shape[1] - 1); col = np.median(rgb[yy, ci], 0)
    d2 = np.abs(np.diff(cc, 2)) if len(cc) > 2 else np.zeros(1); d1 = np.abs(np.diff(cc)) if len(cc) > 1 else np.zeros(1)
    return dict(x=float(np.median(c[-3:] if tail else c[:3])), s=float(e(min(L, 6))), sl=float(e(min(L, 30))), w=float(np.median(t["w"][s])), col=col,
                rough=float(d2.mean()), amp=float(d1.mean()), p=float(P[yy, ci].mean() / 255))


def vec(T, rgb):
    """ручной отпечаток куска: средний цвет всей ширины линии (3) и его разброс (3), ширина, шероховатость, размах"""
    if not T:
        return np.zeros((0, 9), np.float32)
    n = np.array([len(t["c"]) for t in T]); a, b = np.concatenate([t["a"] for t in T]), np.concatenate([t["b"] for t in T])
    y = np.concatenate([np.arange(t["y0"], t["y1"] + 1) for t in T]); w = b - a + 1; e = np.cumsum(w); s = e - w
    X = rgb[np.repeat(y, w), np.repeat(a - s, w) + np.arange(e[-1])].astype(np.float32); cut = np.concatenate([[0], np.cumsum(n)[:-1]]); c0 = s[cut]
    N = np.add.reduceat(w, cut)[:, None]; m = np.add.reduceat(X, c0, axis=0) / N; q = np.add.reduceat(X ** 2, c0, axis=0) / N
    r = np.array([[t["w"].mean(), np.log((np.abs(np.diff(t["c"], 2)).mean() if len(t["c"]) > 2 else 0) + .1),
                   np.log((np.abs(np.diff(t["c"])).mean() if len(t["c"]) > 1 else 0) + .1)] for t in T])
    return np.concatenate([m, np.sqrt(np.maximum(q - m ** 2, 0)), r], 1).astype(np.float32)


def over_links(T, E, B, ED, K):
    """связи внахлёст: кусок j уже идёт, когда i кончается (смена масштаба: какое-то время на бумаге видны оба следа) — до 12 ближайших по началу"""
    Y0, Y1 = np.array([t["y0"] for t in T], int), np.array([t["y1"] for t in T], int); order = np.argsort(Y0); ys = Y0[order]; IJ, F = [], []; ed = lambda x: float(np.abs(ED - x).min())
    for i in range(len(T)):
        V = order[:np.searchsorted(ys, Y1[i] - 8)]; V = V[Y1[V] > Y1[i] + 8][::-1][:12]
        for r, j in enumerate(V):
            j = int(j); IJ.append((i, j)); F.append(_over(T[i], T[j], E[i], B[j], ed, r, len(V), Y1[i] - Y0[i] + 1, Y1[j] - Y0[j] + 1, K))
    return np.array(IJ, int).reshape(-1, 2), np.array(F, float).reshape(-1, NF)


def _over(ti, tj, e, b, ed, r, n, li, lj, K):
    """признаки связи внахлёст: j начат на ov строк раньше конца i (бывает — и раньше начала i). Одна кривая в двух масштабах идёт синхронно —
    сходство хода на общих строках"""
    ov = ti["y1"] - tj["y0"] + 1; m = min(ov, len(ti["c"]), 400); ci, cj = np.asarray(ti["c"], float)[-m:], np.asarray(tj["c"], float)[ov - m:ov]; dx = float(np.median(cj - ci)); cc = rt = cl = np.nan
    if m >= 12:
        a, c = ci[5:] - ci[:-5], cj[5:] - cj[:-5]; sa, sc = a.std(), c.std(); rt = float(np.log((sc + .3) / (sa + .3)))
        if sa > .15 and sc > .15:
            cc = float(np.mean((a - a.mean()) * (c - c.mean())) / (sa * sc))
        a, c = ci - ci.mean(), cj - cj.mean(); sa, sc = a.std(), c.std()
        if sa > .3 and sc > .3:
            cl = float(np.mean(a * c) / (sa * sc))
    return [1 - ov, abs(dx), False, abs(cj[-1] - ci[-1]), abs(cj[0] - ci[0]), np.nan, np.nan, abs(e["s"] - b["s"]), abs(e["w"] - b["w"]), np.log((e["w"] + 1) / (b["w"] + 1)),
            np.abs(e["col"] - b["col"]).max(), abs(e["col"].mean() - b["col"].mean()), abs(np.log((e["rough"] + .1) / (b["rough"] + .1))), abs(np.log((e["amp"] + .1) / (b["amp"] + .1))),
            e["p"], b["p"], min(li, 500), min(lj, 500), min(ed(e["x"]), 200), min(ed(b["x"]), 200), False, r, 0, n, K, np.nan, np.nan, np.nan, np.nan,
            np.sign(dx) * np.sign(e["s"]) + np.sign(dx) * np.sign(b["s"]), abs(dx) / ov, cc, cl, rt, ov]


def twice(r):
    """цена двойного счёта: строки, где связанные куски идут внахлёст, награждаются один раз"""
    if not len(r["IJ"]):
        return np.zeros(0)
    i, j = r["IJ"].T; y0, y1 = np.array([t["y0"] for t in r["T"]]), np.array([t["y1"] for t in r["T"]]); pb = np.array([.5 * (e["p"] + b["p"]) for e, b in zip(r["E"], r["B"])]); ov = y1[i] - y0[j] + 1
    return np.where(ov > 9, ov * pb[j], 0.0)


def links(P, rgb, ED, K):
    """карта и скан трека → куски (≥ MINL строк), связи IJ с признаками F; ED — края шкал слотов (там бывает перенос линии)"""
    import cv2
    P5 = cv2.dilate(P, np.ones((5, 5), np.uint8)).astype(np.float32) / 255; g0 = rgb.min(2)
    sm = cv2.resize(g0, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA); pap = cv2.resize(cv2.medianBlur(sm, 21), (g0.shape[1], g0.shape[0]))
    D5 = cv2.dilate(cv2.subtract(pap, g0), np.ones((3, 3), np.uint8)).astype(np.float32); u = np.linspace(0, 1, 32)

    def bridge(ya, xa, yc, xc):
        """след туши вдоль прямого мостика: карта сети и сам скан — среднее и нижние 20%"""
        yy = np.clip(np.round(ya + (yc[:, None] - ya) * u).astype(int), 0, P.shape[0] - 1)
        xx = np.clip(np.round(xa + (xc[:, None] - xa) * u).astype(int), 0, P.shape[1] - 1)
        p_, d_ = np.sort(P5[yy, xx], 1), np.sort(D5[yy, xx], 1); return p_.mean(1), p_[:, 6], d_.mean(1), d_[:, 6]
    T, arcs = tracklets(P); keep = [i for i, t in enumerate(T) if len(t["c"]) >= MINL]; new = {i: k for k, i in enumerate(keep)}; nxt = {}
    for i, j in arcs:
        nxt.setdefault(i, []).append(j)
    touch = set()                                                                          # касания через короткие куски продолжаются насквозь
    for i in keep:
        st, seen = list(nxt.get(i, [])), set()
        while st:
            j = st.pop()
            if j in seen:
                continue
            seen.add(j)
            if j in new:
                touch.add((new[i], new[j]))
            else:
                st += nxt.get(j, [])
    T = [T[i] for i in keep]; N = len(T); E = [style(t, P, rgb, True) for t in T]; B = [style(t, P, rgb, False) for t in T]
    Y0, Y1 = np.array([t["y0"] for t in T], int), np.array([t["y1"] for t in T], int); XS = np.array([b["x"] for b in B]); L = Y1 - Y0 + 1
    order = np.argsort(Y0); ys = Y0[order]; F, IJ = [], []; ed = lambda x: float(np.abs(ED - x).min()); cl = lambda s: np.clip(s, -40, 40)
    for i in range(N):
        e = E[i]; lo, hi = np.searchsorted(ys, Y1[i] - 8), np.searchsorted(ys, Y1[i] + REACH, "right"); C = order[lo:hi]
        C = C[(Y1[C] > Y1[i] + 2) & (Y0[C] > Y0[i])]; tc = np.array([(i, int(j)) in touch for j in C], bool)
        if not len(C):
            continue
        dy = Y0[C] - Y1[i]; dyp = np.maximum(dy, 0); dx = XS[C] - e["x"]; bs, bl = np.array([B[j]["s"] for j in C]), np.array([B[j]["sl"] for j in C])
        ea, ec, eal, ecl = np.abs(dx - cl(e["s"]) * dyp), np.abs(dx - cl(bs) * dyp), np.abs(dx - cl(e["sl"]) * dyp), np.abs(dx - cl(bl) * dyp)
        geo = np.minimum.reduce([ea, ec, eal, ecl, np.abs(dx)]) + .15 * np.abs(dy); g = np.where(tc, geo * .3, geo)
        w = (np.abs(dx) > 100) & (np.abs(dy) <= 60) & ((np.array([ed(XS[j]) for j in C]) < 30) | (ed(e["x"]) < 30))
        sel = set(np.argsort(g)[:8][np.sort(g)[:8] < 80].tolist()) | set(np.flatnonzero(tc).tolist())
        wi = np.flatnonzero(w); sel |= set(wi[np.argsort(np.abs(dy[wi]))[:4]].tolist())
        bp, bq, bd, bdq = bridge(Y1[i], e["x"], Y0[C], XS[C]); sd = np.sign(dx) * np.sign(e["s"]) + np.sign(dx) * np.sign(bs)
        sp = np.abs(dy) / 60 + np.abs(dx) / 400 - 3 * bp - .5 * sd; fl = np.flatnonzero((np.abs(dx) > 30) & (np.abs(dx) < 1500))
        sel |= set(fl[np.argsort(sp[fl])[:8]].tolist())
        for r, q in enumerate(sorted(sel, key=lambda q: g[q])):
            j = int(C[q]); b = B[j]; IJ.append((i, j))
            F.append([dy[q], abs(dx[q]), tc[q], ea[q], ec[q], eal[q], ecl[q], abs(e["s"] - b["s"]), abs(e["w"] - b["w"]), np.log((e["w"] + 1) / (b["w"] + 1)),
                      np.abs(e["col"] - b["col"]).max(), abs(e["col"].mean() - b["col"].mean()), abs(np.log((e["rough"] + .1) / (b["rough"] + .1))),
                      abs(np.log((e["amp"] + .1) / (b["amp"] + .1))), e["p"], b["p"], min(L[i], 500), min(L[j], 500), min(ed(e["x"]), 200), min(ed(b["x"]), 200),
                      w[q], r, 0, len(sel), K, bp[q], bq[q], bd[q], bdq[q], sd[q], abs(dx[q]) / max(1.0, abs(dy[q])), np.nan, np.nan, np.nan, 0])
    IJ = np.array(IJ, int).reshape(-1, 2); F = np.array(F, float).reshape(-1, NF)
    if len(IJ):                                                                            # ранг среди предшественников куска j
        g2 = np.minimum.reduce([F[:, 3], F[:, 4], F[:, 1]]) + .15 * np.abs(F[:, 0])
        for j in np.unique(IJ[:, 1]):
            q = np.flatnonzero(IJ[:, 1] == j); F[q[np.argsort(g2[q])], 22] = np.arange(len(q))
    I2, F2 = over_links(T, E, B, ED, K)
    return dict(k=K, H=P.shape[0], T=T, E=E, B=B, IJ=np.concatenate([IJ, I2]), F=np.concatenate([F, F2]), V=vec(T, rgb))


def link_x(r):
    """признаки связи: ход и след туши + вид (разности ручных отпечатков, расстояние по сети)"""
    if not len(r["IJ"]):
        return np.zeros((0, r["F"].shape[1] + 10))
    i, j = r["IJ"].T; d = np.abs(r["V"][i] - r["V"][j]); q = ((r["Q"][i] - r["Q"][j]) ** 2).sum(1)
    return np.concatenate([r["F"], d, q[:, None]], 1)


def loc_feats(r, i, j):
    """признаки местного перехода «кусок до слияния → кусок после»: ход + вид"""
    e, b = r["E"][i], r["B"][j]; dy = max(r["T"][j]["y0"] - r["T"][i]["y1"], 0); dx = b["x"] - e["x"]; c = lambda s: np.clip(s, -40, 40); u, v = r["V"][i], r["V"][j]
    return [min(abs(dx - c(e["s"]) * dy), abs(dx - c(b["s"]) * dy), abs(dx)), abs(dx), abs(dx - c(e["sl"]) * dy), abs(e["s"] - b["s"]), abs(e["sl"] - b["sl"]), dy,
            float(np.linalg.norm(u[:3] - v[:3])), float(np.abs(u[:3] - v[:3]).max()), float(abs((u[0] - u[2]) - (v[0] - v[2]))), float(np.linalg.norm(u[3:6] - v[3:6])),
            abs(u[6] - v[6]), abs(u[7] - v[7]), abs(u[8] - v[8]), min(len(r["T"][i]["c"]), 300), min(len(r["T"][j]["c"]), 300), float(((r["Q"][i] - r["Q"][j]) ** 2).sum())]


# ---------------------------------------------------------------- отпечаток сетью
def build_net(kind="resnet34", d=64, pre=False):
    """ResNet-34 (веса ImageNet, timm, Apache-2.0) + пирамида до шага 2 px; признаки усредняются вдоль куска линии → d чисел"""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            nm = {"resnet34": "resnet34.a1_in1k", "scratch": "resnet34.a1_in1k", "convnext": "convnext_tiny.fb_in22k_ft_in1k"}[kind]
            s.kind = kind; s.b = timm.create_model(nm, pretrained=pre and kind != "scratch", features_only=True, out_indices=(0, 1, 2) if kind == "convnext" else (0, 1, 2, 3))
            ch = s.b.feature_info.channels(); s.st = nn.Conv2d(3, 32, 3, 2, 1) if kind == "convnext" else None; ch = ([32] if s.st else []) + ch
            s.l = nn.ModuleList([nn.Conv2d(c, 96, 1) for c in ch]); s.o = nn.Sequential(nn.Conv2d(96, 96, 3, 1, 1), nn.GELU(), nn.Conv2d(96, 96, 1))
            s.h = nn.Sequential(nn.Linear(192, 192), nn.GELU(), nn.Linear(192, d))
            s.register_buffer("m", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)); s.register_buffer("v", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

        def dense(s, x):
            x = (x - s.m) / s.v; f = s.b(x); f = ([s.st(x)] if s.st else []) + list(f); y = s.l[-1](f[-1])
            for k in range(len(f) - 2, -1, -1):
                y = F.interpolate(y, size=f[k].shape[-2:], mode="bilinear", align_corners=False) + s.l[k](f[k])
            return s.o(y)

        def pool(s, D, W):
            """D: b×c×h×w, W: b×p×h×w — веса кусков; → b×p×d (среднее и разброс вдоль куска → проекция)"""
            w = W.flatten(2); w = w / (w.sum(-1, keepdim=True) + 1e-6); f = D.flatten(2); m = torch.einsum("bcn,bpn->bpc", f, w); q = torch.einsum("bcn,bpn->bpc", f ** 2, w)
            return F.normalize(s.h(torch.cat([m, (q - m ** 2).clamp_min(1e-6).sqrt()], -1)), dim=-1)
    return Net()


def embed(net, rgb, T, tile=1024, mg=64):
    """отпечаток каждого куска трека целиком: признаки сети по полосам, среднее и разброс по всем точкам куска → N×64"""
    import torch
    import torch.nn.functional as F
    H, W = rgb.shape[:2]; N = len(T); dv = next(net.parameters()).device; S1 = torch.zeros(N + 1, 96, device=dv); S2 = torch.zeros(N + 1, 96, device=dv); C = torch.zeros(N + 1, device=dv)
    Y0 = np.array([t["y0"] for t in T]); Y1 = np.array([t["y1"] for t in T]); W2 = (W + 31) // 32 * 32
    with torch.no_grad():
        for y in range(0, H, tile):
            u, v = max(0, y - mg), min(H, y + tile + mg); h2 = (v - u + 31) // 32 * 32; X = np.full((h2, W2, 3), 255, np.uint8); X[:v - u, :W] = rgb[u:v]; M = np.zeros((h2, W2), np.int32); hi = min(y + tile, H)
            for i in np.flatnonzero((Y1 >= y) & (Y0 < hi)):
                t = T[i]
                for k in range(max(0, y - t["y0"]), min(len(t["c"]), hi - t["y0"])):
                    M[t["y0"] + k - u, t["a"][k]:t["b"][k] + 1] = i + 1
            if not M.any():
                continue
            with torch.autocast(dv.type, torch.float16 if dv.type == "cuda" else torch.bfloat16):
                D = net.dense(torch.from_numpy(X).to(dv)[None].permute(0, 3, 1, 2).float().div_(255).to(memory_format=torch.channels_last))[0]
            D = D.float().flatten(1).T; m = torch.from_numpy(M).to(dv).long()
            for dy in (0, 1):
                for dx in (0, 1):
                    q = m[dy::2, dx::2].reshape(-1); z = q > 0; q = q[z]; f = D[z]; S1.index_add_(0, q, f); S2.index_add_(0, q, f ** 2); C.index_add_(0, q, torch.ones_like(q, dtype=torch.float32))
        n = C.clamp_min(1)[:, None]; m = S1 / n; e = F.normalize(net.h(torch.cat([m, (S2 / n - m ** 2).clamp_min(1e-6).sqrt()], -1)), dim=-1)
    return e[1:].cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------- решатель
def flow(r, p, lam, restart, wt=None):
    """→ (связи с потоком [(i, j, m)], N): j = −1 — конец, i = −1 — начало; узлы ≥ N — «разрыв» по строкам (дорогой); wt — множитель награды куска"""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    T, IJ, K = r["T"], r["IJ"], r["k"]; N = len(T); Y0 = np.array([t["y0"] for t in T]); Y1 = np.array([t["y1"] for t in T]); L = Y1 - Y0 + 1
    nb = r["H"] // BIN + 2; hub = lambda b: N + b; M = N + nb; src, dst, c, ub = [], [], [], []
    add = lambda i, j, w, u: (src.append(i), dst.append(j), c.append(w), ub.append(u))
    for (i, j), q, t2 in zip(IJ, p, twice(r)):
        add(int(i), int(j), lam * -np.log(np.clip(q, 1e-4, 1)) + t2, K)
    for i in range(N):
        add(i, hub(int(-(-Y1[i] // BIN))), lam * restart, K); add(hub(int(Y0[i] // BIN)), i, 0.0, K); add(-1, i, 0.0, K); add(i, -1, 0.0, K)
    for b in range(nb - 1):
        add(hub(b), hub(b + 1), 0.0, K)
    src, dst, c, ub = map(np.array, (src, dst, c, ub)); A = len(src); pbar = np.array([.5 * (e["p"] + b["p"]) for e, b in zip(r["E"], r["B"])])
    n1 = A + np.arange(N); n2 = A + N + np.arange(N); cost = np.concatenate([c, -L * pbar * (1.0 if wt is None else wt), .02 * L]); up = np.concatenate([ub, np.ones(N), np.full(N, K)]); ro, co, va = [], [], []
    inn = np.flatnonzero(dst >= 0); ou = np.flatnonzero(src >= 0)
    ro += [dst[inn], M + src[ou]]; co += [inn, ou]; va += [np.ones(len(inn)), np.ones(len(ou))]             # вход(i) − f(i) = 0; выход(i) − f(i) = 0
    for v in (n1, n2):
        ro += [np.arange(N), M + np.arange(N)]; co += [v, v]; va += [-np.ones(N), -np.ones(N)]
    hb = np.arange(N, M); io = np.isin(dst, hb); oo = np.isin(src, hb)                                      # у «разрыва»: вход − выход = 0
    ro_h = np.concatenate([dst[io], src[oo]]); co_h = np.concatenate([np.flatnonzero(io), np.flatnonzero(oo)]); va_h = np.concatenate([np.ones(io.sum()), -np.ones(oo.sum())])
    RO, CO, VA = np.concatenate(ro), np.concatenate(co), np.concatenate(va); kp = ~((RO >= N) & (RO < M)) & ~(RO >= M + N); RO, CO, VA = RO[kp], CO[kp], VA[kp]
    RO = np.concatenate([RO, ro_h, np.full((src == -1).sum(), 2 * M)]); CO = np.concatenate([CO, co_h, np.flatnonzero(src == -1)]); VA = np.concatenate([VA, va_h, np.ones((src == -1).sum())])
    b = np.zeros(2 * M + 1); b[2 * M] = K; use = np.unique(RO); mp = np.full(2 * M + 1, -1); mp[use] = np.arange(len(use))
    R = linprog(cost, A_eq=coo_matrix((VA, (mp[RO], CO)), shape=(len(use), len(cost))).tocsr(), b_eq=b[use], bounds=np.stack([np.zeros(len(cost)), up], 1), method="highs")
    f = np.round(R.x[:A]).astype(int); s = np.flatnonzero(f > 0)
    return [(int(src[q]), int(dst[q]), int(f[q])) for q in s], N


def chains(r, fl, N):
    """поток → цепочки (по одной единице) и узлы-слияния: (C — списки кусков, ev — [(ключ, узел, входы, выходы)], K)"""
    T = r["T"]; out, st = {}, []
    for i, j, m in fl:
        if i == -1:
            st += [j] * m
        else:
            out.setdefault(i, []).extend([j] * m)
    key = lambda v: (T[v]["y1"], 1) if v < N else ((v - N) * BIN, 2); C, ev, at = [], [], {}      # по концу куска: у любой связи он растёт
    for j in st:
        C.append([]); at.setdefault(j, []).append(len(C) - 1)
    hp = [(key(j), j) for j in at]; heapq.heapify(hp); done = set()
    while hp:
        _, v = heapq.heappop(hp)
        if v in done or v not in at:
            continue
        done.add(v); ks = at.pop(v); go = out.get(v, [])
        if len(ks) == 1:
            if v < N:
                C[ks[0]].append(v)
            if go and go[0] >= 0:
                at.setdefault(go[0], []).append(ks[0]); heapq.heappush(hp, (key(go[0]), go[0]))
            continue
        new = []
        for j in go:                                                                       # слияние: у каждого выхода — новая цепочка
            C.append([]); new.append(len(C) - 1)
            if j >= 0:
                at.setdefault(j, []).append(len(C) - 1); heapq.heappush(hp, (key(j), j))
        ev.append((key(v), v, ks, new))
    return C, ev, len(st)


def identify(r, fl, N, sim, loc, iters=6, beam=200, seeds=4, cap=400.0):
    """сквозное опознание: у каждой из K линий один отпечаток сверху донизу (EM: отпечатки ↔ разметка цепочек; разметка — лучевой поиск по
    перестановкам меток на слияниях). sim: E — отпечатки кусков, L — строки, T — температура; loc([(вход, выход)]) → цены местных переходов.
    → K путей (списки кусков; общий кусок входит в каждый путь, прошедший через него)"""
    from scipy.optimize import linear_sum_assignment as lsa
    C, ev, K = chains(r, fl, N); E, LN = sim["E"], sim["L"]; nC = len(C)
    if K <= 1 or not ev:
        P = [list(C[k]) for k in range(K)]
        for _, v, ks, new in ev:
            for a, b in zip(ks, new):
                P[a] += ([v] if v < N else []) + C[b]
        return P
    w = np.array([sum(LN[v] for v in c) for c in C]); we = np.minimum(w, cap) / sim["T"]
    F = np.stack([(np.sum([E[v] * LN[v] for v in c], 0) / max(w[k], 1e-6)) if c else np.zeros(E.shape[1]) for k, c in enumerate(C)])
    want = sorted({(C[x][-1], C[y][0]) for _, _, ks, new in ev for x in ks for y in new if C[x] and C[y]}); lv = dict(zip(want, loc(want))) if want else {}
    lc = [np.array([[lv[(C[x][-1], C[y][0])] if C[x] and C[y] else 1.0 for y in new] for x in ks]) for _, _, ks, new in ev]

    ZB = np.random.default_rng(1).integers(0, 2 ** 63, (K, K), dtype=np.uint64); one = np.arange(K); PMS = {}      # состояние луча — перестановка меток; ключ — сумма случайных чисел
    for _, _, ks, _ in ev:
        if len(ks) <= 5 and len(ks) not in PMS:
            pm = np.array(list(permutations(range(len(ks))))); PMS[len(ks)] = (pm, np.argsort(pm, 1), np.arange(len(ks)))

    def decode(MU, sym=False):
        """sym — метки равноправны (отпечатков ещё нет): начинаем с одной расстановки, иначе луч забит её копиями"""
        D = we[:, None] * ((F[:, None] - MU[None]) ** 2).sum(-1); r0 = D[:K]                # цепочка × метка
        if sym:
            A = one[None].copy()
        elif K <= 5:
            A = np.array(list(permutations(range(K))))
        else:
            _, z = lsa(r0); A = [z]
            for x in range(K):
                for y in range(x + 1, K):
                    q = z.copy(); q[x], q[y] = q[y], q[x]; A.append(q)
            A = np.array(A)
        c = r0[one, A].sum(1); o = np.argsort(c, kind="stable")[:beam]; A, c = A[o], c[o]; A0 = A; key = ZB[one, A].sum(1); col = {k: k for k in range(K)}; hist = []
        for (_, v, ks, new), M in zip(ev, lc):
            m = len(ks); q = np.array([col.pop(x) for x in ks]); lab = A[:, q]; T_ = M[None] + D[new][:, lab].transpose(1, 2, 0)      # луч × вход × выход
            if m in PMS:
                pm, iv, am = PMS[m]; s = (c[:, None] + T_[:, am, pm].sum(-1)).ravel(); nl = lab[:, iv]
                kk = ((key - ZB[q, lab].sum(1))[:, None] + ZB[q, nl].sum(-1)).ravel(); o = np.argsort(s, kind="stable"); _, f1 = np.unique(kk[o], return_index=True); o = o[np.sort(f1)[:beam]]
                h, z = np.divmod(o, len(pm)); A = A[h]; A[:, q] = nl[h, z]; c, key = s[o], kk[o]; hist.append((h, pm[z]))
            else:                                                                           # большое слияние — лучшая перестановка на луч
                z = np.array([lsa(x)[1] for x in T_]); s = c + T_[np.arange(len(A))[:, None], np.arange(m), z].sum(1); A = A.copy(); A[np.arange(len(A))[:, None], q[z]] = lab
                kk = ZB[one, A].sum(1); o = np.argsort(s, kind="stable"); _, f1 = np.unique(kk[o], return_index=True); o = o[np.sort(f1)[:beam]]; A, c, key = A[o], s[o], kk[o]; hist.append((o, z[o]))
            for k, y in zip(q.tolist(), new):
                col[y] = k
        z = 0; Z = []
        for h, pz in reversed(hist):                                                        # обратный ход
            Z.append(tuple(pz[z].tolist())); z = int(h[z])
        return float(c[0]), A0[z].tolist(), Z[::-1]

    def spread(lab0, Z):
        lab = np.full(nC, -1); lab[:K] = lab0; P = {l: [] for l in range(K)}
        for k in range(K):
            P[lab0[k]] += C[k]
        for (_, v, ks, new), p in zip(ev, Z):
            for a, x in enumerate(ks):
                y = new[p[a]]; lab[y] = lab[x]; P[lab[x]] += ([v] if v < N else []) + C[y]
        return lab, P
    rng = np.random.default_rng(0); best = None; big = np.flatnonzero(w >= np.quantile(w[w > 0], .3)) if (w > 0).any() else np.arange(nC)
    for sd in range(seeds if len(big) and w[big].sum() > 0 else 1):
        if sd == 0:                                                                        # начало 1: только местные переходы
            c, l0, Z = decode(np.zeros((K, F.shape[1])), sym=True)
        else:                                                                              # остальные: k-средних++ по цепочкам
            q = [int(rng.choice(big, p=w[big] / w[big].sum()))]
            for _ in range(K - 1):
                d = np.min([((F[big] - F[x]) ** 2).sum(-1) for x in q], 0) * np.minimum(w[big], cap) + 1e-9; q.append(int(rng.choice(big, p=d / d.sum())))
            c, l0, Z = decode(F[q].copy())
        prev = None
        for _ in range(iters):
            lab, _ = spread(l0, Z)
            MU = np.stack([np.average(F[lab == l], axis=0, weights=np.minimum(w[lab == l], cap) + 1e-6) if (lab == l).any() else F.mean(0) for l in range(K)]); c, l0, Z = decode(MU)
            if prev is not None and abs(prev - c) < 1e-6:
                break
            prev = c
        if best is None or c < best[0]:
            best = (c, l0, Z)
    _, P = spread(best[1], best[2])
    return [P[l] for l in range(K)]


def reroute(r, P, q, sim, lam, restart, eta=1.0, sweeps=3, cap=400.0, share=0.02, gate=None):
    """поочерёдное перепроведение: линия снимается и ведётся заново лучшим путём по графу кусков (динамика по DAG): награда — строки туши плюс
    сходство с её отпечатком против отпечатков остальных; кусок, занятый другой линией, награды не даёт (слияние разрешено, выгоды нет);
    gate — тушь, не похожая на саму линию, награды не даёт (§6.413)"""
    T, E, L = r["T"], sim["E"], sim["L"]; N, K = len(T), len(P); Y0 = np.array([t["y0"] for t in T]); Y1 = np.array([t["y1"] for t in T])
    oe = np.argsort(Y1, kind="stable"); pos = np.searchsorted(Y1[oe], Y0); w = np.minimum(L, cap) / sim["T"]      # порядок — по концу куска; pos — сколько кусков кончилось до начала i
    ink = L * np.array([.5 * (e["p"] + b["p"]) for e, b in zip(r["E"], r["B"])]) * r.get("wt", 1.0); inl = [[] for _ in range(N)]
    for (i, j), c in zip(r["IJ"], lam * -np.log(np.clip(q, 1e-4, 1)) + twice(r)):
        inl[int(j)].append((int(i), float(c)))
    P = [list(x) for x in P]
    for _ in range(sweeps):
        use = np.zeros(N, int); ch = False
        for x in P:
            use[x] += 1
        MU = np.full((K, E.shape[1]), np.nan)
        for l, x in enumerate(P):
            v = [i for i in x if use[i] == 1 and L[i] >= 10] or list(x)
            if v:
                MU[l] = np.average(E[v], axis=0, weights=np.minimum(L[v], cap))
        D = np.stack([((E - m) ** 2).sum(1) if not np.isnan(m).any() else np.full(N, 9.) for m in MU], 1)
        for l in np.argsort([ink[x].sum() if x else 0 for x in P]):
            use[P[l]] -= 1; ot = np.delete(D, l, 1); id_ = (ot.min(1) - D[:, l]) if K > 1 else np.zeros(N)
            R = np.where(use > 0, -share * L, (ink if gate is None else ink * np.interp(D[:, l], gate[:2], (1.0, gate[2]))) + eta * np.clip(w * id_, -1.5 * L, 1.5 * L)); S = np.full(N, -np.inf); bk = np.full(N, -1); top = [(0.0, -1)]
            for i in oe.tolist():
                s, b = 0.0, -1; best, bi = top[pos[i]]                                      # лучший путь, законченный выше (через разрыв)
                if bi >= 0 and best - lam * restart > s:
                    s, b = best - lam * restart, bi
                for j, c in inl[i]:
                    if S[j] - c > s:
                        s, b = S[j] - c, j
                S[i] = s + R[i]; bk[i] = b; top.append((S[i], i) if S[i] > top[-1][0] else top[-1])
            i = int(np.argmax(S)); x = []
            while i >= 0:
                x.append(int(i)); i = bk[i]
            x = x[::-1]; ch |= x != P[l]; P[l] = x; use[x] += 1
        if not ch:
            break
    return P


def centres(P, E, L, cap=400.0):
    """вид каждой линии: среднее по её собственным (не общим) кускам от 10 строк; пустые пути пропускаются"""
    use = np.zeros(len(L), int); C = []
    for x in P:
        use[x] += 1
    for x in P:
        v = [i for i in x if use[i] == 1 and L[i] >= 10] or list(x)
        if v:
            C.append(np.average(E[v], axis=0, weights=np.minimum(L[v], cap)))
    return C


def exchange(r, P, q, sim, lam, restart, eta, cap=400.0, rounds=3):
    """обмен хвостами и участками у пар линий (§6.412). Перепроведение ведёт линии по одной и этого не умеет: место, на которое пора перейти, занято
    соседкой, и две линии, перепутанные на общем разрыве, так и шли чужими до конца листа. Для пары — динамика по разрезам (состояния «как есть» /
    «обменяны»): вид кусков против центров двух линий + цена новых соединений. Центры переоцениваются; старт — от нынешних и от двух средних по
    всем кускам пары (если линии перепутаны пополам, нынешние центры одинаковы). → (пути, что-то изменилось)"""
    T, E, L = r["T"], sim["E"], sim["L"]; K, N, INF = len(P), len(T), 1e9; Y0 = np.array([t["y0"] for t in T]); Y1 = np.array([t["y1"] for t in T]); w = eta * np.minimum(L, cap) / sim["T"] / lam
    key = r["IJ"][:, 0].astype(np.int64) * N + r["IJ"][:, 1] if len(r["IJ"]) else np.zeros(0, np.int64); o_ = np.argsort(key, kind="stable"); key = key[o_]; ck = (-np.log(np.clip(q, 1e-4, 1)) + twice(r) / lam)[o_] if len(key) else np.zeros(0)

    def tr(u, v):
        """цена соединения u → v в натах: связь, иначе разрыв; назад по строкам нельзя; −1 — линия не началась или кончилась"""
        z = np.zeros(len(u)); g = np.flatnonzero((u >= 0) & (v >= 0))
        if len(g):
            k = u[g].astype(np.int64) * N + v[g]; c = np.full(len(g), INF)
            if len(key):
                s = np.maximum(np.minimum(np.searchsorted(key, k, "right") - 1, len(key) - 1), 0); hit = key[s] == k; c[hit] = ck[s[hit]]
            z[g] = np.where(Y0[v[g]] > Y1[u[g]], np.minimum(c, restart), c)
        return z

    def pair(A, B):
        n, m = len(A), len(B); A, B = np.array(A, int), np.array(B, int); sa, sb = np.isin(A, B), np.isin(B, A); ya0, ya1, yb0, yb1 = Y0[A], Y1[A], Y0[B], Y1[B]
        ts = np.unique(np.concatenate([ya1 + 1, yb1 + 1, ya0, yb0])); ie, is_ = np.searchsorted(np.maximum.accumulate(ya1), ts), np.searchsorted(ya0, ts); je, js = np.searchsorted(np.maximum.accumulate(yb1), ts), np.searchsorted(yb0, ts)
        cs = np.unique(np.concatenate([[[0, 0]]] + [np.stack(z, 1) for z in ((ie, je), (is_, js), (ie, js), (is_, je))]), axis=0); cs = cs[cs.sum(1) < n + m]; cs = cs[np.lexsort((cs[:, 0], cs.sum(1)))]; I, J = cs[:, 0], cs[:, 1]; A_, B_ = np.r_[A, -1], np.r_[B, -1]
        x, y, u, v = np.where(I > 0, A_[I - 1], -1), np.where(J > 0, B_[J - 1], -1), A_[I], B_[J]; dl = tr(x, v) + tr(y, u) - tr(x, u) - tr(y, v); k = dl < INF / 2; I, J, dl = I[k], J[k], dl[k]       # разрезы (сколько кусков A и B до него) и цена обмена
        X = np.concatenate([E[A], E[B]]); W = np.concatenate([np.where(sa, 0.0, w[A]), np.where(sb, 0.0, w[B])])                                               # общий кусок о линии ничего не говорит
        if W[:n].sum() <= 0 or W[n:].sum() <= 0:
            return None
        cen = lambda s: np.average(X, axis=0, weights=W * s) if (W * s).sum() > 0 else X.mean(0); lab0 = np.r_[np.zeros(n), np.ones(m)]
        cost = lambda lab, c: float((W * np.where(lab == 0, ((X - c[0]) ** 2).sum(1), ((X - c[1]) ** 2).sum(1))).sum()); c0 = (cen(lab0 == 0), cen(lab0 == 1)); base = cost(lab0, c0); best = (0.0, None)
        g = int(np.argmax(W * ((X - np.average(X, axis=0, weights=W)) ** 2).sum(1))); h = int(np.argmax(W * ((X - X[g]) ** 2).sum(1))); c2 = (X[g], X[h])
        for _ in range(6):
            z = ((X - c2[0]) ** 2).sum(1) > ((X - c2[1]) ** 2).sum(1); c2 = (cen(~z), cen(z))
        M = len(I); OK = [np.flatnonzero((I[:k] <= I[k]) & (J[:k] <= J[k])) for k in range(M)]
        for c in (c0, c2):
            last = None
            for _ in range(4):
                e = W * (((X - c[1]) ** 2).sum(1) - ((X - c[0]) ** 2).sum(1)); GA, GB = np.r_[0, np.cumsum(e[:n])], np.r_[0, np.cumsum(-e[n:])]; H = GA[I] + GB[J]; HE = GA[-1] + GB[-1]
                D1, D0, B1, B0 = dl - H, np.full(M, INF), np.full(M, -1), np.full(M, -1)              # D1 — после разреза линии обменяны, D0 — снова как есть
                for k in range(1, M):
                    s = OK[k]
                    if len(s):
                        q0, q1 = s[int(D0[s].argmin())], s[int(D1[s].argmin())]
                        if D0[q0] < 0:
                            D1[k] += D0[q0]; B1[k] = q0
                        D0[k] = dl[k] + H[k] + D1[q1]; B0[k] = q1
                k0, k1 = int(D0.argmin()), int(D1.argmin()); _, s, k = min((0.0, 0, -1), (float(D0[k0]), 1, k0), (float(D1[k1] + HE), 2, k1)); tg = []
                while k >= 0:
                    tg.append(k); k, s = (B0[k], 2) if s == 1 else (B1[k], 1)
                tg = tg[::-1]
                if tg == last:
                    break
                last = tg; lab = lab0.copy()
                for a in range(0, len(tg), 2):
                    i1, j1 = (I[tg[a + 1]], J[tg[a + 1]]) if a + 1 < len(tg) else (n, m); lab[I[tg[a]]:i1] = 1; lab[n + J[tg[a]]:n + j1] = 0
                c = (cen(lab == 0), cen(lab == 1)); g_ = cost(lab, c) + float(dl[tg].sum()) - base
                if g_ < best[0] - 1e-6:
                    best = (g_, [(int(I[k]), int(J[k])) for k in tg])
        if best[1] is None:
            return None
        A, B, A2, B2, pa, pb, s = A.tolist(), B.tolist(), [], [], 0, 0, 0
        for i, j in best[1] + [(n, m)]:
            (B2 if s else A2).extend(A[pa:i]); (A2 if s else B2).extend(B[pb:j]); pa, pb, s = i, j, 1 - s
        return A2, B2
    P = [list(x) for x in P]; any_ = False
    for _ in range(rounds):
        ch = False
        for a in range(K):
            for b in range(a + 1, K):
                z = pair(P[a], P[b]) if P[a] and P[b] else None
                if z is not None:
                    P[a], P[b] = z; ch = any_ = True
        if not ch:
            break
    return P, any_


def _cut(a, b):
    """строка перехода с куска a на кусок b, идущие внахлёст"""
    return int(round(b["y0"] + .6 * (a["y1"] - b["y0"] + 1))) if b["y0"] > a["y0"] else a["y1"] + 1


def coords(r, path, shared):
    """путь → {строка листа: x}; внутри общего куска линия идёт от места входа к месту выхода"""
    T, y0, x0 = r["T"], r["y0"], r["x0"]; out = {}
    for q, v in enumerate(path):
        t = T[v]; c = t["c"]; n = len(c)
        if shared.get(v, 1) > 1:
            xa = T[path[q - 1]]["c"][-1] if q else c[0]; xb = T[path[q + 1]]["c"][0] if q + 1 < len(path) else c[-1]
            if n <= 12:
                c = np.clip(np.linspace(xa, xb, n), t["a"], t["b"])
            else:
                w0, w1 = max(1, t["b"][0] - t["a"][0]), max(1, t["b"][-1] - t["a"][-1])
                c = t["a"] + np.linspace(np.clip((xa - t["a"][0]) / w0, 0, 1), np.clip((xb - t["a"][-1]) / w1, 0, 1), n) * (t["b"] - t["a"])
        a, b = 0, n
        if q and T[path[q - 1]]["y1"] - t["y0"] + 1 > 9:
            a = max(0, min(n - 1, _cut(T[path[q - 1]], t) - t["y0"]))
        if q + 1 < len(path) and t["y1"] - T[path[q + 1]]["y0"] + 1 > 9:
            b = min(n, max(a + 1, _cut(t, T[path[q + 1]]) - t["y0"]))
        for k in range(a, b):
            if t["y0"] + k + y0 not in out:
                out[t["y0"] + k + y0] = float(c[k]) + x0
    return out


def confidence(r, P, p, w, chg):
    """по каждому пути: чем ему верить — тушь, разрывы, общие куски, цена связей, запас отпечатка до ближайшей чужой линии"""
    T = r["T"]; N = len(T); L = np.array([len(t["c"]) for t in T], float); use = np.zeros(N, int); E = np.concatenate([r["V"] * np.sqrt(w[:9]), r["Q"] * np.sqrt(w[9])], 1)
    lk = {(int(i), int(j)): float(c) for (i, j), c in zip(r["IJ"], p)}
    for x in P:
        use[x] += 1
    MU = []
    for x in P:
        v = [i for i in x if use[i] == 1 and L[i] >= 10] or list(x); MU.append(np.average(E[v], axis=0, weights=np.minimum(L[v], 400)) if v else np.zeros(E.shape[1]))
    MU = np.stack(MU) if MU else np.zeros((0, E.shape[1])); out = []; nan = float("nan")
    for l, x in enumerate(P):
        if not x:
            out.append(None); continue
        x = np.array(x); d = ((E[x][:, None] - MU[None]) ** 2).sum(-1); ow = d[:, l]; ot = np.delete(d, l, 1).min(1) if len(P) > 1 else np.full(len(x), np.nan); wt = L[x]
        rows = max(1, T[x[-1]]["y1"] - T[x[0]]["y0"] + 1); q = np.array([lk.get((int(i), int(j)), 0.0) for i, j in zip(x, x[1:])]); od = np.argsort(ot - ow); cw = np.cumsum(wt[od]) / wt.sum()
        c = ((MU[l] - np.delete(MU, l, 0)) ** 2).sum(1).min() if len(P) > 1 else nan
        out.append(dict(k=len(P), ink=float(wt.sum() / rows), span=float(rows / r["H"]), shared=float(wt[use[x] > 1].sum() / wt.sum()), pieces=float(1000 * len(x) / rows),
                        lc=float(np.mean(-np.log(np.clip(q, 1e-4, 1)))) if len(q) else 0.0, low=float(1000 * np.sum(q < .5) / rows), idm=float(np.average(ot - ow, weights=wt)) if len(P) > 1 else nan,
                        idq=float((ot - ow)[od][min(len(od) - 1, np.searchsorted(cw, .1))]) if len(P) > 1 else nan, neg=float(wt[(ot - ow) < 0].sum() / wt.sum()) if len(P) > 1 else nan,
                        ids=float(np.average(ow, weights=wt)), cen=float(c), chg=chg[l]))
    return out


def columns(slots, tol=.03):
    """слоты дорожки → группы слотов, чьи полосы шкал перекрываются: на листе с несколькими колонками кривые разных колонок друг друга не касаются (§6.416)"""
    G, hi = [], -1e9
    for i in sorted(range(len(slots)), key=lambda i: slots[i]["band"][0]):
        a, b = slots[i]["band"]
        if G and a < hi - tol * (b - a):
            G[-1].append(i); hi = max(hi, b)
        else:
            G.append([i]); hi = b
    return G


def column(r, g, G, soft=(0.0, 0.0), taken=()):
    """запись дорожки для одной колонки: свои куски (середина ближе к её полосе, чем к другим) и ничьи куски соседей не дальше soft[0] ширины полосы от
    её края — кривая может выйти за шкалу; их тушь стоит soft[1] своей. taken — куски, занятые кривыми других колонок. → (запись, номера кусков)"""
    x0 = r["x0"]; B = [(min(r["slots"][i]["band"][0] for i in q), max(r["slots"][i]["band"][1] for i in q)) for q in G]; c = np.array([float(np.median(t["c"])) + x0 for t in r["T"]])
    d = np.stack([np.maximum(np.maximum(a - c, c - b), 0) for a, b in B], 1); j = G.index(g); own = d.argmin(1) == j; free = np.ones(len(c), bool); free[list(taken)] = False
    keep = own | (free & (d[:, j] < soft[0] * max(B[j][1] - B[j][0], 1.0))); k = np.flatnonzero(keep); m = np.full(len(c), -1); m[k] = np.arange(len(k)); IJ = np.asarray(r["IJ"]).reshape(-1, 2)
    u = keep[IJ[:, 0]] & keep[IJ[:, 1]] if len(IJ) else np.zeros(0, bool); at = lambda z: [z[i] for i in k]
    return dict(r, k=len(g), T=at(r["T"]), E=at(r["E"]), B=at(r["B"]), V=r["V"][k], Q=r["Q"][k], IJ=m[IJ[u]] if len(IJ) else IJ, F=r["F"][u] if len(IJ) else r["F"], slots=[r["slots"][i] for i in g],
                wt=np.where(own, 1.0, soft[1])[k]), k


def solve(r, mods, opt=OPT):
    """куски и связи трека (`links` + r["Q"], r["y0"], r["x0"]) → [({строка: x}, уверенность)] по решениям opt["sets"] подряд; уверенность["set"] — номер решения.
    opt["split"] = [доля, вес] — колонки листа (r["slots"][…]["band"] не перекрываются) ведутся порознь: сначала строго по полосам, затем с выходом за край"""
    from .line_choice import dense_tr
    if not len(r["T"]):
        return []
    if opt.get("split") and "wt" not in r and len(r.get("slots") or []) > 1 and len(G := columns(r["slots"])) > 1:
        use = []
        for g in G:
            q, ix = column(r, g, G); z = []; solve(q, mods, dict(opt, sets=opt["sets"][:1], paths=z)); use.append({int(ix[v]) for x in z for v in x})
        return [x for a, g in enumerate(G) for x in solve(column(r, g, G, opt["split"], set().union(*(u for b, u in enumerate(use) if b != a)))[0], mods, opt)]
    m, w, h = mods; p = m.predict_proba(link_x(r))[:, 1] if len(r["IJ"]) else np.zeros(0); L = np.array([len(t["c"]) for t in r["T"]], float); out = []
    loc = lambda Q: -np.log(np.clip(h.predict_proba([loc_feats(r, i, j) for i, j in Q])[:, 1], 1e-3, 1)); sm = dict(E=np.concatenate([r["V"] * np.sqrt(w[:9]), r["Q"] * np.sqrt(w[9])], 1), L=L)
    for s, (more, over, temp) in enumerate(opt["sets"]):
        sm["T"] = temp; u = np.ones(len(p), bool) if over else r["F"][:, 34] == 0
        q = dict(r, k=r["k"] + more, IJ=r["IJ"][u], F=r["F"][u]); pq = p[u]; gate = opt.get("gate"); again = int(opt.get("pass2", 0)) if gate else 0; P0 = None; wt = r.get("wt")
        for ps in range(1 + again):
            fl, N = flow(q, pq, opt["lam"], opt["restart"], wt); P1 = identify(q, fl, N, sm, loc); P0 = P0 or P1
            P = reroute(q, P1, pq, sm, opt["lam"], opt["restart"], eta=opt["eta"], sweeps=opt["sweeps"], gate=gate); sh = {}
            for _ in range(int(opt.get("swap", 0))):
                P, z = exchange(q, P, pq, sm, opt["lam"], opt["restart"], opt["eta"])
                if not z:
                    break
                P = reroute(q, P, pq, sm, opt["lam"], opt["restart"], eta=opt["eta"], sweeps=2, gate=gate)
            if ps < again:                                                                 # поток заново: тушь, не похожая ни на одну из найденных линий, ему не награда
                C = centres(P, sm["E"], L); wt = np.interp(np.min([((sm["E"] - m) ** 2).sum(1) for m in C], 0), gate[:2], (1.0, gate[2])) if C else None
        if "paths" in opt:                                                                  # нужны только сами пути (номера кусков)
            opt["paths"].extend(P); continue
        chg = [float(1 - L[list(set(x) & set(y))].sum() / max(1, L[list(set(x) | set(y))].sum())) if x or y else 0.0 for x, y in zip(P0, P)]
        for x in P:
            for v in x:
                sh[v] = sh.get(v, 0) + 1
        out += [(dense_tr(c), dict(z, set=s)) for c, z in ((coords(q, x, sh), z) for x, z in zip(P, confidence(q, P, pq, w, chg)) if x) if len(c) >= 50]
    return out


# ---------------------------------------------------------------- вход из прода
def resolve(spec, frame_nlgx=None):
    """файл весов: имя в auto/models, путь или «oof:<каталог>» — фолд скважины (`folds.json`; незнакомая — all.pt)"""
    from .line_choice import seg_resolve
    q = seg_resolve(spec, frame_nlgx)
    return q if q and Path(q).is_file() else None


def load(path):
    import torch
    if path not in _CK:
        ck = torch.load(path, map_location="cpu", weights_only=False); net = build_net(ck["kind"]); net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["net"].items()})
        _CK[path] = (net.to("cuda" if torch.cuda.is_available() and torch.cuda.device_count() else "cpu").eval(), pickle.loads(ck["link"]), dict(OPT, **(ck.get("opt") or {})))
    return _CK[path]


def track_of(band, tr):
    """дорожка слота — с наибольшим перекрытием его шкалы; tr — {индекс: (x лево, x право)}"""
    return max(tr, key=lambda t: min(band[1], tr[t][1]) - max(band[0], tr[t][0]))


def candidates(rgb, slots, frame, lines, path, seg_path, edges_of, looks=None):
    """rgb — скан в системе трасс (выпрямленный, если у рамки есть сдвиг строк); slots — [(имя, top_y, n_rows, (x лево, x право))]; lines — Line ведения
    (новые копируются с линии того же трека); edges_of(имена) → края шкал слотов, x листа. → [(Line с .joint, {строка: x})]"""
    from . import ink_seg as IS
    if not slots or not lines:
        return []
    net, mods, opt = load(path); H, W = rgb.shape[:2]; tr = {t.index: (float(t.x_left), float(t.x_right)) for t in frame.tracks}; by, out = {}, []
    if not tr:
        return []
    for s in slots:
        by.setdefault(track_of(s[3], tr), []).append(s)
    for t in sorted(by):
        sl = by[t]; y0 = max(0, min(s[1] for s in sl) - 8); y1 = min(H, max(s[1] + s[2] for s in sl) + 8); x0 = max(0, int(tr[t][0]) - PAD); x1 = min(W, int(tr[t][1]) + PAD)
        if y1 - y0 < 64 or x1 - x0 < 64:
            continue
        P = IS.prob_map(rgb, y0, y1, x0, x1, seg_path); P = ((P[0] if P.ndim == 3 else P) * 255).astype(np.uint8); sub = rgb[y0:y0 + P.shape[0], x0:x0 + P.shape[1]]
        ED = np.array(sorted({float(v) - x0 for v in edges_of({s[0] for s in sl}) if v is not None} or {24.0, P.shape[1] - 24.0})); r = links(P, sub, ED, len(sl)); r.update(y0=y0, x0=x0, slots=[dict(band=s[3]) for s in sl])
        if not r["T"]:
            continue
        r["Q"] = embed(net, sub, r["T"])
        if looks is not None:                                                               # §6.419: вид дорожки — выбору по кускам (`auto/piece.py`)
            from .piece import looks as _lk
            looks.append(_lk(P, r["T"], r["V"], r["Q"], y0, x0, tr[t], len(sl)))
        for d, c in solve(r, mods, opt):
            ys = np.fromiter(d.keys(), np.int64, len(d)); xs = np.fromiter(d.values(), np.float64, len(d)); L = copy.copy(next((b for b in lines if b.track_index == t), lines[0]))
            L.track_index = t; L.x_center = float(np.median(xs)); L.x_lo, L.x_hi = float(xs.min()), float(xs.max()); L.y0, L.y1 = int(ys[0]), int(ys[-1]); L.row_cov = float(c["ink"]); L.joint = dict(c)
            out.append((L, d))
    return out
