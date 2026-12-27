r"""_rg_core.py — §6.411: куски линий (tracklet) из карты сети туши и их разметка по эталону. Общая часть `_rungraph.py` / `_linktest.py`.

Кусок — цепочка отрезков туши (run) в соседних строках, где у каждого отрезка один сосед сверху и один снизу; на слиянии и разделении
линий кусок кончается. Шпоры ≤ SPUR строк без продолжения выбрасываются (рваный край линии), мелкие дырки в туши закрыты до разбора."""
import numpy as np

SPUR = 4


def mask_of(P, thr, low=0.0):
    import cv2
    B = cv2.GaussianBlur(P, (3, 3), 0); M = (B >= int(round(thr * 255))).astype(np.uint8)
    if low:                                                  # гистерезис: бледная тушь (крутой быстрый ход пера) — только если касается уверенной
        n, lab = cv2.connectedComponents((B >= int(round(low * 255))).astype(np.uint8), connectivity=8); has = np.zeros(n, bool); has[np.unique(lab[M > 0])] = True; has[0] = False
        M = has[lab].astype(np.uint8)
    return cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def runs(M):
    B = np.pad(M, ((0, 0), (1, 1))).astype(np.int8); D = np.diff(B, axis=1)
    ys, xa = np.nonzero(D == 1); xb = np.nonzero(D == -1)[1] - 1
    ok = (xb - xa) >= 1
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


def tracklets(P, thr=0.5, low=0.0):
    """→ (T, arcs): T — список dict(y0, y1, c, w, a, b) в координатах карты, arcs — [(i, j)] касания концов: i кончается, j начинается сразу под ним"""
    H = P.shape[0]; ys, xa, xb = runs(mask_of(P, thr, low))
    for it in range(3):
        n = len(ys); I, J = _links(ys, xa, xb, H)
        ns, npd = np.bincount(I, minlength=n), np.bincount(J, minlength=n)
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
    order = np.lexsort((ys, tid)); cut = np.flatnonzero(np.diff(tid[order])) + 1
    T = [dict(y0=int(ys[g[0]]), y1=int(ys[g[-1]]), a=xa[g], b=xb[g], c=(xa[g] + xb[g]) / 2.0, w=(xb[g] - xa[g] + 1)) for g in np.split(order, cut)] if n else []
    return T, sorted({(int(p), int(q)) for p, q in zip(ti, tj)})


def owners(T, G, y0, x0, tol=3.0, need=0.7):
    """чей кусок: → список множеств кривых эталона, лежащих на нём ≥ need его строк (на слиянии их две и больше)"""
    out = []
    for t in T:
        s = set()
        for nm, g in G.items():
            n = h = 0
            for k in range(0, len(t["c"]), max(1, len(t["c"]) // 60)):
                x = g.get(t["y0"] + k + y0)
                n += 1
                if x is not None and t["a"][k] + x0 - tol <= x <= t["b"][k] + x0 + tol:
                    h += 1
            if h >= need * n:
                s.add(nm)
        out.append(s)
    return out


def aliens(T, own, G, y0, x0, far=12.0, need=0.9):
    """чужая тушь: кусок ничей, и у ≥ need его строк до ближайшей кривой эталона дальше far px (остальные ничьи — сомнительные)"""
    out = np.zeros(len(T), bool)
    for i, t in enumerate(T):
        if own[i]:
            continue
        k = np.arange(0, len(t["c"]), max(1, len(t["c"]) // 60)); n = 0
        for q in k:
            y = t["y0"] + int(q) + y0; n += all(g.get(y) is None or not (t["a"][q] + x0 - far <= g[y] <= t["b"][q] + x0 + far) for g in G.values())
        out[i] = n >= need * len(k)
    return out
