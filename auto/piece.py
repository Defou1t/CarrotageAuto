r"""piece.py — §6.419: КУСКИ. Линия слота берёт верный ход другого найденного пути там, где сама ушла на чужую линию.

У верных линий совместного ведения лишнее — не потерянная тушь: в 79% таких строк верный ход уже есть среди найденных путей (решения `joint_trace`
и прежние кандидаты), просто линия на развилке выбрала другой. Окно — участок, где линия слота w и кандидат t расходятся (> NEAR px), а до и после
идут вместе (у концов линии хватает одной стороны). О каждом ходе известно: тушь сети под ним, шаги, стыки, продолжение по прямой, занят ли он
другой линией листа, кто из решений и прежних кандидатов идёт им же, и ГЛАВНОЕ — насколько куски туши под ним похожи (отпечаток сети совместного
ведения) на остальную линию вне окна. Бустинг P(ход t верен); берутся окна с P > τ без перекрытий, по убыванию P. После проходов — закон T1 ≤ T2 (`law`).
Стенд и обучение — `digitizer/rnd/_piece.py` (окна и признаки берёт отсюда).
"""
import functools
import json
import pickle
from pathlib import Path

import numpy as np

_MODELS = Path(__file__).resolve().parent / "models"
NEAR, K, MAXC, MINR, SEP, INK, JUMP, SURE = 3.0, 50, 60, 10, 8.0, 0.3, 30.0, 0.5
SIDE = ["ink", "ink30", "inkmin", "jit", "maxj", "in", "out", "pin", "pout", "occ", "sets", "main", "csets", "cold", "low", "idm", "idq", "lc", "run", "dq", "dql", "dv", "dqo", "jr", "rr", "lev"]
FEATS = [f"w_{f}" for f in SIDE] + [f"t_{f}" for f in SIDE] + [f"d_{f}" for f in SIDE] + ["n", "sep", "sepmax", "tail", "pos", "k", "t_new", "t_agree", "lines", "u_dw", "u_dt", "swap", "ord_in", "ord_out", "ord", "ord_near"]
_CACHE = {}


def arr(ys, xs, y0, n):
    a = np.full(n, np.nan, np.float32); k = np.asarray(ys, np.int64) - y0; m = (k >= 0) & (k < n)
    a[k[m]] = np.asarray(xs, np.float32)[m]
    return a


def name_key(n):
    """имя слота без приставки и номера замера: «BKZ_GZ11 DA1» → GZ1, «T21 …» → T2, «SP1» → SP"""
    w = n.split()[0].split("_")[-1]
    return w[:-1] if len(w) > 2 and w[-1].isdigit() else w


def looks(P, T, V, Q, y0, x0, band, k):
    """вид дорожки: карта сети туши P (uint8, строка 0 = y0, столбец 0 = x0), куски туши T, их ручные числа V и отпечатки Q; band — края дорожки; k — слотов"""
    R = np.full(P.shape, -1, np.int16 if len(T) < 32000 else np.int32)
    for j, t in enumerate(T):
        for y, (a, b) in enumerate(zip(t["a"], t["b"]), t["y0"]):
            if 0 <= y < P.shape[0]:
                R[y, max(0, a - 1):b + 2] = j
    V = np.asarray(V, np.float32).reshape(-1, 9); V = V / np.maximum(V.std(0), 1e-6) if len(V) else V
    E = np.concatenate([np.asarray(Q, np.float32).reshape(-1, 64), V], 1) if len(T) else np.zeros((1, 73), np.float32)
    return dict(P=P, R=R, E=E, y0=int(y0), x0=int(x0), band=(float(band[0]), float(band[1])), k=int(k))


def route(lk, X, r, y0):
    """номер куска туши под ходом X на строках r (−1 — вне туши); строка 0 хода = y0 листа"""
    R = lk["R"]; x = X[r]; y = r + y0 - lk["y0"]; q = ~np.isnan(x) & (y >= 0) & (y < R.shape[0]); o = np.full(len(r), -1)
    xx = np.round(x[q]).astype(np.int64) - lk["x0"]; i = (xx >= 0) & (xx < R.shape[1]); v = np.full(len(xx), -1); v[i] = R[y[q][i], xx[i]]; o[q] = v
    return o


def line_of(W, y0, lk):
    """линия листа с накопленным видом: W — массив x (строка 0 = y0), cE, cN — суммы вида кусков под ней и число строк на туши"""
    n = len(W); sw = route(lk, W, np.arange(n), y0); q = sw >= 0; cE = np.zeros((n + 1, lk["E"].shape[1])); cE[1:][q] = lk["E"][sw[q]]; cN = np.zeros(n + 1); cN[1:] = np.cumsum(q)
    return dict(W=W, y0=y0, lk=lk, cE=np.cumsum(cE, 0), cN=cN)


def look_but(l, a, b, least=50):
    """средний вид линии l вне строк листа [a, b) (None — туши под ней мало)"""
    n = len(l["W"]); u, v = min(max(a - l["y0"], 0), n), min(max(b - l["y0"], 0), n); m = l["cN"][u] + l["cN"][-1] - l["cN"][v]
    return (l["cE"][u] + l["cE"][-1] - l["cE"][v]) / m if m >= least else None


def _steps(x):
    """по строкам: |шаг| и |вторая разность через 3 строки| (NaN — нет данных) — дрожание линии"""
    d = np.full(len(x), np.nan); r = d.copy()
    if len(x) > 7:
        d[1:] = np.abs(np.diff(x)); r[3:-3] = np.abs(x[:-6] - 2 * x[3:-3] + x[6:])
    return d, r


def _cum(v):
    """накопленные сумма и число (без NaN)"""
    q = ~np.isnan(v); return np.pad(np.cumsum(np.where(q, v, 0.)), (1, 0)), np.pad(np.cumsum(q), (1, 0))


def windows(W, C, k=6, minlen=5):
    """окна, где |C − W| > NEAR (разрыв ≤ 2 строк), а рядом ≥ k/2 из k строк вместе; у концов линии хватает одной стороны → [(a, b включительно, хвост)]"""
    has = ~np.isnan(C) & ~np.isnan(W); far = has & (np.abs(np.where(has, C - W, 0)) > NEAR); ag = has & ~far
    if ag.sum() < 50 or not far.any():
        return []
    e = np.flatnonzero(np.diff(np.pad(far.astype(np.int8), 1))); R = []
    for a, b in zip(e[::2], e[1::2] - 1):
        if R and a - R[-1][1] <= 2:
            R[-1][1] = b
        else:
            R.append([a, b])
    h = np.flatnonzero(has); lo, hi = h[0], h[-1]; out = []
    for a, b in R:
        if b - a + 1 < minlen:
            continue
        pre, post = ag[max(0, a - k):a].sum() >= k // 2, ag[b + 1:b + 1 + k].sum() >= k // 2
        if pre and post:
            out.append((a, b, 0))
        elif (pre and b >= hi - 5) or (post and a <= lo + 5):
            out.append((a, b, 1))
    return out


def side(X, a, b, W0, lk, y0):
    """признаки хода X на [a, b]: тушь сети, шаги, стык с линией W0 до и после, продолжение по прямой"""
    P, py, px = lk["P"], lk["y0"] - y0, lk["x0"]
    x = X[a:b + 1]; r = np.flatnonzero(~np.isnan(x)); xs = x[r]; r = r + a; yy = r - py; xx = np.round(xs).astype(np.int64) - px
    ins = (yy >= 0) & (yy < P.shape[0]) & (xx >= 1) & (xx < P.shape[1] - 1); v = np.zeros(len(r), np.float32); yi, xi = yy[ins], xx[ins]
    v[ins] = np.max([P[yi, xi - 1], P[yi, xi], P[yi, xi + 1]], 0) / 255.
    dx = np.abs(np.diff(xs)) if len(xs) > 1 else np.zeros(1); w_ = min(15, len(v)); mv = np.convolve(v, np.ones(w_) / w_, "valid")
    f = [float(v.mean()), float((v > .3).mean()), float(mv.min()), float(dx.mean()), float(dx.max())]; pre = W0[max(0, a - 12):a]; post = W0[b + 1:b + 13]
    f += [float(abs(xs[0] - pre[-1])) if len(pre) and not np.isnan(pre[-1]) else np.nan, float(abs(xs[-1] - post[0])) if len(post) and not np.isnan(post[0]) else np.nan]
    m = min(10, len(xs)); s = np.arange(1, m + 1)
    f += [float(np.mean(np.abs(xs[:m] - (pre[-1] + (pre[-1] - pre[0]) / max(1, len(pre) - 1) * s)))) if len(pre) >= 6 and not np.isnan(pre[[0, -1]]).any() else np.nan,
          float(np.mean(np.abs(xs[::-1][:m] - (post[0] - (post[-1] - post[0]) / max(1, len(post) - 1) * s)))) if len(post) >= 6 and not np.isnan(post[[0, -1]]).any() else np.nan]
    return f


def line_windows(me, cands, others):
    """me — линия слота (`line_of`), others — остальные линии листа; cands — [(строки, x, номер решения или −1, уверенность)]
    → [(a, b, x хода на [a, b], признаки, новый прыжок, px)]"""
    W, y0, lk = me["W"], me["y0"], me["lk"]; n = len(W); lap = [o for o in others if o["y0"] < y0 + n and o["y0"] + len(o["W"]) > y0]; oth = [arr(np.arange(o["y0"], o["y0"] + len(o["W"])), o["W"], y0, n) for o in lap]
    sg = [np.where(np.isnan(q) | np.isnan(W), 0, np.sign(W - q)) for q in oth]; cS = [np.pad(np.cumsum(v), (1, 0)) for v in sg]; cM = [np.pad(np.cumsum(v != 0), (1, 0)) for v in sg]      # кто левее — сумма знаков
    same = [o for o in others if o["lk"] is lk]; C, S, CF = [], [], []; near = lambda A, B: np.abs(np.nan_to_num(A - B, nan=1e9)) <= NEAR
    for ys, xs, s, cf in cands:
        c = arr(ys, xs, y0, n)
        if int(near(c, W).sum()) >= 50:
            C.append(c); S.append(s); CF.append(cf)
    if not C:
        return []
    C, S = np.stack(C), np.array(S); js = S >= 0; ag = near(C, W); cum = np.pad(np.cumsum(ag, 1), ((0, 0), (1, 0))); tot = cum[:, -1]; nw = int((~np.isnan(W)).sum())
    main = [int(np.argmax(np.where(S == q, tot, -1))) for q in sorted(set(S[js].tolist()))]                      # путь каждого решения, самый похожий на линию
    E, cE, cN = lk["E"], me["cE"], me["cN"]; cJ, cR, cX, cQ = (_cum(v) for v in (*_steps(W.astype(float)), W.astype(float), W.astype(float) ** 2))
    out_ = lambda c, a, b: (c[0][a] + c[0][-1] - c[0][b]) / m if (m := c[1][a] + c[1][-1] - c[1][b]) >= 50 else np.nan      # среднее линии вне [a, b)
    seen, out = set(), []
    for ci in np.argsort(-(tot + js * n), kind="stable")[:MAXC]:                                                 # сперва решения, затем самые похожие
        T = C[ci]
        for a, b, tail in windows(W, T):
            if b - a + 1 < MINR:
                continue
            q4 = (b - a) // 4; key = (a // 4, b // 4, *(int(np.nan_to_num(T[q], nan=-1)) // 4 for q in (a + q4, (a + b) // 2, b - q4)))
            if key in seen:
                continue
            seen.add(key); D = np.abs(T[a:b + 1] - W[a:b + 1]); ix = np.unique(np.linspace(a, b, min(60, b - a + 1)).astype(int)); ht = ~np.isnan(T[ix])
            if not np.nanmedian(D) > SEP or ht.sum() < 3 or (~np.isnan(D)).sum() < 3:
                continue
            st = side(T, a, b, W, lk, y0)
            if st[0] < INK:
                continue
            sub = C[:, ix]; onW = near(sub, W[ix]).mean(1) >= .8; onT = near(sub[:, ht], T[ix][ht]).mean(1) >= .8
            la, rb = max(0, a - K), min(n, b + 1 + K); cond = np.ones(len(C), bool)                              # вошли и вышли вместе с линией
            if a - la >= 10:
                cond &= (cum[:, a] - cum[:, la]) >= .6 * (a - la)
            if rb - b - 1 >= 10:
                cond &= (cum[:, rb] - cum[:, b + 1]) >= .6 * (rb - b - 1)
            la2, rb2 = max(0, a - 10), min(n, b + 11); id0 = look_but(me, y0 + a - 10, y0 + b + 11); ido = [v for v in (look_but(o, y0 + a - 10, y0 + b + 11) for o in same) if v is not None]      # вид линий вне окна
            l0, r0 = max(0, a - 400), min(n, b + 401); nl = cN[la2] - cN[l0] + cN[r0] - cN[rb2]; id1 = (cE[la2] - cE[l0] + cE[r0] - cE[rb2]) / nl if nl >= 20 else None
            j0, r0_, m0 = out_(cJ, la2, rb2), out_(cR, la2, rb2), out_(cX, la2, rb2); s0 = np.sqrt(max(0., out_(cQ, la2, rb2) - m0 ** 2)) if not np.isnan(m0) else np.nan      # дрожание и место линии вне окна
            nc = int((cond & ~js).sum()); fs, es = [], []; occ = [[float(near(q[ix], X[ix]).mean()) for q in oth] for X in (W, T)]
            for X, on, oc in ((W, onW, occ[0]), (T, onT, occ[1])):
                v = list(st) if X is T else side(X, a, b, W, lk, y0); cj = [CF[q] for q in np.flatnonzero(on & js)]
                v += [max(oc, default=0.), len(set(S[on & js].tolist())), sum(bool(on[m]) for m in main),
                      len(set(S[on & js & cond].tolist())), int((on & ~js & cond).sum()) / nc if nc else np.nan]
                v += [max((c[q] for c in cj), default=np.nan) for q in ("low", "idm", "idq", "lc")]
                rr = route(lk, X, ix, y0); rr = rr[rr >= 0]; e = E[rr].mean(0) if len(rr) else None
                v += [len(rr) / len(ix), *(float(((e[:64] - i_[:64]) ** 2).sum()) if e is not None and i_ is not None else np.nan for i_ in (id0, id1)),
                      float(((e[64:] - id0[64:]) ** 2).mean()) if e is not None and id0 is not None else np.nan,
                      min(float(((e[:64] - i_[:64]) ** 2).sum()) for i_ in ido) if e is not None and ido else np.nan]      # …и до самой похожей другой линии дорожки
                sj, sr = _steps(X[a:b + 1].astype(float)); lr = lambda q, o: float(abs(np.log((np.nanmean(q) + .2) / (o + .2)))) if (~np.isnan(q)).any() and not np.isnan(o) else np.nan
                v += [lr(sj, j0), lr(sr, r0_), float(abs(np.nanmean(X[a:b + 1]) - m0) / (s0 + 10.)) if not np.isnan(m0) else np.nan]
                fs.append(v); es.append(e)
            fw, ft = np.array(fs[0], np.float32), np.array(fs[1], np.float32)
            U = [np.nan] * 7                                                                                      # ход t занят линией u — обмен: вид обоих ходов против u и порядок «кто левее»
            if occ[1] and max(occ[1]) >= .5:
                j = int(np.argmax(occ[1])); iu = look_but(lap[j], y0 + a - 10, y0 + b + 11) if lap[j]["lk"] is lk else None
                if iu is not None and es[0] is not None and es[1] is not None:
                    U[0], U[1] = (float(((e[:64] - iu[:64]) ** 2).sum()) for e in es); U[2] = fs[0][SIDE.index("dq")] + U[1] - fs[1][SIDE.index("dq")] - U[0]
                c1, c2 = cS[j], cM[j]; mi, mo, mn = c2[b + 1] - c2[a], c2[a] + c2[-1] - c2[b + 1], c2[a] - c2[l0] + c2[r0] - c2[b + 1]
                U[3] = (c1[b + 1] - c1[a]) / mi if mi else np.nan; U[4] = (c1[a] + c1[-1] - c1[b + 1]) / mo if mo >= 50 else np.nan; U[5] = U[3] * U[4]; U[6] = U[3] * (c1[a] - c1[l0] + c1[r0] - c1[b + 1]) / mn if mn >= 20 else np.nan
            x = np.concatenate([fw, ft, ft - fw, [b - a + 1, np.nanmedian(D), np.nanmax(D), tail, (a + b) / 2 / n, lk["k"], bool(js[ci]), tot[ci] / nw, len(oth) + 1], U]).astype(np.float32)
            j1, j0 = max_jump(W, T, a, b), max_jump(W, W, a, b); out.append((int(a), int(b), T[a:b + 1].copy(), x, j1 if j1 > j0 + 5 else 0.))
    return out


def max_jump(W, X, a, b):
    """наибольший шаг соседних строк на [a − 1, b + 1], если на [a, b] линия идёт ходом X"""
    v = np.concatenate([W[max(0, a - 1):a], X[a:b + 1], W[b + 1:b + 2]]); d = np.abs(np.diff(v)); d = d[~np.isnan(d)]
    return float(d.max()) if len(d) else 0.


def take(wins, P, tau, jump=JUMP, price=0.):
    """окна к замене без перекрытий — расписание с наибольшим ожидаемым выигрышем Σ длина·P, где P — прогноз доли строк окна, которые избавятся от лишнего.
    Берутся только P > tau; новый прыжок > jump (которого не было на этом месте) стоит price строк и допустим при P > SURE; price = 0 — не допустим → номера окон"""
    q = sorted((i for i, w in enumerate(wins) if P[i] > tau and (w[4] <= jump or price and P[i] > SURE and (w[1] - w[0] + 1) * P[i] > price)), key=lambda i: wins[i][1])
    if not q:
        return q
    a, b = (np.array([wins[i][k] for i in q]) for k in (0, 1)); v = (b - a + 1) * np.array([float(P[i]) for i in q]) - np.array([price if wins[i][4] > jump else 0. for i in q]); p = np.searchsorted(b, a, "left")      # p — сколько окон кончаются раньше, чем начинается это
    best = np.zeros(len(q) + 1)
    for j in range(len(q)):
        best[j + 1] = max(best[j], v[j] + best[p[j]])
    t, j = [], len(q)
    while j:
        if best[j] > best[j - 1]:
            t.append(q[j - 1]); j = int(p[j - 1])
        else:
            j -= 1
    return t[::-1]


def swaps(WS, lines, tol=15, part=.8):
    """обмены: окно i линии k, где ход t — это линия m, и окно j линии m на тех же строках (± tol), где её ход t — это линия k → [((k, i), (m, j))]"""
    out, o_ = [], FEATS.index("t_occ"); q = {k: [i for i, w in enumerate(ws) if w[3][o_] >= part] for k, ws in WS.items()}; ks = [k for k in WS if q[k]]
    R = {k: np.array([[WS[k][i][0] + lines[k][1], WS[k][i][1] + lines[k][1]] for i in q[k]]) for k in ks}
    @functools.cache
    def on(k, i, m):                                                      # ход окна i линии k идёт по линии m
        a, b, T, _, _ = WS[k][i]; M, y = lines[m]; r = np.arange(a, b + 1) + lines[k][1] - y; g = (r >= 0) & (r < len(M)) & ~np.isnan(T); v = M[r[g]] - T[g]
        return g.any() and np.nansum(np.abs(np.nan_to_num(v, nan=1e9)) <= NEAR) >= part * g.sum()
    for n, k in enumerate(ks):
        for m in ks[n + 1:]:
            d = np.abs(R[k][:, None] - R[m][None]).max(2); used = set()
            for x, y in sorted(zip(*np.nonzero(d <= tol)), key=lambda z: d[z]):
                if ("k", x) in used or ("m", y) in used or not on(k, q[k][x], m) or not on(m, q[m][y], k):
                    continue
                used |= {("k", x), ("m", y)}; out.append(((k, q[k][x]), (m, q[m][y])))
    return out


def look_of(LK, W):
    """вид дорожки, чья середина ближе к линии"""
    x = float(np.nanmedian(W))
    return min(LK, key=lambda q: abs((q["band"][0] + q["band"][1]) / 2 - x))


def sheet(lines, cands, LK, clf, tau, jump=JUMP, price=0., pair=True):
    """lines — {имя: (массив x, y0)}; cands — [(строки, x, номер решения или −1, уверенность)] листа; LK — виды дорожек; clf — модель
    → ({имя: новый массив}, журнал). Линии листа берутся как были: замены одной не меняют признаков другой."""
    out, log = {}, []
    if not LK:
        return out, log
    LN = {k: line_of(W, y0, look_of(LK, W)) for k, (W, y0) in lines.items()}
    WS = {k: line_windows(LN[k], cands, [l for q, l in LN.items() if q != k]) for k in lines}
    if not any(WS.values()):
        return out, log
    PA = clf.predict(np.stack([w[3] for ws in WS.values() for w in ws])); PS, at = {}, 0
    for k, ws in WS.items():
        PS[k] = PA[at:at + len(ws)].astype(float); at += len(ws)
    for (k, i), (m, j) in (swaps(WS, lines) if pair else []):             # обмен двух линий — одно решение: оба хода верны или оба нет
        PS[k][i] = PS[m][j] = (PS[k][i] + PS[m][j]) / 2
    for k, (W, y0) in lines.items():
        ws, P = WS[k], PS[k]; t = take(ws, P, tau, jump, price)
        if not t:
            continue
        N = W.copy()
        for i in t:
            a, b, T, _, _ = ws[i]; q = ~np.isnan(T); N[a:b + 1][q] = T[q]; log.append({"curve": k, "a": a + y0, "b": b + y0, "p": round(float(P[i]), 4)})
        out[k] = N
    return out, log


def law(lines, LK, least=-0.3, grow=300.):
    """T1 ≤ T2 — физика (пробег ко второму приёмнику не короче; в эталоне 100% строк): участки, где наша T1 правее T2 (≥ MINR строк по > SEP px), меняются ходами.
    Не меняем, если перевёрнуто больше половины общих строк, против вид кусков (кривые с этими именами на деле другие и пересекаются законно) или шаг какой-то из
    линий на границе участка вырастает больше чем на grow px (одна из них здесь не на T1 / T2, а на третьей) → ({имя: массив}, журнал)"""
    out, log = {}, []; P = [(a, b) for a in lines for b in lines if (name_key(a), name_key(b)) == ("T1", "T2")]
    if not P or not LK:
        return out, log
    for a, b in P:
        (A, ya), (B, yb) = lines[a], lines[b]; lk = look_of(LK, A); lo, hi = max(ya, yb), min(ya + len(A), yb + len(B)); s_ = lambda y: slice(lo - y, hi - y)
        if lk is not look_of(LK, B) or hi - lo < 100:
            continue
        u, v = A[s_(ya)].copy(), B[s_(yb)].copy(); d = np.nan_to_num(u - v); bad = d > SEP; both = ~np.isnan(u) & ~np.isnan(v)
        e = np.flatnonzero(np.diff(np.pad((d > 0).astype(np.int8), 1))); runs = [(p, q) for p, q in zip(e[::2], e[1::2]) if bad[p:q].sum() >= MINR]
        if not runs or bad.sum() > .5 * both.sum():
            continue
        r = np.arange(hi - lo); keep = np.ones(hi - lo, bool); see = lambda X, m: [int(q) for q in route(lk, X, r[m], lo) if q >= 0]; E = lk["E"][:, :64]
        for p, q in runs:
            keep[p:q] = False
        la, lb = ([*see(X, keep)] for X in (u, v))
        for p, q in runs:
            m = np.zeros(hi - lo, bool); m[p:q] = True; ea, eb = see(u, m), see(v, m); g = 0.
            if min(len(la), len(lb)) >= 50 and min(len(ea), len(eb)) >= 5:
                L = [E[k].mean(0) for k in (la, lb, ea, eb)]; f = lambda x, y: float(((x - y) ** 2).sum()); g = f(L[2], L[0]) + f(L[3], L[1]) - f(L[2], L[1]) - f(L[3], L[0])
            st = lambda X, Y, i: float(np.nan_to_num(abs(X[i] - Y[i - 1]))) if 0 < i < hi - lo else 0.                          # шаг через строку i: до неё — ход Y, с неё — ход X
            new = max(st(v, u, p) - st(u, u, p), st(u, v, q) - st(u, u, q), st(u, v, p) - st(v, v, p), st(v, u, q) - st(v, v, q))
            if g > least and new <= grow:
                t = u[p:q].copy(); u[p:q] = v[p:q]; v[p:q] = t; log.append({"curve": a, "with": b, "a": int(p + lo), "b": int(q + lo - 1), "gain": round(g, 3), "law": 1})
        if any(l["curve"] == a and l["with"] == b for l in log):
            A, B = A.copy(), B.copy(); A[s_(ya)] = u; B[s_(yb)] = v; out[a], out[b] = A, B
    return out, log


def resolve(spec, sheet=None):
    """модель: имя в auto/models, путь или «oof:<каталог>» — фолд листа (`piece_folds.json`; иначе `piece_all.pkl`)"""
    if not spec:
        return None
    if spec.startswith("oof:"):
        d = Path(spec[4:]); fj = str(d / "piece_folds.json")
        if fj not in _CACHE:
            _CACHE[fj] = json.loads(Path(fj).read_text(encoding="utf-8"))
        k = _CACHE[fj].get(sheet); q = d / (f"piece_f{k}.pkl" if k is not None else "piece_all.pkl")
    else:
        q = Path(spec) if Path(spec).is_absolute() else _MODELS / spec
    return str(q) if q.is_file() else None


def load(path):
    if path not in _CACHE:
        with open(path, "rb") as h:
            _CACHE[path] = pickle.load(h)
    return _CACHE[path]
