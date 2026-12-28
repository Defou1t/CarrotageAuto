r"""trace_vote.py — ГОЛОСОВАНИЕ РЕШЕНИЙ СОВМЕСТНОГО ВЕДЕНИЯ (28.12, §6.418).

`joint_trace` даёт дорожке три решения, и ошибаются они в разных местах. Линия слота выбрана (`line_choice`); в каждом решении находится самый
похожий на неё путь (≤ NEAR px хотя бы на половине её строк). Где два решения согласны между собой (≤ TOL px), линия расходится с обоими, а третье
её не поддерживает, — берётся ход двух. Участки короче MINR строк не трогаем: они прибавляют прыжки, а чистых линий — нет.
Ничего не учит и ничего не грузит; линия без двух похожих путей остаётся как была.
"""
import numpy as np

TOL, NEAR, MINR = 5.0, 3.0, 20


def vote(tr, joint, share=1.0):
    """tr — {строка: x}; joint — [(строки, x, {"set": номер решения})] листа; share — больше этой доли строк не менять (линия остаётся как была).
    → (новая {строка: x}, доля заменённых строк)"""
    if not tr or not joint:
        return tr, 0.0
    ys = np.array(sorted(tr), np.int64); b = np.array([tr[int(y)] for y in ys], np.float64); best = {}
    for jy, jx, c in joint:
        i = np.searchsorted(jy, ys); i[i >= len(jy)] = 0; v = np.where(jy[i] == ys, np.asarray(jx, float)[i], np.nan)
        with np.errstate(invalid="ignore"):
            n = int((np.abs(v - b) <= NEAR).sum())
        if n >= 0.5 * len(ys) and n > best.get(c["set"], (0,))[0]:
            best[c["set"]] = (n, v)
    P = [best[s][1] for s in sorted(best)]
    if len(P) < 2:
        return tr, 0.0
    P = np.array(P); out = b.copy(); m = np.zeros(len(ys), bool)
    with np.errstate(invalid="ignore"):
        far, held = np.abs(P - b) > TOL, np.abs(P - b) <= TOL
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                z = ~m & far[i] & far[j] & (np.abs(P[i] - P[j]) <= TOL)
                for k in range(len(P)):
                    if k not in (i, j):
                        z &= ~held[k]
                out[z] = (P[i][z] + P[j][z]) / 2; m |= z
    e = np.flatnonzero(np.diff(np.pad(m.astype(np.int8), 1))); cut = np.flatnonzero(np.diff(ys) > 1) + 1                 # участки подряд идущих строк
    for a, z in zip(e[::2], e[1::2]):
        q = [a, *cut[(cut > a) & (cut < z)].tolist(), z]
        for u, v in zip(q, q[1:]):
            if v - u < MINR:
                m[u:v] = False; out[u:v] = b[u:v]
    f = float(m.mean())
    return (tr, 0.0) if not m.any() or f > share else (dict(zip(ys.tolist(), out.tolist())), f)


def sheet(mapping, extra, curves, root, share=1.0):
    """проход по листу: mapping {имя: (Line, {строка: x})} меняется на месте; extra — `traces.extra` (пути решений — у кого Line.joint);
    curves — кривые рамки (линия берётся как запишется: строки слота, целые x, разрывы ≤ 200 — по хорде). → [{"curve", "share"}]"""
    from .line_choice import dense_tr
    J, log = [], []
    for L, tr in extra or []:
        c = getattr(L, "joint", None)
        if c is not None and len(tr):
            d = dense_tr(tr); y = np.array(sorted(d)); J.append((y, np.array([d[int(v)] for v in y]), c))
    for c in curves if J else []:
        name = c["name"]
        if name not in mapping or root(name) == "DA":
            continue
        L, tr = mapping[name]; t = c["top_y"]
        w = dense_tr({t + i: int(round(tr[t + i])) for i in range(c["n_rows"]) if (t + i) in tr})
        v, f = vote(w, J, share)
        if f > 0:
            mapping[name] = (L, {**tr, **{y: x for y, x in v.items() if x != w[y]}}); log.append({"curve": name, "share": round(f, 4)})
    return log
