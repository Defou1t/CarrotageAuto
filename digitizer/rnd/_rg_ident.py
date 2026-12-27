r"""_rg_ident.py — §6.411: СКВОЗНОЕ ОПОЗНАНИЕ ЛИНИЙ. Поток дал K единиц, идущих по кускам; на общих кусках (слияние) неизвестно, кто куда.
Вместо решения на каждом слиянии по отдельности — разметка всего трека: у каждой из K линий один «отпечаток» сверху донизу (EM: отпечатки ↔
разметка цепочек; разметка — лучевой поиск по перестановкам меток на слияниях, цена = несходство цепочки с отпечатком + цена местного перехода).
"""
import heapq
from itertools import permutations
import numpy as np

BIN = 25


def chains(r, fl, N):
    """поток → цепочки (по одной единице) и узлы-слияния. → (C: список списков кусков, ev: [(ключ, узел, входы, выходы)]), вход/выход — номер цепочки"""
    T = r["T"]; out, inn, st = {}, {}, []
    for i, j, m in fl:
        if i == -1: st += [j] * m
        else: out.setdefault(i, []).extend([j] * m)
    key = lambda v: (T[v]["y0"], 1) if v < N else ((v - N) * BIN, 0)
    cnt = {}
    for j in st: cnt[j] = cnt.get(j, 0) + 1
    for i, L in out.items():
        for j in L:
            if j >= 0: cnt[j] = cnt.get(j, 0) + 1
    C, ev, at = [], [], {}
    for j in st: C.append([]); at.setdefault(j, []).append(len(C) - 1)
    hp = [(key(j), j) for j in at]; heapq.heapify(hp); done = set(); first = {k: k for k in range(len(C))}
    while hp:
        _, v = heapq.heappop(hp)
        if v in done or v not in at: continue
        done.add(v); ks = at.pop(v); go = out.get(v, [])
        if len(ks) == 1:
            if v < N: C[ks[0]].append(v)
            if go and go[0] >= 0: at.setdefault(go[0], []).append(ks[0]); heapq.heappush(hp, (key(go[0]), go[0]))
            continue
        new = []
        for j in go:                                                    # слияние: у каждого выхода — новая цепочка
            C.append([]); new.append(len(C) - 1)
            if j >= 0: at.setdefault(j, []).append(len(C) - 1); heapq.heappush(hp, (key(j), j))
        ev.append((key(v), v, ks, new))
    return C, ev, len(st)


def identify(r, fl, N, sim, loc, iters=6, beam=200, seeds=4, w_id=1.0, w_loc=1.0, cap=400.0):
    """sim: dict(E — матрица отпечатков кусков (N × d), L — веса (строки), T — температура); loc([(вход-кусок, выход-кусок)]) → цены местных переходов.
    → K путей (списки кусков, общие куски входят в каждый путь, прошедший через них)"""
    C, ev, K = chains(r, fl, N); E, LN = sim["E"], sim["L"]; nC = len(C)
    if K <= 1 or not ev:
        P = [list(C[k]) for k in range(K)]
        for _, v, ks, new in ev:
            for a, b in zip(ks, new): P[a] += ([v] if v < N else []) + C[b]
        return P
    w = np.array([sum(LN[v] for v in c) for c in C]); F = np.stack([(np.sum([E[v] * LN[v] for v in c], 0) / max(w[k], 1e-6)) if c else np.zeros(E.shape[1]) for k, c in enumerate(C)]); we = np.minimum(w, cap) / sim["T"]
    want = sorted({(C[x][-1], C[y][0]) for _, _, ks, new in ev for x in ks for y in new if C[x] and C[y]}); lv = dict(zip(want, loc(want))) if want else {}
    lc = [w_loc * np.array([[lv[(C[x][-1], C[y][0])] if C[x] and C[y] else 1.0 for y in new] for x in ks]) for _, _, ks, new in ev]

    def decode(MU):
        D = w_id * we[:, None] * ((F[:, None] - MU[None]) ** 2).sum(-1)                         # цепочка × метка
        from scipy.optimize import linear_sum_assignment as lsa
        B = [(0.0, {}, ())]; ini = list(range(K)); r0, c0 = D[ini], None; S = []
        if K <= 5:
            for p in permutations(range(K)): S.append((float(sum(r0[a, p[a]] for a in range(K))), p))
        else:
            _, p = lsa(r0); S = [(float(sum(r0[a, p[a]] for a in range(K))), tuple(p))]
            for a in range(K):
                for b in range(a + 1, K):
                    q = list(p); q[a], q[b] = q[b], q[a]; S.append((float(sum(r0[x, q[x]] for x in range(K))), tuple(q)))
        S = sorted(S)[:beam]; B = [(c, {k: p[k] for k in range(K)}, None) for c, p in S]; hist = []
        for (_, v, ks, new), M in zip(ev, lc):
            nb = {}; m = len(ks); PM = list(permutations(range(m))) if m <= 4 else None
            for h, (c, act, _) in enumerate(B):
                lab = [act[x] for x in ks]; base = {x: l for x, l in act.items() if x not in ks}
                if PM is None:
                    q = M + D[np.ix_(new, lab)].T; _, z = lsa(q); cand = [tuple(z)]
                else: cand = PM
                for z in cand:
                    s = c + sum(M[a, z[a]] + D[new[z[a]], lab[a]] for a in range(m)); g = dict(base); g.update({new[z[a]]: lab[a] for a in range(m)}); k = tuple(sorted(g.items()))
                    if k not in nb or s < nb[k][0]: nb[k] = (s, g, (h, z))
            nx = sorted(nb.values(), key=lambda t: t[0])[:beam]; hist.append(nx); B = nx
        # обратный ход
        z = 0; Z = []; 
        for t in range(len(ev) - 1, -1, -1):
            h, p = hist[t][z][2]; Z.append(p); z = h
        lab0 = S[z][1]; return B[0][0], lab0, Z[::-1]

    def spread(lab0, Z):
        lab = np.full(nC, -1); lab[:K] = lab0; P = {l: [] for l in range(K)}
        for k in range(K): P[lab0[k]] += C[k]
        for (_, v, ks, new), p in zip(ev, Z):
            for a, x in enumerate(ks):
                y = new[p[a]]; lab[y] = lab[x]; P[lab[x]] += ([v] if v < N else []) + C[y]
        return lab, P
    rng = np.random.default_rng(0); best = None; big = np.flatnonzero(w >= np.quantile(w[w > 0], .3)) if (w > 0).any() else np.arange(nC)
    for sd in range(seeds):
        if sd == 0:                                                     # начало 1: только местные переходы
            MU = np.zeros((K, F.shape[1])); c, l0, Z = decode(MU)
        else:                                                           # остальные: k-средних++ по цепочкам
            q = [int(rng.choice(big, p=w[big] / w[big].sum()))]
            for _ in range(K - 1):
                d = np.min([((F[big] - F[x]) ** 2).sum(-1) for x in q], 0) * np.minimum(w[big], cap) + 1e-9; q.append(int(rng.choice(big, p=d / d.sum())))
            MU = F[q].copy(); c, l0, Z = decode(MU)
        prev = None
        for it in range(iters):
            lab, _ = spread(l0, Z); MU = np.stack([np.average(F[lab == l], axis=0, weights=np.minimum(w[lab == l], cap) + 1e-6) if (lab == l).any() else F.mean(0) for l in range(K)]); c, l0, Z = decode(MU)
            if prev is not None and abs(prev - c) < 1e-6: break
            prev = c
        if best is None or c < best[0]: best = (c, l0, Z)
    _, P = spread(best[1], best[2])
    return [P[l] for l in range(K)]


def reroute(r, P, q, sim, lam, restart, eta=1.0, sweeps=3, cap=400.0, share=0.02):
    """поочерёдное перепроведение: линия снимается и ведётся заново лучшим путём по графу кусков (динамика по DAG): награда — строки туши плюс
    сходство с её отпечатком против отпечатков остальных; кусок, занятый другой линией, награды не даёт (слияние разрешено, выгоды нет)"""
    T, E, L = r["T"], sim["E"], sim["L"]; N, K = len(T), len(P); Y0 = np.array([t["y0"] for t in T]); Y1 = np.array([t["y1"] for t in T]); od = np.argsort(Y0, kind="stable"); oe = np.argsort(Y1, kind="stable")
    ink = L * np.array([.5 * (e["p"] + b["p"]) for e, b in zip(r["E"], r["B"])]); inl = [[] for _ in range(N)]; w = np.minimum(L, cap) / sim["T"]
    for (i, j), c in zip(r["IJ"], lam * -np.log(np.clip(q, 1e-4, 1))): inl[int(j)].append((int(i), float(c)))
    P = [list(x) for x in P]
    for sw in range(sweeps):
        use = np.zeros(N, int); ch = False
        for x in P: use[x] += 1
        MU = np.full((K, E.shape[1]), np.nan)
        for l, x in enumerate(P):
            v = [i for i in x if use[i] == 1 and L[i] >= 10] or list(x)
            if v: MU[l] = np.average(E[v], axis=0, weights=np.minimum(L[v], cap))
        D = np.stack([((E - m) ** 2).sum(1) if not np.isnan(m).any() else np.full(N, 9.) for m in MU], 1)
        for l in np.argsort([ink[x].sum() if x else 0 for x in P]):
            use[P[l]] -= 1; ot = np.delete(D, l, 1); id_ = (ot.min(1) - D[:, l]) if K > 1 else np.zeros(N); R = np.where(use > 0, -share * L, ink + eta * np.clip(w * id_, -1.5 * L, 1.5 * L)); S = np.empty(N); bk = np.full(N, -1); best, bi, z = 0.0, -1, 0
            for i in od.tolist():
                while z < N and Y1[oe[z]] < Y0[i]:                        # лучший путь, законченный выше (через разрыв)
                    k = oe[z]; z += 1
                    if S[k] > best: best, bi = S[k], k
                s, b = 0.0, -1
                if bi >= 0 and best - lam * restart > s: s, b = best - lam * restart, bi
                for j, c in inl[i]:
                    if S[j] - c > s and Y0[j] < Y0[i]: s, b = S[j] - c, j
                S[i] = s + R[i]; bk[i] = b
            i = int(np.argmax(S)); x = []
            while i >= 0: x.append(int(i)); i = bk[i]
            x = x[::-1]; ch |= x != P[l]; P[l] = x; use[x] += 1
        if not ch: break
    return P
