r"""_rg_quality.py — §6.411 (в): ПОВЕДЕНИЕ ЛИНИИ в двух повторах, без оглядки на имена.

По всей выдаче листа — прыжки > 150 px между соседними строками одного отрезка (стык отрезков и смена уровня не считаются), на 1000 строк.
По каждой кривой эталона — лучшая из кривых выдачи: доля строк эталона, до которых от выдачи ≤ 3 px на плоскости («строк на линии»); доля кривых с ≥ 0.9.
  _rg_quality.py --a NSE28 --b NSE29 [--procs 8 --limit N]      → сводка по полю+вне и сорту A, парный тест по листам; taskS/rungraph/quality_<a>_<b>.json"""
import sys, os, argparse, json, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from pathlib import Path
import numpy as np
from _segpath_var import sheet_dir, TS


def jumps(c, d):
    ys = np.array(sorted(d)); xs = np.array([d[y] for y in ys]); st = {int(s[0]) for s in c.get("segments") or []}
    j = np.flatnonzero((np.diff(ys) == 1) & (np.abs(np.diff(xs)) > 150)); return sum(int(ys[k + 1]) not in st for k in j), len(ys)


def one(job):
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _cand_ceiling import _tree
    from auto import meta as M
    path, ma, mb = job; k = sheet_dir(Path(path)); F = [next(iter(sorted((TS / "rp_lvl" / m / k).glob("*_auto.nlgx"))), None) for m in (ma, mb)]
    if None in F: return None
    G = [dense(c) for c in extract(path)["curves"] if M.mnem_root(c["name"]) != "DA"]; G = [g for g in G if len(g) >= 50]; R = []
    for f in F:
        C = [(c, dense(c)) for c in extract(str(f))["curves"] if M.mnem_root(c["name"]) != "DA"]; C = [(c, d) for c, d in C if len(d) > 50]; q = [jumps(c, d) for c, d in C]; T = [_tree(d) for _, d in C]; L = []
        for g in G:
            ys = np.array(sorted(g))[::3]; Q = np.array([[y, g[y]] for y in ys], float); L.append(max([float((t.query(Q)[0] <= 3).mean()) for t in T] or [0.]))
        R.append((sum(x[0] for x in q), sum(x[1] for x in q), L))
    return Path(path).name, R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--a", default="NSE28"); ap.add_argument("--b", default="NSE29"); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args(); t0 = time.time()
    from multiprocessing import Pool
    lst = lambda f: [l.strip() for l in (TS / f).read_text(encoding="utf-8").splitlines() if l.strip()]; SRC = {q.name: str(q) for q in Path(r"F:\nds\projects\Archive").glob("*/wlg/*.nlgx")}; N = sorted({n for f in ("tcache_sheets.txt", "outside_sheets.txt") for n in lst(f) if n in SRC}); HA = set(lst("holdoutA_sheets.txt"))
    if a.limit: N = [N[int(i)] for i in np.linspace(0, len(N) - 1, a.limit)]
    with Pool(a.procs) as p: X = [r for r in p.imap_unordered(one, [(SRC[n], a.a, a.b) for n in N]) if r]
    json.dump(X, open(TS / "rungraph" / f"quality_{a.a}_{a.b}.json", "w", encoding="utf-8"), ensure_ascii=False); rng = np.random.default_rng(0)
    for nm, S in (("поле+вне", [r for n, r in X if n not in HA]), ("сорт A", [r for n, r in X if n in HA])):
        if not S: continue
        J = [sum(r[i][0] for r in S) / max(1, sum(r[i][1] for r in S)) * 1000 for i in (0, 1)]; L = [np.array([v for r in S for v in r[i][2]]) for i in (0, 1)]
        d = np.array([np.mean(r[1][2]) - np.mean(r[0][2]) for r in S if r[0][2]]); p = float(np.mean(np.abs((rng.choice([-1, 1], size=(20000, len(d))) * d).mean(1)) >= abs(d.mean())))
        print(f"★ {nm} ({len(S)} листов, кривых эталона {len(L[0])}): прыжков > 150 px на 1000 строк {J[0]:.2f} → {J[1]:.2f}; строк на линии {L[0].mean():.3f} → {L[1].mean():.3f} (по листам {d.mean():+.4f}, p = {p:.4f}); кривых с ≥ 0.9 строк {np.mean(L[0] >= .9):.1%} → {np.mean(L[1] >= .9):.1%}, ≥ 0.7 {np.mean(L[0] >= .7):.1%} → {np.mean(L[1] >= .7):.1%}")
    print(f"листов {len(X)} из {len(N)}, {time.time() - t0:.0f} с")
