r"""_vote_check.py — §6.418: голосование решений (`auto.trace_vote.vote`) поверх готовой выдачи повтора: по каждой кривой — лишнее, верна ли своим именем / любой кривой
эталона, прыжки — до и после. Пути — `rungraph/all/paths/<name>`; листы без них пропускаются (в проде пути есть у всех).
  _vote_check.py --mode NSE30 --name rn34x [--skip список.txt] [--only список.txt] [--procs 6] [--dump файл.pkl]
"""
import sys, argparse, pickle, os, time; from pathlib import Path; sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from multiprocessing import Pool
import numpy as np
TS = Path(r"F:/nds/output/taskS")


def one(job):
    n, mode, name = job
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _cand_ceiling import _tree
    from _line_choice_scan import honest_d
    from _rg_events import src
    from _segpath_var import sheet_dir
    from auto import meta as M, trace_vote as TV
    s = src()[n]; dn = sheet_dir(s); f = next(iter(sorted((TS / "rp_lvl" / mode / dn).glob("*_auto.nlgx"))), None); J = []
    for i in range(8):
        e = TS / "rungraph/all/paths" / name / f"{dn}__t{i}.pkl"
        if e.exists():
            r = pickle.load(open(e, "rb")); J += [(ys, xs, c) for (ys, xs), c in zip(r["paths"], r["conf"])]
    if f is None or not J: return n, None, None
    def cur(p):
        d = {c["name"]: dense(c) for c in extract(str(p))["curves"] if M.mnem_root(c["name"]) != "DA"}; return {k: v for k, v in d.items() if len(v) >= 50}
    G, O = cur(s), cur(f); TG = {k: _tree(g) for k, g in G.items()}; out = []
    SG = {k: np.array([(y, g[y]) for y in sorted(g)[:: max(1, len(g) // 300)]], float) for k, g in G.items()}
    def look(d, own):
        ys = np.array(sorted(d)); xs = np.array([d[int(y)] for y in ys], float); xy = np.stack([ys, xs], 1).astype(float); hon, t = {}, _tree(d); ok = False
        for k, g in G.items():
            if np.median(t.query(SG[k], distance_upper_bound=30.0)[0]) > 6: continue                    # эталон далеко от линии — заведомо не та кривая
            if honest_d(d, t, g, TG[k])[0]:
                hon[k] = float((TG[k].query(xy, distance_upper_bound=11.0)[0] > 10).mean()); ok |= k == own
        return ok, hon, int((np.abs(np.diff(xs))[np.diff(ys) == 1] > 150).sum()), len(ys)
    for k, d in O.items():
        a = look(d, k); v, fr = TV.vote(d, J); out.append((k, a, look(v, k) if fr > 0 else a, fr))
    return n, out, sorted(G)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="NSE30"); ap.add_argument("--name", default="rn34x"); ap.add_argument("--skip", default=""); ap.add_argument("--only", default=""); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--dump", default=""); a = ap.parse_args()
    from _segpath_var import sheet_dir
    from _rg_events import src
    lst = lambda f: {l.strip() for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()} if f else set()
    RP = TS / "rp_lvl" / a.mode; have = {e.name for e in os.scandir(RP) if e.is_dir() and (RP / e.name / "_replay_ok.txt").exists()}; sk, on = lst(a.skip), lst(a.only); L = [n for n, p in src().items() if sheet_dir(p) in have and n not in sk and (not on or n in on)]; t0 = time.time(); Z = []; print("листов", len(L))
    with Pool(a.procs) as p:
        for i, z in enumerate(p.imap_unordered(one, [(n, a.mode, a.name) for n in L], chunksize=2)):
            Z.append(z)
            if i % 200 == 199: print(f"  {i + 1} / {len(L)}, {time.time() - t0:.0f} с")
    Z = [z for z in Z if z[1] is not None]; hA = lst(TS / "holdoutA_sheets.txt")
    if a.dump: pickle.dump(Z, open(a.dump, "wb"), protocol=4)
    print(f"листов с путями {len(Z)}, {time.time() - t0:.0f} с")
    for grp in ("поле+вне", "сорт A"):
        z = [q for q in Z if (q[0] in hA) == (grp == "сорт A")]; s = [f"{grp}: листов {len(z)}, слотов эталона {sum(len(q[2]) for q in z)}"]; D = np.zeros(len(z)); C = np.zeros(len(z))
        for j, nm in ((1, "как есть"), (2, "с голосованием")):
            own = sum(x[j][0] for q in z for x in q[1]); un = cl = 0; e = []
            for i, q in enumerate(z):
                for g in q[2]:
                    b = [x[j][1][g] for x in q[1] if g in x[j][1]]
                    if b: un += 1; cl += min(b) <= .05; e.append(min(b)); C[i] += (min(b) <= .05) * (1 if j == 2 else -1)
                D[i] += sum(x[j][0] for x in q[1]) * (1 if j == 2 else -1)
            s.append(f"  {nm:15s} верных своим именем {own}, верных {un}, чистых ≤ 5% {cl}, лишнего {np.mean(e):.2%} (медиана {np.median(e):.2%}), прыжков {1000 * sum(x[j][2] for q in z for x in q[1]) / max(1, sum(x[j][3] for q in z for x in q[1])):.3f} на 1000 строк")
        s.append(f"  листов: верных своим именем ↑{(D > 0).sum()}/↓{(D < 0).sum()}, чистых ↑{(C > 0).sum()}/↓{(C < 0).sum()}; кривых с заменой {sum(x[3] > 0 for q in z for x in q[1])} из {sum(len(q[1]) for q in z)}, заменено строк {np.mean([x[3] for q in z for x in q[1]]):.2%}"); print("\n".join(s))


if __name__ == "__main__": main()
