r"""_rg_ceil.py — §6.411: потолок идеальной сшивки кусков мерой приёмки (3 px на плоскости, покрытие ≥ 0.9), параллельно по листам."""
import sys, json
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                                  # иначе каждый процесс резервирует 1.6 ГБ под 32 потока
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
import numpy as np
from multiprocessing import Pool
from _rungraph import MAPS, OUT, sheets_of, sheet_dir, slots_of, TS


def one(job):
    path, had_map = job
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _cand_ceiling import _tree, dense_tr
    from _line_choice_scan import honest_d
    from _rg_core import tracklets
    z = np.load(path); P = z["P"]; y0, x0, tr = int(z["y0"]), int(z["x0"]), int(z["track"]); nm0 = str(z["sheet"])
    n = next(q for q in sheets_of(str(TS / "segpath_sheets60.txt")) if q.name == nm0)
    G = {c["name"]: dense(c) for c in extract(str(n))["curves"]}; res = []
    for thr in (0.5, 0.3):
        T, _ = tracklets(P, thr)
        by = {}
        for t in T:
            for k in range(len(t["c"])):
                by.setdefault(t["y0"] + k, []).append((t["a"][k], t["b"][k], t["c"][k]))
        for nm, s in slots_of(nm0).items():
            g = G.get(nm)
            if s[1] != tr or not s[4] or not g or len(g) < 50:
                continue
            got = {}
            for y, x in g.items():
                for a, b, c in by.get(y - y0, ()):
                    if a + x0 - 3 <= x <= b + x0 + 3:
                        got[y] = c + x0; break
            d = dense_tr(got) if len(got) > 50 else {}
            ok = honest_d(d, _tree(d), g, _tree(g)) if len(d) > 50 else (False, 0.0, 99.0)
            res.append((nm0, tr, nm, thr, bool(s[0]), bool(ok[0]), len(got) / len(g), float(ok[1]), float(ok[2])))
    return res


if __name__ == "__main__":
    fs = [(str(f), 0) for f in sorted(MAPS.glob("*.npz")) if ".tmp" not in f.name]
    with Pool(8) as p:
        R = [r for x in p.imap_unordered(one, fs) for r in x]
    json.dump(R, open(OUT / "ceil.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("карт:", len(fs))
    for thr in (0.5, 0.3):
        for had, nmh in ((False, "без честного кандидата в пуле"), (True, "с честным кандидатом (контроль)")):
            X = np.array([r[5:] for r in R if r[3] == thr and r[4] == had], float)
            print(f"порог {thr} | {nmh}: слотов {len(X)}; идеальная сшивка честна у {X[:, 0].mean():.1%}; тушь под линией — медиана {np.median(X[:, 1]):.2f}; с мостами покрытие ≥ 0.9 у {np.mean(X[:, 2] >= .9):.0%}")
