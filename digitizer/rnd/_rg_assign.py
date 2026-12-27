r"""_rg_assign.py — §6.411: какому слоту какая линия. По дампу стенда выбора (`_line_choice_assign.py --dump`, P вне фолда) и скану `line_choice_*_rg`
сравнивает правила раздачи: что пишет прод сейчас, назначение стенда (hung) и раздача РОВНО K путей одного решения K слотам дорожки (перестановка с
наибольшей суммой P). Меры: именные (слот получил свою линию) и безымянные (линия эталона есть среди выданных листа, неважно под каким именем).
  _rg_assign.py --dump F:/nds/output/taskS/lca_v23e.pkl [--grid hung:0.05:0.01]
"""
import sys, argparse, pickle; sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment as lsa
from _rg_all import TS, sheet_dir
from _rg_cands import paths_of
from _rg_events import src

ap = argparse.ArgumentParser(); ap.add_argument("--dump", default=str(TS / "lca_v23e.pkl")); ap.add_argument("--grid", default="hung:0.05:0.01"); ap.add_argument("--sfx", default="rg"); ap.add_argument("--name", default="rn34")


def path_k(CS, P):
    """путь i → кандидат k: новый (idx = 100000 + i) или прежний, с которым скан счёл его дублем (то же правило)"""
    at = {s["idx"] - 100000: k for k, s in enumerate(CS) if s["src"] == "dec" and s["idx"] >= 100000}; out = {}
    for i, (t, ys, xs, cf) in enumerate(P):
        if i in at: out[i] = at[i]; continue
        q = np.percentile(xs, [10, 50, 90]); a, b = int(ys[0]), int(ys[-1])
        out[i] = next((k for k, s in enumerate(CS) if abs(a - s["y0"]) <= 5 and abs(b - s["y1"]) <= 5 and np.all(np.abs(q - s["xs_q"]) <= 2)), None)
    return out


MU = (-0.1, -0.05, 0.0, 0.05, 0.1, 0.2)


def whole(by, fin, V, SL, PT, mu):
    """дорожка целиком получает K путей одного решения, если их ΣP + mu на слот не меньше ΣP раздачи стенда; решение — с наибольшей ΣP"""
    g = dict(fin); val = lambda si, k: by[si][k][0] if k is not None and k in by[si] else 0.0
    for t in {q[0] for q in PT}:
        ss = [si for si in by if SL[si].get("track", t) == t and any(si in V[f"решение {s}: K путей → слоты"] for s in (0, 1, 2))]
        if not ss: continue
        S = [(sum(val(si, V[f"решение {s}: K путей → слоты"].get(si)) for si in ss), -s) for s in (0, 1, 2)]; b, s = max(S)
        if b + mu * len(ss) >= sum(val(si, fin[si]) for si in ss): g.update({si: V[f"решение {-s}: K путей → слоты"].get(si, fin[si]) for si in ss})
    return g


def main():
    a = ap.parse_args(); Z = pickle.load(open(a.dump, "rb")); P = np.asarray(Z["P"], float); BY = defaultdict(lambda: defaultdict(dict))
    for (sh, si, k, lab, here, _), p in zip(Z["rows"], P): BY[sh][si][k] = (p, lab, here)
    CH = defaultdict(dict)
    for sh, nm, k in Z["all_changes"][a.grid]: CH[sh][nm] = k
    lst = lambda f: {l.strip() for l in (TS / f).read_text(encoding="utf-8").splitlines() if l.strip()}; hA = lst("holdoutA_sheets.txt"); R = defaultdict(lambda: defaultdict(int)); n = 0; per = []
    for d in ("line_choice", "line_choice_out"):
        for f in sorted((TS / f"{d}_{a.sfx}").glob("*.pkl")):
            rec = pickle.load(open(f, "rb")); sh = rec["sheet"]
            if sh not in BY: continue
            n += 1; by = BY[sh]; SL = rec["slots"]; tr = [si for si, s in enumerate(SL) if s["has_truth"]]; grp = "сорт A" if sh in hA else "поле+вне"
            lab = lambda si, k: bool((by[si].get(k) or (0, 0, 0))[1]); cur = {si: next((k for k, v in by[si].items() if v[2]), None) for si in by}
            fin = {si: CH[sh].get(SL[si]["name"], cur[si]) if SL[si]["name"] in CH.get(sh, {}) else cur[si] for si in by}; PT = paths_of(a.name, sheet_dir(src()[sh])); pk = path_k(rec["cands"], PT); V = {"прод до выбора": cur, "стенд hung": fin}
            for st in (0, 1, 2):                                                             # K путей одного решения → слоты той же дорожки, перестановка по сумме P
                g = {}
                for t in {q[0] for q in PT}:
                    ks = list(dict.fromkeys(pk[i] for i, q in enumerate(PT) if q[0] == t and q[3]["set"] == st and pk[i] is not None)); ss = [si for si in by if any(k in by[si] for k in ks) and SL[si].get("track", t) == t]
                    if not ks or not ss: continue
                    W = np.array([[by[si][k][0] if k in by[si] else -1.0 for k in ks] for si in ss])
                    for x, y in zip(*lsa(-W)):
                        if W[x, y] >= 0 and (ss[x] not in g or W[x, y] > by[ss[x]][g[ss[x]]][0]): g[ss[x]] = ks[y]
                V[f"решение {st}: K путей → слоты"] = g; V[f"решение {st}, где нет — стенд"] = {si: g.get(si, fin[si]) for si in by}
            for mu in MU: V[f"дорожка целиком K, если ΣP + {mu}·K ≥ стенда"] = whole(by, fin, V, SL, PT, mu)
            V["оракул (любой честный кандидат)"] = {si: next((k for k, v in by[si].items() if v[1]), None) for si in by}
            for nm, g in V.items():
                R[grp][nm, "имя"] += sum(lab(si, g.get(si)) for si in tr if si in by); got = {k for k in g.values() if k is not None}; R[grp][nm, "без имени"] += sum(any(lab(si, k) for k in got) for si in tr if si in by)
            R[grp]["слотов"] += len(tr)
    for grp, r in R.items():
        print(f"\n{grp}: слотов с эталоном {r['слотов']}")
        for nm in dict.fromkeys(k[0] for k in r if isinstance(k, tuple)): print(f"  {nm:36s} именных {r[nm, 'имя']:5d} ({r[nm, 'имя'] / r['слотов']:.1%})   без имени {r[nm, 'без имени']:5d} ({r[nm, 'без имени'] / r['слотов']:.1%})")
    print("листов", n)


if __name__ == "__main__": main()
