r"""_rg_assign.py — §6.411: какому слоту какая линия. По дампу стенда выбора (`_line_choice_assign.py --dump`, P вне фолда) и скану `line_choice_*_rg`
сравнивает правила раздачи: что пишет прод до выбора, назначение стенда (hung) и «дорожка целиком — K путей одного решения» (`auto.line_choice.joint_sets`,
ручка `cv.lc_joint_set` = mu; код тот же, что в проде). Меры: именные (слот получил свою линию) и безымянные (линия эталона есть среди выданных листа,
неважно под каким именем). Данные листов складываются в `rungraph/assign_<версия>.pkl` — повторный прогон с другими mu занимает секунды.
  _rg_assign.py --dump F:/nds/output/taskS/lca_v23f.pkl --sfx rgm --name rn34m [--mu 0 0.1 0.2] [--sets 0,1,2]
"""
import sys, argparse, pickle; sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from _rg_all import ALL, TS, sheet_dir
from _rg_events import src
from auto.line_choice import joint_sets, path_cands


def sheet(job):
    """лист → (пары слот–кандидат, дорожки: слоты и пути решений кандидатами)"""
    f, name = job; rec = pickle.load(open(f, "rb")); nm = {s["name"]: i for i, s in enumerate(rec["slots"])}; T = []
    for g in sorted((ALL / "paths" / name).glob(sheet_dir(src()[rec["sheet"]]).replace("[", "[[]") + "__t*.pkl")):
        r = pickle.load(open(g, "rb")); pk = path_cands(rec["cands"], [(ys, xs, None) for ys, xs in r["paths"]]); S = defaultdict(list)
        for k, c in zip(pk, r["conf"]):
            if k is not None: S[c["set"]].append(k)
        T.append(([nm[s["name"]] for s in r["slots"] if s["name"] in nm], dict(S)))
    return rec["sheet"], [s["name"] for s in rec["slots"]], [i for i, s in enumerate(rec["slots"]) if s["has_truth"]], T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dump", default=str(TS / "lca_v23e.pkl")); ap.add_argument("--grid", default="hung:0.05:0.01"); ap.add_argument("--sfx", default="rg"); ap.add_argument("--name", default="rn34")
    ap.add_argument("--mu", type=float, nargs="+", default=[0, .05, .1, .15, .2, .25, .3, .4, .6, 1, 9]); ap.add_argument("--sets", default="0,1,2"); a = ap.parse_args(); C = TS / "rungraph" / f"assign_{Path(a.dump).stem}.pkl"
    if not C.exists():
        fs = [(f, a.name) for d in ("line_choice", "line_choice_out") for f in sorted((TS / f"{d}_{a.sfx}").glob("*.pkl"))]
        with Pool(4) as p: X = {x[0]: x[1:] for x in p.imap_unordered(sheet, fs, chunksize=8)}
        Z = pickle.load(open(a.dump, "rb")); BY = defaultdict(lambda: defaultdict(dict)); CH = defaultdict(dict)
        for (sh, si, k, lab, here, _), p in zip(Z["rows"], np.asarray(Z["P"], float)): BY[sh][si][k] = (float(p), bool(lab), bool(here))
        for sh, nm, k in Z["all_changes"][a.grid]: CH[sh][nm] = k
        pickle.dump({sh: (*X[sh], {i: dict(v) for i, v in BY[sh].items()}, CH.get(sh, {})) for sh in BY if sh in X}, open(C, "wb"))
    D = pickle.load(open(C, "rb")); hA = {l.strip() for l in (TS / "holdoutA_sheets.txt").read_text(encoding="utf-8").splitlines() if l.strip()}; R = defaultdict(lambda: defaultdict(int)); use = {int(s) for s in a.sets.split(",")}
    for sh, (nm, tr, T, by, ch) in D.items():
        grp = "сорт A" if sh in hA else "поле+вне"; lab = lambda si, k: bool((by[si].get(k) or (0, 0, 0))[1]); P = {(si, k): v[0] for si, d in by.items() for k, v in d.items()}
        cur = {si: max((k for k, v in d.items() if v[2]), key=lambda k: d[k][0], default=None) for si, d in by.items()}; fin = {si: ch[nm[si]] if nm[si] in ch else cur[si] for si in by}; V = {"до выбора": cur, "стенд hung": fin}
        for mu in a.mu:
            g = dict(fin)
            for ss, S in T: g.update(joint_sets([si for si in ss if si in by], {s: ks for s, ks in S.items() if s in use}, fin, P, mu))
            V[f"дорожка целиком, mu {mu:g}"] = g
        V["оракул"] = {si: next((k for k, v in d.items() if v[1]), None) for si, d in by.items()}
        for q, g in V.items():
            got = {k for k in g.values() if k is not None}; R[grp][q, 0] += sum(lab(si, g[si]) for si in tr if si in by); R[grp][q, 1] += sum(any(lab(si, k) for k in got) for si in tr if si in by)
            if q != "стенд hung": R[grp][q, 2] += sum(g[si] != fin[si] for si in by); R[grp][q, 3] += sum(lab(si, g[si]) and not lab(si, fin[si]) for si in tr if si in by); R[grp][q, 4] += sum(lab(si, fin[si]) and not lab(si, g[si]) for si in tr if si in by)
        R[grp]["n"] += len(tr)
    print("листов", len(D))
    for grp, r in R.items():
        print(f"\n{grp}: слотов с эталоном {r['n']}")
        for q in dict.fromkeys(k[0] for k in r if isinstance(k, tuple)): print(f"  {q:28s} именных {r[q, 0]:5d} ({r[q, 0] / r['n']:.1%})   без имени {r[q, 1]:5d} ({r[q, 1] / r['n']:.1%})   замен к стенду {r[q, 2]:5d}: стало верно {r[q, 3]}, перестало {r[q, 4]}")


if __name__ == "__main__": main()
