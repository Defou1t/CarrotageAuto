r"""_rg_ab.py — §6.411: складывает части счёта (`_name_cost_prod.py --shard i/n --dump …`) и сравнивает режим с базой NSE28 (с поправками эталона).

  _rg_ab.py --parts "…/score_NSE29_*.pkl" --mode NSE29 [--base …/rp_lvl_NS_NSE28_tf.pkl --bkey NSE28]
Парный перестановочный тест (смена знака) по листам: поле, вне, поле+вне, сорт A — те же наборы, что у `merge_ab3.py`."""
import sys, argparse, glob, json, pickle
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--parts", required=True); ap.add_argument("--mode", required=True); ap.add_argument("--base", default=r"F:/nds/output/taskS/rp_lvl_NS_NSE28_tf.pkl"); ap.add_argument("--bkey", default="NSE28"); ap.add_argument("--out", default=""); a = ap.parse_args()
TS = Path(r"F:/nds/output/taskS"); A = pickle.load(open(a.base, "rb"))[a.bkey]; B = {}
for f in sorted(glob.glob(a.parts)):
    B.update(pickle.load(open(f, "rb"))[a.mode])
if a.out: pickle.dump({a.mode: B}, open(a.out, "wb"))
lst = lambda f: [l.strip() for l in (TS / f).read_text(encoding="utf-8").splitlines() if l.strip()]; FLD = set(lst("wellmap_sheets.txt")); HLD = set(lst("holdoutA_sheets.txt")); EVO = set(json.loads((TS / "line_choice_v6e" / "line_choice_folds.json").read_text(encoding="utf-8"))) - FLD; rng = np.random.default_rng(0)
print(f"листов: база {len(A)}, {a.mode} {len(B)}, общих {len(set(A) & set(B))}; всего именных {sum(v[0] for v in A.values())} → {sum(v[0] for v in B.values())}")
for sn, SS in (("поле", FLD), ("вне", EVO), ("поле+вне", FLD | EVO), ("сорт A", HLD)):
    S = [s for s in sorted(SS) if s in A and s in B]
    for j, what in ((0, "именных"), (1, "безымянных")):
        d = np.array([B[s][j] - A[s][j] for s in S]); nz = d[d != 0]; p = float(np.mean(np.abs((rng.choice([-1, 1], size=(20000, len(nz))) * nz).sum(1)) >= abs(d.sum()))) if len(nz) else 1.0
        print(f"★ {sn} ({len(S)} листов), {what}: {a.bkey} {sum(A[s][j] for s in S)} → {a.mode} {sum(B[s][j] for s in S)} (Δ {int(d.sum()):+d}, листов ↑{int((d > 0).sum())}/↓{int((d < 0).sum())}, p = {p:.4f})")
