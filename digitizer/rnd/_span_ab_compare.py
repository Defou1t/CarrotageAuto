r"""§6.407 — сравнение Б / В по листам: именных Δ, знаковый тест, сорт A, поле / вне.

  _span_ab_compare.py [--dump taskS/span_ab_BV.pkl]
"""
import sys, json, pickle, argparse
from pathlib import Path
from math import comb

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")


def sign_p(up, dn):
    n = up + dn
    if n == 0:
        return 1.0
    k = min(up, dn)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=str(TS / "span_ab_BV.pkl"))
    a = ap.parse_args()
    d = pickle.load(open(a.dump, "rb"))
    B, V = d["B"], d["V"]
    lst = lambda f: {l.strip() for l in (TS / f).read_text(encoding="utf-8").splitlines() if l.strip()}
    HLD = lst("holdoutA_sheets.txt"); FLD = lst("wellmap_sheets.txt")
    common = sorted(set(B) & set(V))
    for lab, S in (("все", common), ("поле", [s for s in common if s in FLD]), ("вне поля", [s for s in common if s not in FLD and s not in HLD]),
                   ("сорт A", [s for s in common if s in HLD])):
        nb = sum(B[s][0] for s in S); nv = sum(V[s][0] for s in S)
        ub = sum(B[s][1] for s in S); uv = sum(V[s][1] for s in S)
        up = sum(V[s][0] > B[s][0] for s in S); dn = sum(V[s][0] < B[s][0] for s in S)
        print(f"[{lab}] листов {len(S)}, кривых {sum(B[s][2] for s in S)}: именных {nb} → {nv} ({nv - nb:+d}, ↑{up} / ↓{dn}, p = {sign_p(up, dn):.4f}); "
              f"безымянных {ub} → {uv} ({uv - ub:+d})")
    ch = sorted(((V[s][0] - B[s][0], s) for s in common if V[s][0] != B[s][0]))
    print("худшие:", ch[:6]); print("лучшие:", ch[-8:])


if __name__ == "__main__":
    main()
