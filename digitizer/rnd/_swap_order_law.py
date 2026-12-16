r"""§6.406б — закон порядка корпуса для пар-обменов: где эталон нарушает порядок имён, который держится в корпусе (кандидаты в ошибки эталона).

Закон пары (a, b): по всем листам архива, где обе кривые есть в одном треке (токен DA), доля «медиана x a < медиана x b» на общих строках.
Для обмена (эталон g, наша w ведёт g): эталон говорит «g там, где он есть», наша — «w там, где эталон g». Эталон нарушает закон, если
P(порядок эталона) ≤ 0.1 при ≥ 20 листах пары.

  _swap_order_law.py   → taskS/swap_order_law.json, лог
"""
import sys, json, re, collections
from pathlib import Path
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")


def key(n):
    """имя кривой → (корень с номером, трек): 'T11 DA1 SA2' → ('T11', 'DA1')"""
    p = n.split()
    return (p[0], p[1] if len(p) > 1 else "")


def medians(src):
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    import _truth_fixes as TF
    mt = TF.apply(extract(str(src)), src)
    return {c["name"]: dense(c) for c in mt["curves"]}


def order(d1, d2):
    com = [y for y in d1 if y in d2]
    if len(com) < 30:
        return None
    return float(np.median([d1[y] - d2[y] for y in com])) < 0


def main():
    files = sorted(Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx"))
    print(f"листов архива {len(files)}")
    law = collections.Counter(); tot = collections.Counter()
    cache = TS / "_truth_dense_order.json"
    if cache.exists():
        pairs = json.loads(cache.read_text(encoding="utf-8"))
    else:
        pairs = []
        for i, f in enumerate(files):
            try:
                D = medians(f)
            except Exception:
                continue
            names = list(D)
            for a in names:
                for b in names:
                    if a < b and key(a)[1] == key(b)[1]:
                        o = order(D[a], D[b])
                        if o is not None:
                            pairs.append([f.name, a, b, o])
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}")
        cache.write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
    for s, a, b, o in pairs:
        ka, kb = key(a)[0], key(b)[0]
        if ka == kb:
            continue
        k = tuple(sorted((ka, kb)))
        tot[k] += 1
        law[k] += (o if ka == k[0] else not o)          # доля «k[0] левее k[1]»
    ordmap = {(s, a, b): o for s, a, b, o in pairs}
    R = [r for r in json.loads((TS / "rename_structure.json").read_text(encoding="utf-8")) if r.get("kind") == "обмен парой"]
    seen, out = set(), []
    for r in R:
        s, g, w = r["sheet"], r["g"], r["w"]
        pk = (s,) + tuple(sorted((g, w)))
        if pk in seen:
            continue
        seen.add(pk)
        a, b = sorted((g, w))
        o = ordmap.get((s, a, b))                          # эталон: a левее b?
        k = tuple(sorted((key(a)[0], key(b)[0])))
        n = tot.get(k, 0)
        if o is None or n == 0 or key(a)[0] == key(b)[0]:
            out.append(dict(sheet=s, a=a, b=b, n=n, p_truth=None)); continue
        p_left = law[k] / n                                 # P(k[0] левее k[1])
        truth_k0_left = o if key(a)[0] == k[0] else (not o)
        p_truth = p_left if truth_k0_left else 1 - p_left
        out.append(dict(sheet=s, a=a, b=b, n=n, p_truth=round(p_truth, 3)))
    (TS / "swap_order_law.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    ok = [x for x in out if x["p_truth"] is not None and x["n"] >= 20]
    print(f"пар-обменов {len(out)}; с законом (≥ 20 листов, разные корни) {len(ok)}")
    print(f"  эталон нарушает закон (P ≤ 0.1): {sum(x['p_truth'] <= 0.1 for x in ok)}; держит (≥ 0.9): {sum(x['p_truth'] >= 0.9 for x in ok)}; "
          f"закон слабый: {sum(0.1 < x['p_truth'] < 0.9 for x in ok)}")
    for x in sorted(ok, key=lambda x: x["p_truth"])[:30]:
        if x["p_truth"] <= 0.1:
            print(f"   {x['p_truth']:.3f} n={x['n']:4d}  {x['sheet']}  {x['a']} ↔ {x['b']}")


if __name__ == "__main__":
    main()
