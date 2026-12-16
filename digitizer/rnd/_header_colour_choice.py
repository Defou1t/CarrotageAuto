r"""§6.405 — цвет из шапки как признак выбора ветви: на строках «своя неверна, кандидат верен» чей цвет совпадает с шапкой.

  _header_colour_choice.py [--mode NSE28] [--workers 4] [--step 2]
"""
import sys, json, argparse, hashlib, pickle, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")
HC = Path(r"F:/nds/Auto/auto/models/header_colors_v1.json")


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def todict(tr):
    if isinstance(tr, dict):
        return {int(y): float(x) for y, x in tr.items()}
    if isinstance(tr, tuple) and len(tr) == 2:
        return {int(y): float(x) for y, x in zip(tr[0], tr[1])}
    return {}


def job(args):
    mode, src, names, header, step = args
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from auto import imaging as im
    from auto import header_swap as HS
    import _truth_fixes as TF
    im.EXIF_TRANSPOSE = False
    st = src.stem
    od = TS / "rp_lvl" / mode / sdir(st)
    pk = next((TS / d / (sdir(st) + ".pkl") for d in ("tcache", "tcache_out") if (TS / d / (sdir(st) + ".pkl")).exists()), None)
    if pk is None or not od.is_dir():
        return []
    try:
        mo = extract(str(next(od.glob("*_auto.nlgx")))); mt = TF.apply(extract(str(src)), src)
        pick = json.loads(next(od.glob("*_pick.json")).read_text(encoding="utf-8"))
        cache = pickle.load(open(pk, "rb"))
        rgb = im.load_rgb(cache["image"]); gray = rgb.mean(2)
    except Exception:
        return []
    H, W = gray.shape
    slots = {s["name"] for s in pick.get("slots", [])}
    ours = {c["name"]: dense(c) for c in mo["curves"] if c["name"] in slots}
    cands = [d for L_ in (cache.get("traces") or [], cache.get("alt") or []) for _, tr in L_ for d in [todict(tr)] if len(d) >= 50]
    gt = {c["name"]: dense(c) for c in mt["curves"]}
    memo = {}

    def fam(tr, y):
        """семейство цвета туши трассы около строки y (самый тёмный пиксель в ±1 px по строкам y−8…y+8, медиана RGB ≥ 4 строк)"""
        k = (id(tr), y // 4)
        if k in memo:
            return memo[k]
        px = []
        for t in range(y - 8, y + 9, 2):
            if t in tr:
                x = int(round(tr[t]))
                if 0 <= t < H and 1 <= x < W - 1:
                    g = gray[t, x - 1:x + 2]; j = int(np.argmin(g))
                    if g[j] < 200:
                        px.append(rgb[t, x - 1 + j])
        f = HS.family(np.median(np.array(px, float), 0).tolist()) if len(px) >= 4 else None
        memo[k] = f
        return f

    out = []
    for n in names:
        g = gt.get(n); hw = HS.WORD.get(header.get(n, ""), None)
        if not g or hw is None:
            continue
        mine = ours.get(n, {})
        cnt = collections.Counter()
        for y in sorted(g)[::step]:
            x = g[y]
            if y in mine and abs(mine[y] - x) <= 3:
                cnt["own_ok"] += 1
                cnt["own_ok_match"] += fam(mine, y) == hw
                continue
            right = [c for c in cands if y in c and abs(c[y] - x) <= 3]
            if not right:
                continue
            fr = fam(right[0], y)
            fo = fam(mine, y) if y in mine else None
            mr, mo_ = fr == hw, (fo == hw) if fo is not None else False
            cnt["rows"] += 1
            cnt["own_absent"] += y not in mine
            cnt["A" if mr and not mo_ else "B" if mo_ and not mr else "both" if mr else "neither"] += 1
        out.append(dict(sheet=src.name, name=n, header=header.get(n), **cnt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--step", type=int, default=2)
    a = ap.parse_args()
    hc = json.loads(HC.read_text(encoding="utf-8"))
    R0 = json.loads((TS / "free_ink_anatomy.json").read_text(encoding="utf-8"))
    want = collections.defaultdict(list)
    for r in R0:
        if r["sheet"] in hc and r["name"] in hc[r["sheet"]]:
            want[r["sheet"]].append(r["name"])
    files = {f.name: f for f in Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx")}
    jobs = [(a.mode, files[s], v, hc[s], a.step) for s, v in sorted(want.items()) if s in files]
    print(f"листов {len(jobs)}, кривых {sum(len(j[2]) for j in jobs)}")
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, jobs, chunksize=2):
            R += r
    (TS / "header_colour_choice.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    for lab, sub in (("все", R), ("шапка не чёрная", [r for r in R if r["header"] not in ("black", "grey")]),
                     ("шапка чёрная", [r for r in R if r["header"] in ("black", "grey")])):
        t = collections.Counter()
        for r in sub:
            for k in ("rows", "A", "B", "both", "neither", "own_absent", "own_ok", "own_ok_match"):
                t[k] += r.get(k, 0)
        S = t["rows"] or 1
        good = sum(1 for r in sub if r.get("rows", 0) >= 50 and r.get("A", 0) >= 0.5 * r["rows"])
        print(f"[{lab}] кривых {len(sub)}, строк «своя неверна, кандидат верен» {t['rows']}: А {t['A'] / S:.1%}, Б {t['B'] / S:.1%}, "
              f"оба {t['both'] / S:.1%}, никто {t['neither'] / S:.1%} (своей нет {t['own_absent'] / S:.1%}); кривых с А ≥ 50% строк: {good}; "
              f"на верных строках своя совпадает с шапкой {t['own_ok_match'] / max(1, t['own_ok']):.1%}")


if __name__ == "__main__":
    main()
