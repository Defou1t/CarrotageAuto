r"""_rungraph.py — §6.411 ВЕДЕНИЕ ПО ГРАФУ КУСКОВ ТУШИ вместо жадного Витерби (27.12).

Повод: на странице проверки видно, что наша кривая прыгает между линиями, которые нигде не сходятся (> 150 px, 10 383 прыжка на 40 листах).
Причина известна (§6.373–6.374): Витерби ведёт кривые по одной, занятые пики исключает, и путь вынужден прыгать на другую линию.
Здесь линия — цепочка отрезков туши в соседних строках (run): куски (tracklet) идут от слияния до разделения, прыжок без туши невозможен
по построению. Вопрос только в том, какой кусок продолжает какой, — его и решает сравнение нейросетей (`_linktest.py`).

  _rungraph.py maps  [--shard i/n]   карта сети туши (вне фолда) и полоса скана → taskS/rungraph/maps/<лист>__t<трек>.npz (продолжаемо)
  _rungraph.py ceil  [--thr 0.5]     потолок идеальной сшивки мерой приёмки: слоты без честного кандидата в пуле / с кандидатом
"""
import sys, argparse, json, pickle, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from pathlib import Path
import numpy as np
from _segpath_var import sheets_of, sheet_dir, TS, SEG

OUT = TS / "rungraph"
MAPS = OUT / "maps"
PAD = 24


EXIF3 = ("B_Vol_110_RK", "Uger_98_Stk_Ps_1", "B_Vol_110_2_zv")        # кэш стенда собран без разворота EXIF, эталон — в развёрнутом: мерить нельзя


def slots_of(name, cache={}):
    """лист → {кривая: (есть честный кандидат в прод-пуле, трек, top_y, n_rows, есть эталон)}; трек — по полосе слота (прод знает её из шапки)"""
    if not cache:
        TR = json.loads((OUT / "tracks.json").read_text(encoding="utf-8"))
        for d in ("line_choice_r", "line_choice_out_r"):
            for f in (TS / d).glob("*.pkl"):
                r = pickle.load(open(f, "rb"))
                tr = TR.get(r["sheet"])
                if tr is None or Path(r["sheet"]).stem in EXIF3:
                    continue
                own = lambda b: max(tr, key=lambda t: min(b[1], t[2]) - max(b[0], t[1]))[0]
                cache[r["sheet"]] = {s["name"]: (any(x.get("lab") and x["lab"][0] for x in s["cands"]), own(s["band"]), s["top_y"], s["n_rows"], bool(s.get("has_truth")))
                                     for s in r["slots"]}
    return cache.get(name, {})


def cmd_maps(a):
    from auto import imaging as im, ink_seg as IS
    im.EXIF_TRANSPOSE = False
    MAPS.mkdir(parents=True, exist_ok=True)
    folds = json.loads((SEG / "folds.json").read_text(encoding="utf-8")); i0, n0 = (int(x) for x in a.shard.split("/")); T0 = time.time()
    for n in [q for i, q in enumerate(sheets_of(a.sheets)) if i % n0 == i0]:
        src = next((TS / d / (sheet_dir(n) + ".pkl") for d in ("tcache_inert", "tcache_out_inert") if (TS / d / (sheet_dir(n) + ".pkl")).exists()), None)
        S = slots_of(n.name)
        if src is None or not S:
            print("  нет кэша", n.name); continue
        c = pickle.load(open(src, "rb")); rgb = None
        fo = folds.get(n.parent.parent.name); net = str(SEG / (f"f{fo}.pt" if fo is not None else "all.pt"))
        for t in c["frame"].tracks:
            sl = [s for s in S.values() if s[1] == t.index]
            f = MAPS / f"{sheet_dir(n)}__t{t.index}.npz"
            if not sl or f.exists():
                continue
            if rgb is None:
                rgb = im.load_rgb(c["image"])
            H, W = rgb.shape[:2]
            y0 = max(0, min(s[2] for s in sl) - 8); y1 = min(H, max(s[2] + s[3] for s in sl) + 8)
            x0 = max(0, int(t.x_left) - PAD); x1 = min(W, int(t.x_right) + PAD)
            P = IS.prob_map(rgb, y0, y1, x0, x1, net)
            P = P[0] if P.ndim == 3 else P
            np.savez_compressed(f.with_suffix(".tmp.npz"), P=(P * 255).astype(np.uint8), rgb=rgb[y0:y1, x0:x1], y0=y0, x0=x0, k=len(sl),
                                xl=t.x_left, xr=t.x_right, sheet=n.name, track=t.index)
            f.with_suffix(".tmp.npz").replace(f)
        print(f"  {n.stem[:50]}: {time.time() - T0:.0f} с")
    print("★ MAPS готово")


def runs_of(P, thr):
    """карта → по строкам отрезки туши: строка → [(xa, xb)] включительно; отрезки ≥ 2 px"""
    B = np.pad(P >= int(round(thr * 255)), ((0, 0), (1, 1)))
    D = np.diff(B.astype(np.int8), axis=1)
    ys, xa = np.nonzero(D == 1); _, xb = np.nonzero(D == -1)
    ok = (xb - xa) >= 2
    return ys[ok], xa[ok], xb[ok] - 1


def cmd_ceil(a):
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _cand_ceiling import _tree, dense_tr
    from _line_choice_scan import honest_d
    R = {t: {True: [], False: []} for t in a.thr}
    for n in sheets_of(a.sheets):
        S = slots_of(n.name); G = None
        for f in sorted(MAPS.glob(f"{sheet_dir(n)}__t*.npz")):
            z = np.load(f); P = z["P"]; y0, x0, tr = int(z["y0"]), int(z["x0"]), int(z["track"])
            G = G or {c["name"]: dense(c) for c in extract(str(n))["curves"]}
            for t in a.thr:
                ys, xa, xb = runs_of(P, t); st = np.searchsorted(ys, np.arange(P.shape[0] + 1))
                for nm, s in S.items():
                    g = G.get(nm)
                    if s[1] != tr or not s[4] or not g or len(g) < 50:
                        continue
                    got = {}
                    for y, x in g.items():                       # идеальная сшивка: отрезок туши, на котором лежит линия эксперта
                        i = y - y0
                        if 0 <= i < P.shape[0]:
                            for q in range(st[i], st[i + 1]):
                                if xa[q] + x0 - 3 <= x <= xb[q] + x0 + 3:
                                    got[y] = (xa[q] + xb[q]) / 2 + x0; break
                    seen = len(got) / len(g); d = dense_tr(got) if len(got) > 1 else {}
                    ok = honest_d(d, _tree(d), g, _tree(g)) if len(d) > 50 else (False, 0, 99)
                    R[t][s[0]].append((ok[0], seen, ok[1], ok[2]))
    for t in a.thr:
        print(f"порог {t}:")
        for had, nmh in ((False, "без честного кандидата"), (True, "с кандидатом (контроль)")):
            X = np.array(R[t][had], float)
            print(f"   {nmh}: слотов {len(X)}; идеальная сшивка честна у {X[:, 0].mean():.1%}; туши под линией: медиана {np.median(X[:, 1]):.2f}, ≥ 0.9 у {np.mean(X[:, 1] >= .9):.0%}; покрытие с мостами ≥ 0.9 у {np.mean(X[:, 2] >= .9):.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["maps", "ceil"])
    ap.add_argument("--sheets", default=str(TS / "segpath_sheets60.txt"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--thr", nargs="+", type=float, default=[0.5, 0.3])
    a = ap.parse_args()
    {"maps": cmd_maps, "ceil": cmd_ceil}[a.cmd](a)


if __name__ == "__main__":
    main()
