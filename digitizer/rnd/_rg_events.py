r"""_rg_events.py — §6.411 ТЕСТ СЛИЯНИЙ: две линии сошлись и разошлись — кто куда ушёл? Общая мерка для геометрии, стиля и любых нейросетей.

Событие: у двух кривых эталона уверенные куски до слияния (a1, b1) и после (a2, b2), между ними линии сходятся ближе NEAR px.
Ответ модели — «прямо» (a1→a2, b1→b2) или «накрест»; монетка — 50%. Кадр: SIDE×SIDE вокруг слияния, 1:1 или уменьшенный, четыре маски кусков.

  _rg_events.py build [--shard i/n] [--test]   → taskS/rungraph/events/<карта>.npz
"""
import sys, argparse, json, pickle, time
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                                  # иначе каждый процесс резервирует 1.6 ГБ под 32 потока
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from pathlib import Path
import numpy as np
from _segpath_var import TS

ALL = TS / "rungraph" / "all"
EV = TS / "rungraph" / "events"
THR, MINL, NEAR, GAP, CTX, SIDE, CAP = 0.5, 12, 10, 300, 72, 320, 60
SRC = {}


def src():
    if not SRC:
        SRC.update({q.name: q for q in Path(r"F:\nds\projects\Archive").glob("*/wlg/*.nlgx")})
    return SRC


def find(T, own, G, y0, x0):
    """→ [(a1, b1, a2, b2, A, B)] — индексы кусков"""
    tr = {}
    for g in G:
        v = sorted((i for i, o in enumerate(own) if o == {g} and len(T[i]["c"]) >= MINL), key=lambda i: T[i]["y0"]); L = []
        for i in v:
            if not L or T[i]["y0"] >= T[L[-1]]["y1"] - 4:
                L.append(i)
        tr[g] = [(i, j) for i, j in zip(L, L[1:]) if T[j]["y0"] - T[i]["y1"] <= GAP]
    out = []; names = sorted(tr)
    for p, A in enumerate(names):
        for B in names[p + 1:]:
            q = 0
            for a1, a2 in tr[A]:
                lo, hi = T[a1]["y1"], T[a2]["y0"]
                for b1, b2 in tr[B]:
                    lo2, hi2 = T[b1]["y1"], T[b2]["y0"]
                    if hi2 < lo - 4 or lo2 > hi + 4:
                        continue
                    r = range(min(lo, lo2) - 3, max(hi, hi2) + 4); m = min((abs(G[A][y + y0] - G[B][y + y0]) for y in r if y + y0 in G[A] and y + y0 in G[B]), default=99)
                    if m <= NEAR:
                        out.append((a1, b1, a2, b2, A, B))
    return out


def geom_style(T, rgb, P, i, tail):
    from _rg_link import style
    return style(T[i], P, rgb, tail)


def build(path, cap=CAP):
    import cv2
    from PIL import Image
    from auto import imaging as im
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _rg_core import tracklets, owners
    Image.MAX_IMAGE_PIXELS = None; im.EXIF_TRANSPOSE = False
    z = np.load(path); P = z["P"]; y0, x0 = int(z["y0"]), int(z["x0"]); nm = str(z["sheet"]); sl = json.loads(str(z["slots"]))
    names = [s["name"] for s in sl if s["truth"]]
    if len(names) < 2 or bool(z["shifted"]):
        return Path(path).stem, 0
    G = {c["name"]: dense(c) for c in extract(str(src()[nm]))["curves"] if c["name"] in names}; G = {k: g for k, g in G.items() if len(g) >= 50}
    T, _ = tracklets(P, THR); own = owners(T, G, y0, x0); E = find(T, own, G, y0, x0); tot = len(E)
    if not E:
        return Path(path).stem, 0
    if tot > cap:
        E = [E[k] for k in np.random.default_rng(0).permutation(tot)[:cap]]
    rgb = im.load_rgb(str(z["image"]))[y0:y0 + P.shape[0], x0:x0 + P.shape[1]]; X, M, S, I = [], [], [], []
    for a1, b1, a2, b2, A, B in E:
        top = min(T[a1]["y1"], T[b1]["y1"]) - CTX; bot = max(T[a2]["y0"], T[b2]["y0"]) + CTX; xs = []
        for i, tail in ((a1, 1), (b1, 1), (a2, 0), (b2, 0)):
            t = T[i]; k0, k1 = max(0, top - t["y0"]), min(len(t["c"]), bot - t["y0"] + 1); xs += [t["a"][k0:k1].min(), t["b"][k0:k1].max()] if k1 > k0 else [t["c"][-1] if tail else t["c"][0]]
        l, r = min(xs) - 12, max(xs) + 12; side = int(max(bot - top, min(r - l, 960), SIDE)); cy, cx = (top + bot) // 2, int((l + r) // 2); u, v = cy - side // 2, cx - side // 2
        W = np.full((side, side, 3), 255, np.uint8); a0, a9 = max(0, u), min(P.shape[0], u + side); c0, c9 = max(0, v), min(P.shape[1], v + side)
        if a9 - a0 < 32 or c9 - c0 < 32:
            continue
        W[a0 - u:a9 - u, c0 - v:c9 - v] = rgb[a0:a9, c0:c9]; mk = np.zeros((4, side, side), np.uint8)
        for q, (i, tail) in enumerate(((a1, 1), (b1, 1), (a2, 0), (b2, 0))):
            t = T[i]
            for k in range(max(0, top - t["y0"], u - t["y0"]), min(len(t["c"]), bot - t["y0"] + 1, u + side - t["y0"])):
                p0, p1 = max(0, t["a"][k] - v), min(side, t["b"][k] - v + 1)
                if p1 > p0:
                    mk[q, t["y0"] + k - u, p0:p1] = 255
        if side != SIDE:
            W = cv2.resize(W, (SIDE, SIDE), interpolation=cv2.INTER_AREA); mk = np.stack([(cv2.resize(m, (SIDE, SIDE), interpolation=cv2.INTER_AREA) > 40).astype(np.uint8) * 255 for m in mk])
        X.append(W); M.append(np.packbits(mk > 0, axis=-1)); I.append((T[a1]["y1"], T[b1]["y1"], T[a2]["y0"], T[b2]["y0"], side, u + y0, v + x0))
        S.append([geom_style(T, rgb, P, a1, True), geom_style(T, rgb, P, b1, True), geom_style(T, rgb, P, a2, False), geom_style(T, rgb, P, b2, False), A, B])
    EV.mkdir(parents=True, exist_ok=True); f = EV / (Path(path).stem + ".npz")
    np.savez_compressed(f.with_suffix(".tmp.npz"), X=np.array(X, np.uint8), M=np.array(M, np.uint8), I=np.array(I, np.int64), S=pickle.dumps(S), sheet=nm, well=src()[nm].parent.parent.name, total=tot, k=len(names))
    f.with_suffix(".tmp.npz").replace(f)
    return Path(path).stem, len(X)


def safe(path):
    try:
        return build(path)
    except Exception as e:
        return Path(path).stem, f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build"]); ap.add_argument("--test", action="store_true"); ap.add_argument("--procs", type=int, default=8); a = ap.parse_args(); t0 = time.time()
    te = {l.strip() for l in (TS / "segpath_sheets60.txt").read_text(encoding="utf-8").splitlines() if l.strip()}; fs = [f for f in sorted((ALL / "maps").glob("*.npz")) if ".tmp" not in f.name and not (EV / f.name).exists()]
    if a.test:
        from _rungraph import sheet_dir, sheets_of
        sd = {sheet_dir(n) for n in sheets_of(str(TS / "segpath_sheets60.txt"))}; fs = [f for f in fs if f.stem.rsplit("__t", 1)[0] in sd]
    n = k = bad = 0
    with Pool(a.procs) as p:
        for s, c in p.imap_unordered(safe, map(str, fs)):
            n += 1
            if isinstance(c, str): bad += 1; print("  ПРОПУСК", s[:50], c[:140])
            else: k += c
            if n % 200 == 0: print(f"  {n} / {len(fs)}, событий {k}, {time.time() - t0:.0f} с")
    print(f"карт {n}, событий {k}, пропусков {bad}, {time.time() - t0:.0f} с")
