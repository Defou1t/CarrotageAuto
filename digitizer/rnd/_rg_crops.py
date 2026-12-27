r"""_rg_crops.py — §6.411: обучающие кадры для сети-«отпечатка» линии. На трек — NC кадров CS×CS скана 1:1 на случайных глубинах, рядом карта номеров
кусков (tracklet) и таблица «кусок → кривая эталона». Две линии одного трека — разные отпечатки, одна линия на любых глубинах — один.

  _rg_crops.py [--procs 8] [--loop]      → taskS/rungraph/crops/<карта>.npz (продолжаемо; --loop — ждать новые карты до конца счёта карт)
"""
import sys, argparse, json, time
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                                  # иначе каждый процесс резервирует 1.6 ГБ под 32 потока
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from pathlib import Path
import numpy as np
from _segpath_var import TS
from _rg_events import ALL, src

CR = TS / "rungraph" / "crops2"                                            # 27.12: + чужая тушь (−1) отдельно от сомнительной (−3), треки с одной кривой
CS, NC, MINP = 512, 16, 24


def build(path):
    import cv2
    from PIL import Image
    from auto import imaging as im
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _rg_core import tracklets, owners, aliens
    Image.MAX_IMAGE_PIXELS = None; im.EXIF_TRANSPOSE = False; path = Path(path); f = CR / path.name
    try:
        z = np.load(path); P = z["P"]; y0, x0 = int(z["y0"]), int(z["x0"]); nm = str(z["sheet"]); names = [s["name"] for s in json.loads(str(z["slots"])) if s["truth"]]; J, L, O = [], [], []
        if len(names) >= 1 and not bool(z["shifted"]):
            G = {c["name"]: dense(c) for c in extract(str(src()[nm]))["curves"] if c["name"] in names}; G = {k: g for k, g in G.items() if len(g) >= 50}; T, _ = tracklets(P, .5); own = owners(T, G, y0, x0); nms = sorted(G)
            sure = [i for i, o in enumerate(own) if len(o) == 1 and len(T[i]["c"]) >= MINP]; by = {}
            for i in sure: by.setdefault(next(iter(own[i])), []).append(i)
            al = aliens(T, own, G, y0, x0); far = [i for i in np.flatnonzero(al) if len(T[i]["c"]) >= 40]
            if len(by) >= 2 or (by and len(far) >= 3):
                if far: by[""] = far                                      # кадры вокруг чужой туши — тоже
                rgb = im.load_rgb(str(z["image"]))[y0:y0 + P.shape[0], x0:x0 + P.shape[1]]; rng = np.random.default_rng(len(path.name)); H, W = P.shape; Y0 = np.array([t["y0"] for t in T]); Y1 = np.array([t["y1"] for t in T])
                for c in range(NC):
                    v = by[sorted(by)[c % len(by)]]; w = np.array([len(T[i]["c"]) for i in v], float); t = T[v[rng.choice(len(v), p=w / w.sum())]]; k = rng.integers(len(t["c"])); cy, cx = t["y0"] + k, int(t["c"][k]) + int(rng.integers(-160, 161))
                    u, q = int(np.clip(cy - CS // 2, 0, max(0, H - CS))), int(np.clip(cx - CS // 2, 0, max(0, W - CS))); X = np.full((CS, CS, 3), 255, np.uint8); r = rgb[u:u + CS, q:q + CS]; X[:r.shape[0], :r.shape[1]] = r
                    M = np.zeros((CS, CS), np.uint16); tab = []
                    for i in np.flatnonzero((Y1 >= u) & (Y0 < u + CS)):
                        g = T[i]; a, b = max(0, u - g["y0"]), min(len(g["c"]), u + CS - g["y0"]); inside = [(g["y0"] + j - u, max(0, g["a"][j] - q), min(CS, g["b"][j] - q + 1)) for j in range(a, b)]; inside = [s for s in inside if s[2] > s[1]]
                        if len(inside) < 8: continue
                        o = own[i]; tab.append(nms.index(next(iter(o))) if len(o) == 1 else -2 if o else -1 if al[i] else -3)
                        for y, p0, p1 in inside: M[y, p0:p1] = len(tab)
                    J.append(np.frombuffer(cv2.imencode(".jpg", X[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, 0x111111])[1].tobytes(), np.uint8)); L.append(np.frombuffer(cv2.imencode(".png", M)[1].tobytes(), np.uint8)); O.append(np.array(tab, np.int16))
        cut = lambda v: (np.concatenate(v) if v else np.zeros(0, np.uint8), np.array([len(x) for x in v], np.int64)); j, jn = cut(J); l, ln = cut(L); o, on = cut(O)
        np.savez(f.with_suffix(".tmp.npz"), j=j, jn=jn, l=l, ln=ln, o=o, on=on, sheet=nm, well=src()[nm].parent.parent.name, names=np.array(names)); f.with_suffix(".tmp.npz").replace(f); return path.stem, len(J)
    except Exception as e:
        return path.stem, f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--loop", action="store_true"); a = ap.parse_args(); CR.mkdir(parents=True, exist_ok=True); t0 = time.time(); n = k = bad = 0; seen = set()
    with Pool(a.procs) as p:
        while True:
            end = "RGMAPS DONE" in (TS / "_rgmaps.log").read_text(encoding="utf-8-sig", errors="ignore"); fs = [f for f in sorted((ALL / "maps").glob("*.npz")) if ".tmp" not in f.name and f.name not in seen and not (CR / f.name).exists()]; seen |= {f.name for f in fs}
            for s, c in p.imap_unordered(build, map(str, fs)):
                n += 1; bad += isinstance(c, str); k += c if isinstance(c, int) else 0
                if isinstance(c, str): print("  ПРОПУСК", s[:50], c[:140])
                if n % 100 == 0: print(f"  треков {n}, кадров {k}, {time.time() - t0:.0f} с")
            if end or not a.loop: break
            time.sleep(15)
    print(f"треков {n}, кадров {k}, пропусков {bad}, {time.time() - t0:.0f} с\n=== RGCROPS DONE ===")
