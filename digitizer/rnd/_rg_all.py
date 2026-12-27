r"""_rg_all.py — §6.411: совместное ведение на ВСЕХ листах стенда (поле + вне): карты сети туши вне фолда → taskS/rungraph/all/maps.

  _rg_all.py feats [--procs 6]    куски, связи, ручные отпечатки, метки → all/feats (ЦП)
  _rg_all.py embed --name <сеть> --shard i/n   отпечатки сети вне фолда → all/emb/<сеть> (GPU)
  _rg_all.py maps --shard i/n     GPU, продолжаемо; ~2 с на лист; карта uint8 без скана, рядом слоты трека (имя, полоса, top_y, n_rows)
Трек слота — по его полосе (прод знает её из шапки), а не из кэша: на Zh_Khrest_504 прод отдал все слоты первой колонке. Листы с
разворотом EXIF пропускаются: кэш стенда собран без разворота (§6.352), координаты эталона с ним не сходятся.
"""
import sys, argparse, json, pickle, time, os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from pathlib import Path
import numpy as np
from _segpath_var import sheet_dir, TS, SEG

ALL = TS / "rungraph" / "all"
MAPS = ALL / "maps"
PAD = 24


def slot_recs():
    R = {}
    for d in ("line_choice_r", "line_choice_out_r"):
        for f in sorted((TS / d).glob("*.pkl")):
            r = pickle.load(open(f, "rb")); R[r["sheet"]] = (d, r["slots"])
    return R


def cmd_maps(a):
    from PIL import Image
    from auto import imaging as im, ink_seg as IS, frame as FR
    Image.MAX_IMAGE_PIXELS = None; im.EXIF_TRANSPOSE = False; MAPS.mkdir(parents=True, exist_ok=True)
    folds = json.loads((SEG / "folds.json").read_text(encoding="utf-8")); i0, n0 = (int(x) for x in a.shard.split("/")); R = slot_recs()
    src = {q.name: q for q in Path(r"F:\nds\projects\Archive").glob("*/wlg/*.nlgx")}; names = [n for n in sorted(R) if n in src][i0::n0]
    done_f = ALL / f"done_{i0}_{n0}.txt"; done = set(done_f.read_text(encoding="utf-8").splitlines()) if done_f.exists() else set(); T0 = time.time(); k = 0
    print(f"шард {a.shard}: листов {len(names)}, уже готово {len(done)}")
    for nm in names:
        if nm in done:
            continue
        n = src[nm]; note = "ok"
        try:
            c = next((TS / d / (sheet_dir(n) + ".pkl") for d in ("tcache_inert", "tcache_out_inert") if (TS / d / (sheet_dir(n) + ".pkl")).exists()), None)
            if c is None:
                raise RuntimeError("нет кэша")
            c = pickle.load(open(c, "rb"))
            if Image.open(c["image"]).getexif().get(274) not in (None, 0, 1):
                raise RuntimeError("EXIF-разворот")
            tr = {t.index: (float(t.x_left), float(t.x_right)) for t in c["frame"].tracks}
            S = [dict(name=s["name"], band=s["band"], top_y=s["top_y"], n_rows=s["n_rows"], truth=bool(s.get("has_truth")), had=any(x.get("lab") and x["lab"][0] for x in s["cands"]),
                      out=bool(s.get("out_honest")), track=max(tr, key=lambda t: min(s["band"][1], tr[t][1]) - max(s["band"][0], tr[t][0]))) for s in R[nm][1]]
            rgb = im.load_rgb(c["image"]); rs = getattr(c["frame"], "row_shift", None)
            if rs is not None:
                rgb = FR.apply_row_shift(rgb, rs)
            fo = folds.get(n.parent.parent.name); net = str(SEG / (f"f{fo}.pt" if fo is not None else "all.pt")); H, W = rgb.shape[:2]
            for t in sorted({s["track"] for s in S}):
                sl = [s for s in S if s["track"] == t]; y0 = max(0, min(s["top_y"] for s in sl) - 8); y1 = min(H, max(s["top_y"] + s["n_rows"] for s in sl) + 8)
                x0 = max(0, int(tr[t][0]) - PAD); x1 = min(W, int(tr[t][1]) + PAD)
                if y1 - y0 < 64 or x1 - x0 < 64:
                    continue
                P = IS.prob_map(rgb, y0, y1, x0, x1, net); P = P[0] if P.ndim == 3 else P; f = MAPS / f"{sheet_dir(n)}__t{t}.npz"
                np.savez_compressed(f.with_suffix(".tmp.npz"), P=(P * 255).astype(np.uint8), y0=y0, x0=x0, xl=tr[t][0], xr=tr[t][1], sheet=nm, track=t, k=len(sl), image=c["image"],
                                    shifted=rs is not None, slots=json.dumps(sl, ensure_ascii=False), set=R[nm][0], kslots=json.dumps({str(getattr(q, "index", q)): int(v) for q, v in (c["k_slots"] or {}).items()}))
                f.with_suffix(".tmp.npz").replace(f)
        except Exception as e:
            note = f"{type(e).__name__}: {e}"; print(f"  ПРОПУСК {nm[:60]}: {note[:140]}")
        with open(done_f, "a", encoding="utf-8") as h:
            h.write(nm + "\n")
        k += 1
        if k % 25 == 0:
            print(f"  {k} / {len(names) - len(done)}, {time.time() - T0:.0f} с")
    print("=== RGMAPS SHARD DONE ===")


def region(z):
    """кусок скана под картой трека, в координатах карты"""
    from PIL import Image
    from auto import imaging as im
    Image.MAX_IMAGE_PIXELS = None; im.EXIF_TRANSPOSE = False; P = z["P"]; y0, x0 = int(z["y0"]), int(z["x0"]); return im.load_rgb(str(z["image"]))[y0:y0 + P.shape[0], x0:x0 + P.shape[1]]


def feat_one(path):
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _rg_link import core, edges
    from _rg_events import src
    f = ALL / "feats" / (Path(path).stem + ".pkl")
    try:
        z = np.load(path)
        if bool(z["shifted"]):
            return Path(path).stem, "сдвиг строк — пропуск"
        P = z["P"]; y0, x0 = int(z["y0"]), int(z["x0"]); nm = str(z["sheet"]); sl = json.loads(str(z["slots"])); n = src()[nm]; mt = extract(str(n)); names = {s["name"] for s in sl}; G = {c["name"]: dense(c) for c in mt["curves"] if c["name"] in names}; G = {k: g for k, g in G.items() if len(g) >= 50}
        rec = core(P, region(z), G, edges(mt, names, P.shape[1], x0), int(z["k"]), y0, x0); rec.pop("first"); rec.update(sheet=nm, track=int(z["track"]), well=n.parent.parent.name, slots=sl, set=str(z["set"]), kslots=str(z["kslots"]))
        pickle.dump(rec, open(f.with_suffix(".tmp"), "wb"), protocol=4); f.with_suffix(".tmp").replace(f); return Path(path).stem, len(rec["T"])
    except Exception as e:
        return Path(path).stem, f"{type(e).__name__}: {e}"


def cmd_feats(a):
    from multiprocessing import Pool
    (ALL / "feats").mkdir(parents=True, exist_ok=True); fs = [str(f) for f in sorted(MAPS.glob("*.npz")) if ".tmp" not in f.name and not (ALL / "feats" / (f.stem + ".pkl")).exists()]; T0 = time.time(); n = k = 0
    with Pool(a.procs) as p:
        for s, c in p.imap_unordered(feat_one, fs):
            n += 1; k += c if isinstance(c, int) else 0
            if isinstance(c, str): print("  ПРОПУСК", s[:50], c[:140])
            if n % 100 == 0: print(f"  {n} / {len(fs)}, кусков {k}, {time.time() - T0:.0f} с")
    print(f"треков {n}, кусков {k}, {time.time() - T0:.0f} с\n=== RGFEATS DONE ===")


def cmd_embed(a):
    from concurrent.futures import ThreadPoolExecutor
    from _rg_emb import load_emb, embed
    folds = json.loads((SEG / "folds.json").read_text(encoding="utf-8")); i0, n0 = (int(x) for x in a.shard.split("/")); d = ALL / "emb" / a.name; d.mkdir(parents=True, exist_ok=True); T0 = time.time(); nets = {}
    fs = [f for f in sorted((ALL / "feats").glob("*.pkl")) if not (d / (f.stem + ".npy")).exists()]; fs = [f for f in fs if hash_shard(f.stem, n0) == i0]
    def rd(f):
        r = pickle.load(open(f, "rb")); return f, r["well"], r["T"], region(np.load(MAPS / (f.stem + ".npz")))
    with ThreadPoolExecutor(2) as ex:
        q = [ex.submit(rd, f) for f in fs[:3]]; k = 3; n = 0
        while q:
            f, w, T, rgb = q.pop(0).result(); fo = folds.get(w, 0)
            if fo not in nets: nets[fo] = load_emb(f"{a.name}_{fo}")
            v = embed(nets[fo], rgb, T) if T else np.zeros((0, 64), np.float32); np.save(d / (f.stem + ".tmp.npy"), v); (d / (f.stem + ".tmp.npy")).replace(d / (f.stem + ".npy")); n += 1
            if k < len(fs): q.append(ex.submit(rd, fs[k])); k += 1
            if n % 50 == 0: print(f"  {n} / {len(fs)}, {time.time() - T0:.0f} с")
    print("=== RGEMBED SHARD DONE ===")


def hash_shard(s, n):
    import zlib
    return zlib.crc32(s.encode("utf-8")) % n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["maps", "feats", "embed"]); ap.add_argument("--shard", default="0/1"); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--name", default="rn34"); a = ap.parse_args()
    {"maps": cmd_maps, "feats": cmd_feats, "embed": cmd_embed}[a.cmd](a)
