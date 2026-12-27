r"""_rg_all.py — §6.411: совместное ведение на ВСЕХ листах стенда (поле + вне): карты сети туши вне фолда → taskS/rungraph/all/maps.

  _rg_all.py feats [--procs 6]    куски, связи, ручные отпечатки, метки → all/feats (ЦП)
  _rg_all.py embed --name <сеть> --shard i/n   отпечатки сети вне фолда → all/emb/<сеть> (GPU)
  _rg_all.py models --name <сеть>  модели связи и опознания по фолдам скважин → all/models/<сеть>_<фолд>.pkl
  _rg_all.py solve --name <сеть>   K путей каждого трека + уверенность + честность по эталону → all/paths/<сеть> (ЦП, продолжаемо)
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
UNK = 5                                                    # фолд скважин вне folds.json (сорт A): своя сеть и модели, не видевшие ни одной из них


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


def strip_save(stem, rgb, q=95):
    """кусок скана трека — полосами JPEG (у JPEG предел 65 535 строк): повторные проходы не перечитывают сканы по 400 МБ"""
    import cv2
    f = ALL / "rgb" / (stem + ".npz"); J = [np.frombuffer(cv2.imencode(".jpg", rgb[y:y + 30000, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, 0x111111])[1], np.uint8) for y in range(0, len(rgb), 30000)]
    np.savez(f.with_suffix(".tmp.npz"), n=np.array([len(j) for j in J]), j=np.concatenate(J)); f.with_suffix(".tmp.npz").replace(f)


def strip_load(stem, z):
    import cv2
    f = ALL / "rgb" / (stem + ".npz")
    if not f.exists():
        return region(z)
    q = np.load(f); return np.concatenate([cv2.imdecode(b, 1)[..., ::-1] for b in np.split(q["j"], np.cumsum(q["n"])[:-1])])


def feat_one(path):
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _rg_link import core, edges
    from _rg_events import src
    f = ALL / "feats" / (Path(path).stem + ".pkl")
    if f.exists():                                                                         # сделал другой процесс (второй идёт с конца списка)
        return Path(path).stem, 0
    try:
        z = np.load(path)
        if bool(z["shifted"]):
            return Path(path).stem, "сдвиг строк — пропуск"
        P = z["P"]; y0, x0 = int(z["y0"]), int(z["x0"]); nm = str(z["sheet"]); sl = json.loads(str(z["slots"])); n = src()[nm]; mt = extract(str(n)); names = {s["name"] for s in sl}; G = {c["name"]: dense(c) for c in mt["curves"] if c["name"] in names}; G = {k: g for k, g in G.items() if len(g) >= 50}
        rgb = region(z)
        if os.path.getsize(str(z["image"])) > 6e7: strip_save(Path(path).stem, rgb)                # большие TIFF — в компактные полосы
        rec = core(P, rgb, G, edges(mt, names, P.shape[1], x0), int(z["k"]), y0, x0); rec.pop("first"); rec.update(sheet=nm, track=int(z["track"]), well=n.parent.parent.name, slots=sl, set=str(z["set"]), kslots=str(z["kslots"]))
        pickle.dump(rec, open(f.with_suffix(".tmp"), "wb"), protocol=4); f.with_suffix(".tmp").replace(f); return Path(path).stem, len(rec["T"])
    except Exception as e:
        return Path(path).stem, f"{type(e).__name__}: {e}"


def cmd_feats(a):
    from multiprocessing import Pool
    (ALL / "feats").mkdir(parents=True, exist_ok=True); (ALL / "rgb").mkdir(exist_ok=True); fs = [str(f) for f in sorted(MAPS.glob("*.npz")) if ".tmp" not in f.name and not (ALL / "feats" / (f.stem + ".pkl")).exists()]; T0 = time.time(); n = k = 0
    if a.rev: fs = fs[::-1]
    with Pool(a.procs) as p:
        for s, c in p.imap_unordered(feat_one, fs):
            n += 1; k += c if isinstance(c, int) else 0
            if isinstance(c, str): print("  ПРОПУСК", s[:50], c[:140])
            if n % 100 == 0: print(f"  {n} / {len(fs)}, кусков {k}, {time.time() - T0:.0f} с")
    print(f"треков {n}, кусков {k}, {time.time() - T0:.0f} с\n=== RGFEATS DONE ===")


def wait_net(name, k):
    """сеть фолда должна быть доучена: снимок пишется каждую эпоху, и недоученную брать нельзя"""
    go = TS / "rungraph" / "emb" / "GO.txt"; lg = TS / "rungraph" / f"chain_train_{k}.log"
    if go.exists() and go.read_text(encoding="utf-8").split()[0] == name:
        while not (lg.exists() and ("DONE ===" in lg.read_text(encoding="utf-8") or "готово " in lg.read_text(encoding="utf-8"))): time.sleep(10)


def cmd_embed(a):
    from concurrent.futures import ThreadPoolExecutor
    from _rg_emb import load_emb, embed
    folds = json.loads((SEG / "folds.json").read_text(encoding="utf-8")); i0, n0 = (int(x) for x in a.shard.split("/")); d = ALL / "emb" / a.name; d.mkdir(parents=True, exist_ok=True); T0 = time.time(); nets = {}
    fs = [f for f in sorted((ALL / "feats").glob("*.pkl")) if not (d / (f.stem + ".npy")).exists()]; fs = [f for f in fs if hash_shard(f.stem, n0) == i0]
    def rd(f):
        r = pickle.load(open(f, "rb")); return f, r["well"], r["T"], strip_load(f.stem, np.load(MAPS / (f.stem + ".npz")))
    with ThreadPoolExecutor(2) as ex:
        q = [ex.submit(rd, f) for f in fs[:3]]; k = 3; n = 0
        while q:
            f, w, T, rgb = q.pop(0).result(); fo = folds.get(w, UNK)
            if fo not in nets: wait_net(a.name, fo); nets[fo] = load_emb(f"{a.name}_{fo}")
            v = embed(nets[fo], rgb, T) if T else np.zeros((0, 64), np.float32); np.save(d / (f.stem + ".tmp.npy"), v); (d / (f.stem + ".tmp.npy")).replace(d / (f.stem + ".npy")); n += 1
            if k < len(fs): q.append(ex.submit(rd, fs[k])); k += 1
            if n % 50 == 0: print(f"  {n} / {len(fs)}, {time.time() - T0:.0f} с")
    print("=== RGEMBED SHARD DONE ===")


def hash_shard(s, n):
    import zlib
    return zlib.crc32(s.encode("utf-8")) % n


def fold_of():
    return json.loads((SEG / "folds.json").read_text(encoding="utf-8"))


def rec_of(stem, emb):
    r = pickle.load(open(ALL / "feats" / (stem + ".pkl"), "rb")); r["Q"] = np.load(ALL / "emb" / emb / (stem + ".npy")); return r


def train_part(job):
    """один трек → связи (случайная доля), пары «та же линия», местные переходы на слияниях"""
    from _rg_solve import link_x, sqd, merges, loc_feats
    import zlib
    stem, emb, nl, npair, nm = job
    try: r = rec_of(stem, emb)
    except Exception as e: return stem, None
    rng = np.random.default_rng(zlib.crc32(stem.encode("utf-8"))); own = r["own"]
    if not any(own): return stem, None
    q = rng.permutation(len(r["IJ"]))[:nl]; X = link_x(dict(r, IJ=r["IJ"][q], F=r["F"][q])).astype(np.float32); y = r["lab"][q]
    S = [i for i, o in enumerate(own) if len(o) == 1 and len(r["T"][i]["c"]) >= 15]; g = [next(iter(own[i])) for i in S]; A, u = [], []
    if len(set(g)) >= 2:
        for i, j in rng.integers(0, len(S), (npair, 2)):
            if i != j: A.append(sqd(r, S[i], S[j])); u.append(g[i] != g[j])
    M = merges(r, nm); Z = np.array([loc_feats(r, i, j) for a1, b1, a2, b2 in M for i, j in ((a1, a2), (b1, b2), (a1, b2), (b1, a2))], np.float32).reshape(-1, 16)
    return stem, (X, y, np.array(A, np.float32).reshape(-1, 10), np.array(u, bool), Z)


def cmd_models(a):
    """по фолду: модели видели только чужие скважины; сеть отпечатка у каждого листа — тоже вне его фолда"""
    from multiprocessing import Pool
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.metrics import roc_auc_score
    F = fold_of(); D = ALL / "models"; D.mkdir(exist_ok=True); T0 = time.time(); W = json.loads((ALL / "wells.json").read_text(encoding="utf-8")) if (ALL / "wells.json").exists() else None
    fs = sorted(f.stem for f in (ALL / "feats").glob("*.pkl") if (ALL / "emb" / a.name / (f.stem + ".npy")).exists())
    if W is None or any(s not in W for s in fs):
        src = {sheet_dir(q): q.parent.parent.name for q in Path(r"F:\nds\projects\Archive").glob("*/wlg/*.nlgx")}; W = {s: src.get(s.rsplit("__t", 1)[0], "") for s in fs}; (ALL / "wells.json").write_text(json.dumps(W, ensure_ascii=False), encoding="utf-8")
    fo = {s: F.get(W[s], UNK) for s in fs}; rng = np.random.default_rng(0); pick = {k: [str(s) for s in rng.permutation([s for s in fs if fo[s] == k])[:a.per]] for k in range(6)}
    with Pool(a.procs) as p: G = dict(x for x in p.imap_unordered(train_part, [(s, a.name, a.links, 400, 60) for v in pick.values() for s in v]) if x[1] is not None)
    print(f"треков {len(G)}, связей {sum(len(v[1]) for v in G.values()) / 1e6:.1f} млн, пар {sum(len(v[3]) for v in G.values())}, слияний {sum(len(v[4]) for v in G.values()) // 4}; {time.time() - T0:.0f} с"); au, ai, al = [], [], []
    for k in range(6):
        tr = [s for q in range(6) if q != k for s in pick[q] if s in G]; te = [s for s in pick[k] if s in G]; c = lambda i, L: np.concatenate([G[s][i] for s in L])
        m = H(max_iter=250, learning_rate=.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(c(0, tr), c(1, tr)); X, y = c(2, tr), c(3, tr); s = X.mean(0) + 1e-6; w = np.zeros(10); act = list(range(10))
        while act:                                                                          # веса метрики неотрицательны
            q = LR(max_iter=500, class_weight="balanced").fit(X[:, act] / s[act], y)
            if (q.coef_[0] >= 0).all(): w[act] = q.coef_[0] / s[act]; break
            act = [i for i, v in zip(act, q.coef_[0]) if v > 0]
        Z = c(4, tr); h = H(max_iter=200, learning_rate=.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(Z, np.tile([1, 1, 0, 0], len(Z) // 4)); f = D / f"{a.name}_{k}.pkl"; pickle.dump((m, w, h), open(f.with_suffix(".tmp"), "wb"), protocol=4); f.with_suffix(".tmp").replace(f)
        au.append(roc_auc_score(c(1, te), m.predict_proba(c(0, te))[:, 1])); ai.append(roc_auc_score(c(3, te), c(2, te) @ w)); z = -np.log(np.clip(h.predict_proba(c(4, te))[:, 1], 1e-4, 1)).reshape(-1, 4); al.append(float(np.mean(z[:, 0] + z[:, 1] < z[:, 2] + z[:, 3])))
        print(f"  фолд {k}: вне скважин — связь AUC {au[-1]:.4f}, «та же линия» AUC {ai[-1]:.3f}, слияние верно {al[-1]:.1%} из {len(z)}; {time.time() - T0:.0f} с")
    print(f"★ среднее: связь {np.mean(au):.4f}, «та же линия» {np.mean(ai):.3f}, слияние {np.mean(al):.1%}; {time.time() - T0:.0f} с\n=== RGMODELS DONE ===")


MODS = {}


def confidence(r, P, p, w, D0):
    """по каждому пути: чем ему верить — тушь, разрывы, общие куски, цена связей, запас отпечатка до ближайшей чужой линии"""
    T = r["T"]; N = len(T); L = np.array([len(t["c"]) for t in T], float); use = np.zeros(N, int); E = np.concatenate([r["V"] * np.sqrt(w[:9]), r["Q"] * np.sqrt(w[9])], 1); lk = {(int(i), int(j)): float(c) for (i, j), c in zip(r["IJ"], p)}
    for x in P: use[x] += 1
    MU = []
    for x in P:
        v = [i for i in x if use[i] == 1 and L[i] >= 10] or list(x); MU.append(np.average(E[v], axis=0, weights=np.minimum(L[v], 400)) if v else np.zeros(E.shape[1]))
    MU = np.stack(MU) if MU else np.zeros((0, E.shape[1])); out = []
    for l, x in enumerate(P):
        if not x: out.append(None); continue
        x = np.array(x); d = ((E[x][:, None] - MU[None]) ** 2).sum(-1); ow = d[:, l]; ot = np.delete(d, l, 1).min(1) if len(P) > 1 else np.full(len(x), np.nan); wt = L[x]; rows = max(1, T[x[-1]]["y1"] - T[x[0]]["y0"] + 1); q = np.array([lk.get((int(i), int(j)), 0.0) for i, j in zip(x, x[1:])]); od = np.argsort(ot - ow); cw = np.cumsum(wt[od]) / wt.sum()
        c = ((MU[l] - np.delete(MU, l, 0)) ** 2).sum(1).min() if len(P) > 1 else np.nan
        out.append(dict(k=len(P), ink=float(wt.sum() / rows), span=float(rows / r["H"]), shared=float(wt[use[x] > 1].sum() / wt.sum()), pieces=float(1000 * len(x) / rows), lc=float(np.mean(-np.log(np.clip(q, 1e-4, 1)))) if len(q) else 0.0, low=float(1000 * np.sum(q < .5) / rows), idm=float(np.average(ot - ow, weights=wt)) if len(P) > 1 else np.nan,
                        idq=float((ot - ow)[od][min(len(od) - 1, np.searchsorted(cw, .1))]) if len(P) > 1 else np.nan, neg=float(wt[(ot - ow) < 0].sum() / wt.sum()) if len(P) > 1 else np.nan, ids=float(np.average(ow, weights=wt)), cen=float(c), chg=D0[l]))
    return out


def solve_track(job):
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _cand_ceiling import _tree, dense_tr
    from _line_choice_scan import honest_d
    from _rg_events import src
    from _rg_solve import link_x, flow, loc_feats, coords, pack
    from _rg_ident import identify, reroute
    stem, emb, k, a = job; f = ALL / "paths" / a["out"] / (stem + ".pkl"); t0 = time.time()
    try:
        if (emb, k) not in MODS: MODS[emb, k] = pickle.load(open(ALL / "models" / f"{emb}_{k}.pkl", "rb"))
        m, w, h = MODS[emb, k]; r = rec_of(stem, emb); res = dict(sheet=r["sheet"], track=r["track"], k=r["k"], set=r["set"], slots=r["slots"], paths=[], conf=[], hon=[])
        if len(r["T"]) and len(r["IJ"]):
            p = m.predict_proba(link_x(r))[:, 1]; D = []; L = np.array([len(t["c"]) for t in r["T"]], float); loc = lambda Q: -np.log(np.clip(h.predict_proba([loc_feats(r, i, j) for i, j in Q])[:, 1], 1e-3, 1)); sm = dict(E=np.concatenate([r["V"] * np.sqrt(w[:9]), r["Q"] * np.sqrt(w[9])], 1), L=L, T=a["temp"])
            for st in range(a["plus"] + 1):                                                 # ровно K путей, затем K+1 (запасной — для линии, которую не цифруют)
                rk = dict(r, k=r["k"] + st); fl, N = flow(rk, p, a["lam"], a["restart"]); P0 = identify(rk, fl, N, sm, loc); P = reroute(rk, P0, p, sm, a["lam"], a["restart"], eta=a["eta"], sweeps=a["sweeps"]); chg = [float(1 - L[list(set(x) & set(y))].sum() / max(1, L[list(set(x) | set(y))].sum())) if x or y else 0.0 for x, y in zip(P0, P)]; sh = {}
                for q in P:
                    for v in q: sh[v] = sh.get(v, 0) + 1
                D += [(dense_tr(c), dict(z, set=st)) for c, z in ((coords(rk, q, sh), z) for q, z in zip(P, confidence(rk, P, p, w, chg)) if q) if len(c) >= 50]
            res["paths"] = [pack(d) for d, _ in D]; res["conf"] = [z for _, z in D]
            G = {c["name"]: dense(c) for c in extract(str(src()[r["sheet"]]))["curves"]}; TR = [_tree(d) for d, _ in D]
            for s in r["slots"]:
                g = G.get(s["name"])
                if not s["truth"] or not g or len(g) < 50: continue
                tg = _tree(g); res["hon"].append((s["name"], bool(s["had"]), bool(s["out"]), [bool(honest_d(d, t, g, tg)[0]) for (d, _), t in zip(D, TR)]))
        pickle.dump(res, open(f.with_suffix(".tmp"), "wb"), protocol=4); f.with_suffix(".tmp").replace(f); k0 = [c["set"] == 0 for c in res["conf"]]; return stem, [(h_[1], h_[2], any(x and y for x, y in zip(h_[3], k0)), any(h_[3])) for h_ in res["hon"]], res["set"], time.time() - t0
    except Exception as e:
        return stem, f"{type(e).__name__}: {e}", "", time.time() - t0


def cmd_solve(a):
    from multiprocessing import Pool
    F = fold_of(); W = json.loads((ALL / "wells.json").read_text(encoding="utf-8")); a.out = a.out or a.name; d = ALL / "paths" / a.out; d.mkdir(parents=True, exist_ok=True); T0 = time.time(); hA = {l.strip() for l in (TS / "holdoutA_sheets.txt").read_text(encoding="utf-8").splitlines()}
    fs = [f.stem for f in sorted((ALL / "feats").glob("*.pkl"), key=lambda f: -f.stat().st_size) if (ALL / "emb" / a.name / (f.stem + ".npy")).exists() and not (d / f.name).exists()]; i0, n0 = (int(x) for x in a.shard.split("/")); fs = [s for s in fs if hash_shard(s, n0) == i0]; opt = dict(lam=a.lam, restart=a.restart, temp=a.temp, eta=a.eta, sweeps=a.sweeps, out=a.out, plus=a.plus); R = []; n = 0
    if a.limit: fs = [fs[int(i)] for i in np.linspace(0, len(fs) - 1, a.limit)]
    print(f"треков к решению {len(fs)}")
    with Pool(a.procs) as p:
        for s, x, st, sec in p.imap_unordered(solve_track, [(s, a.name, F.get(W[s], UNK), opt) for s in fs]):
            n += 1
            if isinstance(x, str): print("  ПРОПУСК", s[:50], x[:140])
            else: R += x
            if n % 100 == 0: print(f"  {n} / {len(fs)}, {time.time() - T0:.0f} с")
    A = np.array(R, bool).reshape(-1, 4)
    for nm, m in (("без честного кандидата", ~A[:, 0]), ("кандидат есть, выдача нечестна", A[:, 0] & ~A[:, 1]), ("выдача честна", A[:, 0] & A[:, 1])): print(f"  {nm}: честный путь среди K у {A[m, 2].sum()} из {m.sum()} = {A[m, 2].mean() if m.any() else 0:.1%}; вместе с K+1 — {A[m, 3].sum()} = {A[m, 3].mean() if m.any() else 0:.1%}")
    print(f"треков {n}, {time.time() - T0:.0f} с\n=== RGSOLVE DONE ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["maps", "feats", "embed", "models", "solve"]); ap.add_argument("--shard", default="0/1"); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--name", default="rn34"); ap.add_argument("--per", type=int, default=110); ap.add_argument("--rev", action="store_true"); ap.add_argument("--links", type=int, default=12000); ap.add_argument("--out", default=""); ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--restart", type=float, default=60.0); ap.add_argument("--temp", type=float, default=15.0); ap.add_argument("--eta", type=float, default=4.0); ap.add_argument("--sweeps", type=int, default=3); ap.add_argument("--plus", type=int, default=1); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    {"maps": cmd_maps, "feats": cmd_feats, "embed": cmd_embed, "models": cmd_models, "solve": cmd_solve}[a.cmd](a)
