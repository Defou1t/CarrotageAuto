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
        rec = core(P, rgb, G, edges(mt, names, P.shape[1], x0), int(z["k"]), y0, x0); rec.pop("first"); rec.pop("over"); rec.update(sheet=nm, track=int(z["track"]), well=n.parent.parent.name, slots=sl, set=str(z["set"]), kslots=str(z["kslots"]))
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


def link_gbm(seed):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    return H(max_iter=250, learning_rate=.08, max_leaf_nodes=31, l2_regularization=1.0, max_features=.7, random_state=seed)


def fit_link(G, tr):
    """связь кусков — пять бустингов на подвыборках (один бросало от запуска к запуску), неотрицательная метрика «та же линия», местный переход"""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression as LR
    from auto.line_choice import Bag
    c = lambda i: np.concatenate([G[s][i] for s in tr]); m = Bag(link_gbm, 5, .7).fit(c(0), c(1)); X, y = c(2), c(3); s = X.mean(0) + 1e-6; w = np.zeros(10); act = list(range(10))
    while act:                                                                              # веса метрики неотрицательны
        q = LR(max_iter=500, class_weight="balanced").fit(X[:, act] / s[act], y)
        if (q.coef_[0] >= 0).all(): w[act] = q.coef_[0] / s[act]; break
        act = [i for i, v in zip(act, q.coef_[0]) if v > 0]
    Z = c(4); return m, w, H(max_iter=200, learning_rate=.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(Z, np.tile([1, 1, 0, 0], len(Z) // 4))


def cmd_models(a):
    """по фолду: модели видели только чужие скважины; сеть отпечатка у каждого листа — тоже вне его фолда"""
    from multiprocessing import Pool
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
        m, w, h = fit_link(G, tr); f = D / f"{a.name}_{k}.pkl"; pickle.dump((m, w, h), open(f.with_suffix(".tmp"), "wb"), protocol=4); f.with_suffix(".tmp").replace(f)
        au.append(roc_auc_score(c(1, te), m.predict_proba(c(0, te))[:, 1])); ai.append(roc_auc_score(c(3, te), c(2, te) @ w)); z = -np.log(np.clip(h.predict_proba(c(4, te))[:, 1], 1e-4, 1)).reshape(-1, 4); al.append(float(np.mean(z[:, 0] + z[:, 1] < z[:, 2] + z[:, 3])))
        print(f"  фолд {k}: вне скважин — связь AUC {au[-1]:.4f}, «та же линия» AUC {ai[-1]:.3f}, слияние верно {al[-1]:.1%} из {len(z)}; {time.time() - T0:.0f} с")
    print(f"★ среднее: связь {np.mean(au):.4f}, «та же линия» {np.mean(ai):.3f}, слияние {np.mean(al):.1%}; {time.time() - T0:.0f} с\n=== RGMODELS DONE ===")


MODS = {}


def honest_fast(ct, tc, gt, tg):
    """ответ `_line_choice_scan.honest_d` (да / нет) без лишней работы: покрытие — сразу, расстояния — не дальше 4 px, дерево пути строится, только если нужно"""
    com = np.array([y for y in gt if y in ct], int)
    if len(com) < 30 or len(com) / max(1, len(gt)) < .9: return False
    d, _ = tg.query(np.stack([com, [ct[int(y)] for y in com]], 1).astype(float), distance_upper_bound=4.0)
    if not np.median(d) <= 3: return False
    d, _ = tc().query(np.stack([com, [gt[int(y)] for y in com]], 1).astype(float), distance_upper_bound=4.0); return bool(np.median(d) <= 3)


def solve_track(job):
    """решения трека — тем же кодом, что в проде (`auto.joint_trace.solve`); честность путей по слотам — для критерия (а)"""
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _cand_ceiling import _tree
    from _rg_events import src
    from _rg_solve import pack
    from auto.joint_trace import solve
    stem, emb, k, a = job; f = ALL / "paths" / a["out"] / (stem + ".pkl"); t0 = time.time()
    try:
        if (emb, k) not in MODS: MODS[emb, k] = pickle.load(open(ALL / "models" / f"{emb}_{k}.pkl", "rb"))
        r = rec_of(stem, emb); D = solve(r, MODS[emb, k], a["opt"]); res = dict(sheet=r["sheet"], track=r["track"], k=r["k"], set=r["set"], slots=r["slots"], paths=[pack(d) for d, _ in D], conf=[z for _, z in D], hon=[])
        G = {c["name"]: dense(c) for c in extract(str(src()[r["sheet"]]))["curves"]}; TR = {}
        def tree(i):
            if i not in TR: TR[i] = _tree(D[i][0])
            return TR[i]
        for s in r["slots"]:
            g = G.get(s["name"])
            if not s["truth"] or not g or len(g) < 50: continue
            tg = _tree(g); res["hon"].append((s["name"], bool(s["had"]), bool(s["out"]), [honest_fast(d, lambda i=i: tree(i), g, tg) for i, (d, _) in enumerate(D)]))
        pickle.dump(res, open(f.with_suffix(".tmp"), "wb"), protocol=4); f.with_suffix(".tmp").replace(f); k0 = [c["set"] == 0 for c in res["conf"]]; return stem, [(h[1], h[2], any(x and y for x, y in zip(h[3], k0)), any(h[3])) for h in res["hon"]], res["set"], time.time() - t0
    except Exception as e:
        return stem, f"{type(e).__name__}: {e}", "", time.time() - t0


def over_one(stem):
    """готовые куски трека + связи внахлёст (скан не нужен) + метки: эталон сам перешёл с куска на кусок"""
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _rg_events import src
    from _rg_link import over_labels
    from auto.joint_trace import over_links, NF
    f = ALL / "feats" / (stem + ".pkl")
    try:
        r = pickle.load(open(f, "rb"))
        if r["F"].shape[1] == NF: return stem, 0
        names = {s["name"] for s in r["slots"]}; G = {c["name"]: dense(c) for c in extract(str(src()[r["sheet"]]))["curves"] if c["name"] in names}; G = {k: g for k, g in G.items() if len(g) >= 50}
        I2, F2 = over_links(r["T"], r["E"], r["B"], r["ED"], r["k"]); ov = over_labels(r["T"], G, r["y0"], r["x0"]); S = {(i, j) for (i, g), s in ov.items() for j in s}; pad = np.full((len(r["F"]), 4), np.nan); pad[:, 3] = 0
        r.update(IJ=np.concatenate([r["IJ"], I2]), F=np.concatenate([np.concatenate([r["F"], pad], 1), F2]), lab=np.concatenate([r["lab"], np.array([(int(i), int(j)) in S for i, j in I2], bool)]))
        pickle.dump(r, open(f.with_suffix(".tmp"), "wb"), protocol=4); f.with_suffix(".tmp").replace(f); return stem, len(I2)
    except Exception as e:
        return stem, f"{type(e).__name__}: {e}"


def cmd_over(a):
    from multiprocessing import Pool
    fs = sorted(f.stem for f in (ALL / "feats").glob("*.pkl")); T0 = time.time(); n = k = 0
    with Pool(a.procs) as p:
        for s, c in p.imap_unordered(over_one, fs):
            n += 1; k += c if isinstance(c, int) else 0
            if isinstance(c, str): print("  ПРОПУСК", s[:50], c[:140])
            if n % 250 == 0: print(f"  {n} / {len(fs)}, связей внахлёст {k}, {time.time() - T0:.0f} с")
    print(f"треков {n}, связей внахлёст {k}, {time.time() - T0:.0f} с\n=== RGOVER DONE ===")


def cmd_solve(a):
    from multiprocessing import Pool
    from auto.joint_trace import OPT
    F = fold_of(); W = json.loads((ALL / "wells.json").read_text(encoding="utf-8")); a.out = a.out or a.name; d = ALL / "paths" / a.out; d.mkdir(parents=True, exist_ok=True); T0 = time.time(); hA = {l.strip() for l in (TS / "holdoutA_sheets.txt").read_text(encoding="utf-8").splitlines()}
    fs = [f.stem for f in sorted((ALL / "feats").glob("*.pkl"), key=lambda f: -f.stat().st_size) if (ALL / "emb" / a.name / (f.stem + ".npy")).exists() and not (d / f.name).exists()]; i0, n0 = (int(x) for x in a.shard.split("/")); fs = [s for s in fs if hash_shard(s, n0) == i0]; opt = dict(out=a.out, opt=dict(OPT, lam=a.lam, restart=a.restart, eta=a.eta, sweeps=a.sweeps, swap=a.swap, gate=tuple(float(x) for x in a.gate.split(",")) if a.gate else None, pass2=a.pass2, split=tuple(float(x) for x in a.split.split(",")) if a.split else None, sets=tuple((k, o, a.temp or t) for k, o, t in OPT["sets"]))); R = []; n = 0
    if a.only:                                                                              # §6.416: только названные дорожки (файл со строками «лист__tN»)
        w = set(Path(a.only).read_text(encoding="utf-8").split("\n")); fs = [s for s in fs if s in w]
    if a.limit: fs = [fs[int(i)] for i in np.linspace(0, len(fs) - 1, a.limit)]
    print(f"треков к решению {len(fs)}")
    with Pool(a.procs) as p:
        for s, x, st, sec in p.imap_unordered(solve_track, [(s, a.name, F.get(W[s], UNK), opt) for s in fs]):
            n += 1
            if isinstance(x, str): print("  ПРОПУСК", s[:50], x[:140])
            if n % 100 == 0: print(f"  {n} / {len(fs)}, {time.time() - T0:.0f} с")
    for f in d.glob("*.pkl"):                                                               # сводка — по всем файлам, не только по этому запуску
        r = pickle.load(open(f, "rb")); k0 = [c["set"] == 0 for c in r["conf"]]; R += [(h[1], h[2], any(x and y for x, y in zip(h[3], k0)), any(h[3]), r["sheet"] in hA) for h in r["hon"]]
    A = np.array(R, bool).reshape(-1, 5)
    for nm, m in (("без честного кандидата", ~A[:, 0]), ("кандидат есть, выдача нечестна", A[:, 0] & ~A[:, 1]), ("выдача честна", A[:, 0] & A[:, 1]), ("  сорт A, без честного кандидата", ~A[:, 0] & A[:, 4]), ("  сорт A, выдача честна", A[:, 0] & A[:, 1] & A[:, 4])): print(f"  {nm}: честный путь среди K у {A[m, 2].sum()} из {m.sum()} = {A[m, 2].mean() if m.any() else 0:.1%}; все решения вместе — {A[m, 3].sum()} = {A[m, 3].mean() if m.any() else 0:.1%}")
    print(f"треков {n}, {time.time() - T0:.0f} с\n=== RGSOLVE DONE ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["maps", "feats", "over", "embed", "models", "solve"]); ap.add_argument("--shard", default="0/1"); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--name", default="rn34"); ap.add_argument("--per", type=int, default=110); ap.add_argument("--rev", action="store_true"); ap.add_argument("--links", type=int, default=12000); ap.add_argument("--out", default=""); ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--restart", type=float, default=60.0); ap.add_argument("--temp", type=float, default=0.0, help="одно T на все решения (0 — как в auto.joint_trace.OPT)"); ap.add_argument("--eta", type=float, default=4.0); ap.add_argument("--sweeps", type=int, default=3); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--swap", type=int, default=0, help="§6.412: раундов обмена хвостами у пар линий"); ap.add_argument("--gate", default="", help="§6.413: чужая тушь, d0,d1,g"); ap.add_argument("--pass2", type=int, default=0, help="§6.413: повторов потока с этой наградой"); ap.add_argument("--split", default="", help="§6.416: колонки порознь — выход за край, вес чужой туши"); ap.add_argument("--only", default=""); a = ap.parse_args()
    {"maps": cmd_maps, "feats": cmd_feats, "over": cmd_over, "embed": cmd_embed, "models": cmd_models, "solve": cmd_solve}[a.cmd](a)
