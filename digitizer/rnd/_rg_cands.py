r"""_rg_cands.py — §6.411 ШАГ 6: пути совместного ведения → кандидаты выбора трассы для слота.

Прежний скан (`line_choice_r` / `line_choice_out_r`) не пересчитывается: по листу дописываются только новые кандидаты (в конец списка — тот же
порядок, что у `emit._line_choice_pass`, когда кэш путей стоит последним в `--extra-cache`). За одно чтение скана — всё, что нужно модели:
стиль, извилистость, метки, признак сети туши (по готовой карте вне фолда), кусочки для сети трассы, а у ВСЕХ кандидатов — перекрытие с путями.

  _rg_cands.py cache --name rn34     all/paths/<имя> → кэш `alt` на лист: taskS/rungraph/all/cache/<имя>/<лист>.pkl (для повтора)
  _rg_cands.py scan  --name rn34     дополненные записи → taskS/line_choice_<суффикс>, line_choice_out_<суффикс>; кусочки → all/tpatch/<имя>
  _rg_cands.py cnn   --name rn34     оценка новых кандидатов готовыми сетями трассы v19e (вне фолда) + признаки → trace_cnn_<суффикс>.pkl, segfeat_<суффикс>.pkl
"""
import sys, os, argparse, pickle, json, time, hashlib, re
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from pathlib import Path
import numpy as np
from _segpath_var import sheet_dir, TS

ALL = TS / "rungraph" / "all"
XF = [("tcache_pk3", "alt"), ("tcache_inert", "extra"), ("tcache_seg", "alt"), ("tcache_seg", "extra"), ("tcache_segraw_f", "alt"), ("tcache_segraw_f", "extra")]
XO = [("tcache_out", "extra"), ("tcache_out_inert", "extra"), ("tcache_out_seg", "alt"), ("tcache_out_seg", "extra"), ("tcache_out_segraw", "alt"), ("tcache_out_segraw", "extra")]
from auto.line_choice import JOINT as CONF
SRC = {}


def src():
    if not SRC:
        SRC.update({q.name: q for q in Path(r"F:\nds\projects\Archive").glob("*/wlg/*.nlgx")})
    return SRC


def paths_of(name, key):
    """→ [(трек, строки, x, уверенность)] по листу"""
    out = []
    for f in sorted((ALL / "paths" / name).glob(key.replace("[", "[[]") + "__t*.pkl")):
        r = pickle.load(open(f, "rb"))
        out += [(int(r["track"]), ys, xs, c) for (ys, xs), c in zip(r["paths"], r["conf"])]
    return out


def cache_one(job):
    """кэш листа: alt = [(Line, (ys, xs))] — Line копируется с пути того же трека, границы — свои; уверенность — в L.joint"""
    import copy
    key, name, tdir = job; o = ALL / "cache" / name / (key + ".pkl"); P = paths_of(name, key)
    c = pickle.load(open(TS / tdir / (key + ".pkl"), "rb")); base = [L for L, _ in list(c["traces"] or []) + list(c["alt"] or [])]; alt = []
    if not base:
        return key, 0
    for t, ys, xs, cf in P:
        L = copy.copy(next((b for b in base if b.track_index == t), base[0])); L.track_index = t; L.x_center = float(np.median(xs)); L.x_lo, L.x_hi = float(xs.min()), float(xs.max()); L.y0, L.y1 = int(ys[0]), int(ys[-1]); L.row_cov = float(cf["ink"]); L.joint = dict(cf); alt.append((L, (ys, xs)))
    pickle.dump(dict(alt=alt), open(o.with_suffix(".tmp"), "wb"), protocol=4); o.with_suffix(".tmp").replace(o); return key, len(alt)


def cmd_cache(a):
    from multiprocessing import Pool
    d = ALL / "cache" / a.name; d.mkdir(parents=True, exist_ok=True); keys = sorted({f.stem.rsplit("__t", 1)[0] for f in (ALL / "paths" / a.name).glob("*.pkl")}); T0 = time.time()
    J = [(k, a.name, t) for k in keys for t in (["tcache"] if (TS / "tcache" / (k + ".pkl")).exists() else ["tcache_out"] if (TS / "tcache_out" / (k + ".pkl")).exists() else [])]
    with Pool(a.procs) as p: n = [x[1] for x in p.imap_unordered(cache_one, J)]
    print(f"★ кэш путей: листов {len(n)} из {len(keys)}, путей {sum(n)}, {time.time() - T0:.0f} с → {d}")


def scan_one(job):
    try:
        return _scan(job)
    except Exception as e:                                                                 # лист остаётся в наборе со старыми кандидатами — иначе сдвинутся фолды скважин
        try:
            rec = pickle.load(open(job[0], "rb")); rec["joint"] = {}; rec["n_old"] = len(rec["cands"]); of = Path(job[2]) / Path(job[0]).name; pickle.dump(rec, open(of.with_suffix(".tmp"), "wb"), protocol=4); of.with_suffix(".tmp").replace(of); add = "перенесён без новых кандидатов"
        except Exception as e2:
            add = f"⛔ и не перенесён: {type(e2).__name__}"
        return job[0], f"{type(e).__name__}: {str(e)[:140]} — {add}"


def ahead(J, done, lead):
    """сканы и кэши следующих листов — в память системы заранее и по одному файлу: рабочие не дёргают головку диска наперегонки"""
    for i, (recf, _, _, tdir, ex) in enumerate(J):
        while i > done[0] + lead:
            time.sleep(.2)
        if i < done[0]:
            continue
        try:
            key = sheet_dir(src()[pickle.load(open(recf, "rb"))["sheet"]]); c = pickle.load(open(TS / tdir / (key + ".pkl"), "rb"))
            for q in [c["image"]] + [TS / d / (key + ".pkl") for d in dict(ex)]:
                if os.path.exists(q):
                    with open(q, "rb", buffering=0) as h:
                        while h.read(1 << 24): pass
        except Exception:
            pass


def _scan(job):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from _cand_ceiling import _tree, dense_tr
    from _line_choice_scan import honest_d, rough_robust
    from auto import name_style as NS, level_ink as LI
    recf, name, outd, tdir, ex = job; h = Path(recf).stem; of = Path(outd) / (h + ".pkl")
    if of.exists():
        return recf, 0
    rec = pickle.load(open(recf, "rb")); sh = rec["sheet"]; q = src()[sh]; key = sheet_dir(q); P = paths_of(name, key); CS = rec["cands"]; n0 = len(CS); un = lambda t: dict(zip(t[0].tolist(), t[1].tolist())); jo = {}
    if P:
        c = pickle.load(open(TS / tdir / (key + ".pkl"), "rb")); xs_ = []
        for d_, f_ in ex:
            xp = TS / d_ / (key + ".pkl"); xs_ += (pickle.load(open(xp, "rb")).get(f_) or []) if xp.exists() else []
        OLD = [dense_tr(un(c["traces"][s["idx"]][1] if s["src"] == "prod" else c["alt"][s["idx"]][1] if s["idx"] < 1000 else xs_[s["idx"] - 1000][1])) for s in CS]
        im = Image.open(c["image"]); rgb = np.asarray(im.convert("RGB")); gray = np.asarray(im.convert("L")); paper = LI.paper_of(gray); pp = paper.astype(np.int16); H_, W_ = gray.shape; mp = {}
        for f in (ALL / "maps").glob(key.replace("[", "[[]") + "__t*.npz"):
            z = np.load(f); mp[int(z["track"])] = (z["P"], int(z["y0"]), int(z["x0"]))
        keys = [(s["y0"], s["y1"], s["xs_q"]) for s in CS]; NEW, X, SG = [], [], []
        for i, (t, ys, xs, cf) in enumerate(P):
            d = dense_tr(dict(zip(ys.tolist(), xs.tolist()))); ys = np.array(sorted(d)); xs = np.array([d[y] for y in ys]); k3 = (int(ys[0]), int(ys[-1]), np.percentile(xs, [10, 50, 90]))
            if len(d) < 50 or any(abs(k3[0] - a_) <= 5 and abs(k3[1] - b_) <= 5 and np.all(np.abs(k3[2] - q_) <= 2) for a_, b_, q_ in keys):
                continue
            keys.append(k3); st = NS.style_along(rgb, gray, paper, ys[::8], xs[::8]); CS.append(dict(src="dec", idx=100000 + i, n=len(d), y0=k3[0], y1=k3[1], xs_q=k3[2], style=st, rough=rough_robust(xs))); NEW.append((d, t, cf))
            M, my, mx = mp[t]; yy = ys[::2] - my; xx = np.round(xs[::2]).astype(int) - mx; m = (yy >= 0) & (yy < M.shape[0]); v = np.max([M[yy[m], np.clip(xx[m] + o, 0, M.shape[1] - 1)] for o in (-1, 0, 1)], 0) / 255.0; SG.append((float(v.mean()), float((v > .5).mean())))
            B = np.zeros((8, 2, 40, 40), np.uint8)
            for j, y in enumerate(ys[np.linspace(0, len(ys) - 1, 10).round().astype(int)[1:-1]]):
                x, y = int(round(d[int(y)])), int(y); a0, b0 = y - 20, x - 20; ya, yb, xa, xb = max(0, a0), min(H_, a0 + 40), max(0, b0), min(W_, b0 + 40)
                if ya >= yb or xa >= xb: continue
                B[j, 0, ya - a0:yb - a0, xa - b0:xb - b0] = np.clip(pp[ya:yb, None] - gray[ya:yb, xa:xb].astype(np.int16), 0, 255).astype(np.uint8)
                for r_ in range(ya, yb):
                    if r_ in d:
                        u = int(round(d[r_])) - b0
                        if 0 <= u < 40: B[j, 1, r_ - a0, max(0, u - 1):u + 2] = 255
            X.append(B)
        mt = extract(str(q)); from auto import meta as M_; fc = {cc["name"]: cc for cc in mt["curves"] if M_.mnem_root(cc["name"]) != "DA"}; got = next((TS / "rp_lvl" / "NS" / key).glob("*_auto.nlgx"), None); W = {cc["name"]: dense(cc) for cc in extract(str(got))["curves"] if M_.mnem_root(cc["name"]) != "DA"} if got else {}
        used = {}
        for wn, w in W.items():
            if len(w) < 50: continue
            for j, (d, _, _) in enumerate(NEW):
                com = [y for y in w if y in d]
                if len(com) >= .5 * len(w) and np.mean([abs(w[y] - d[y]) <= 1.0 for y in com[::5]]) >= .9: used.setdefault(n0 + j, wn)
        TR = [_tree(d) for d, _, _ in NEW]
        for s in rec["slots"]:
            xl, xr = s["band"]; wd = max(1.0, xr - xl); g = dense(fc[s["name"]]) if s["has_truth"] else None; tg = _tree(g) if g else None; span = max(1, s["n_rows"])
            for j, (d, _, _) in enumerate(NEW):
                k = n0 + j; u = (CS[k]["xs_q"] - xl) / wd
                if not (-.1 <= u[1] <= 1.1): continue
                ov = max(0, min(CS[k]["y1"], s["top_y"] + span - 1) - max(CS[k]["y0"], s["top_y"]) + 1) / span
                s["cands"].append(dict(k=k, u=u.tolist(), cover=ov, here=used.get(k) == s["name"], elsewhere=(k in used and used[k] != s["name"]), lab=honest_d(d, TR[j], g, tg) if g else None))
            for z in s["cands"]:                                                            # §6.412: метка чистоты — доля строк верного кандидата дальше 10 px от эталона
                if g and z["lab"] and z["lab"][0]:
                    w = OLD[z["k"]] if z["k"] < n0 else NEW[z["k"] - n0][0]; yy = np.array([y for y in w if y in g], int)[::3]
                    if len(yy): z["ext"] = float((tg.query(np.stack([yy, [w[int(y)] for y in yy]], 1).astype(float), distance_upper_bound=11.0)[0] > 10).mean())
        from auto.line_choice import joint_features
        jo = dict(enumerate(joint_features(OLD + [d for d, _, _ in NEW], [None] * n0 + [cf for _, _, cf in NEW], [(ys, xs, cf) for _, ys, xs, cf in P])))
        rec["segnew"] = {n0 + j: v for j, v in enumerate(SG)}; np.savez_compressed(ALL / "tpatch" / name / (h + ".tmp.npz"), k=np.arange(n0, n0 + len(X)), X=np.stack(X) if X else np.zeros((0, 8, 2, 40, 40), np.uint8), sheet=sh); (ALL / "tpatch" / name / (h + ".tmp.npz")).replace(ALL / "tpatch" / name / (h + ".npz"))
    rec["joint"] = jo; rec["n_old"] = n0; pickle.dump(rec, open(of.with_suffix(".tmp"), "wb"), protocol=4); of.with_suffix(".tmp").replace(of); return recf, len(CS) - n0


def whole(f):
    """файл дописан до конца? После обрыва питания последние файлы остаются на месте, но забиты нулями (28.12: лист cb53177c04c72ee2)"""
    n = f.stat().st_size
    with open(f, "rb") as h:
        x = h.read(2); h.seek(max(0, n - 64)); y = h.read()
    return (x == b"PK" and b"PK\x05\x06" in y) if f.suffix == ".npz" else (x[:1] == b"\x80" and y[-1:] == b".")


def cmd_scan(a):
    from multiprocessing import Pool
    (ALL / "tpatch" / a.name).mkdir(parents=True, exist_ok=True); J = []; T0 = time.time(); n = k = 0
    for d, td, ex in (("line_choice", "tcache", XF), ("line_choice_out", "tcache_out", XO)):
        o = TS / f"{d}_{a.sfx}"; o.mkdir(exist_ok=True)
        for f in o.glob("*.pkl"):                                                          # обрывки — пересчитать вместе с кусочками для сети
            q = ALL / "tpatch" / a.name / (f.stem + ".npz")
            if not whole(f) or (q.exists() and not whole(q)): print("  обрывок после сбоя питания, пересчёт:", f.stem); f.unlink(); q.unlink(missing_ok=True)
        J += [(str(f), a.name, str(o), td, ex) for f in sorted((TS / f"{d}_r").glob("*.pkl")) if not (o / f.name).exists()]
    if a.limit: J = [J[int(i)] for i in np.linspace(0, len(J) - 1, a.limit)]
    from threading import Thread
    done = [0]; Thread(target=ahead, args=(J, done, a.procs + 8), daemon=True).start()
    with Pool(a.procs) as p:
        for f, c in p.imap_unordered(scan_one, J):
            n += 1; done[0] = n; k += c if isinstance(c, int) else 0
            if isinstance(c, str): print("  ПРОПУСК", Path(f).stem, c)
            if n % 200 == 0: print(f"  {n} / {len(J)}, новых кандидатов {k}, {time.time() - T0:.0f} с")
    print(f"★ скан: листов {n}, новых кандидатов {k}, {time.time() - T0:.0f} с\n=== RGSCAN DONE ===")


def cmd_cnn(a):
    """те же фолды, что у `_trace_cnn.py` / стенда `--eval-out`: скважины поля + вне поля без скважин сорта A, i % 5; сорт A и прочие — сеть всего поля"""
    import torch
    from auto.trace_look import build_net
    lst = lambda f: {l.strip() for l in (TS / f).read_text(encoding="utf-8").splitlines() if l.strip()}
    FI, HO = lst("wellmap_sheets.txt"), lst("holdoutA_sheets.txt"); S = {pickle.load(open(f, "rb"))["sheet"] for d in ("line_choice_r", "line_choice_out_r") for f in (TS / d).glob("*.pkl")}; well = lambda s: src()[s].parent.parent.name if s in src() else s; HW = {well(x) for x in HO}
    F = (FI & S) | {x for x in S if x not in FI and x not in HO and well(x) not in HW}; fo = {w: i % 5 for i, w in enumerate(sorted({well(x) for x in F}))}; nets = {}
    for k in [0, 1, 2, 3, 4, "all"]:
        sd = torch.load(TS / "line_choice_v19e" / f"trace_cnn_{'all' if k == 'all' else f'f{k}'}.pt", map_location="cuda"); L = []
        for one in (sd["sds"] if isinstance(sd, dict) and "sds" in sd else [sd]): n = build_net(1).cuda().eval(); n.load_state_dict(one); L.append(n)
        nets[k] = L
    C = pickle.load(open(TS / "trace_cnn_r.pkl", "rb")); n0 = len(C); G = {}
    for f in ("segfeat_rf0.pkl", "segfeat_rf1.pkl", "segfeat_ro0.pkl", "segfeat_ro1.pkl"): G.update(pickle.load(open(TS / f, "rb")))
    for f in sorted((ALL / "tpatch" / a.name).glob("*.npz")):
        z = np.load(f); sh, X = str(z["sheet"]), z["X"]
        if not len(X): continue
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): x = torch.from_numpy(X).cuda().float() / 255; v = np.mean([torch.sigmoid(n(x).float()).cpu().numpy().ravel() for n in nets[fo[well(sh)] if sh in F else "all"]], 0)
        C.update({(sh, int(k)): float(q) for k, q in zip(z["k"], v)})
    Y, P = [], []
    for d in (f"line_choice_{a.sfx}", f"line_choice_out_{a.sfx}"):
        for f in sorted((TS / d).glob("*.pkl")):
            r = pickle.load(open(f, "rb")); sh = r["sheet"]; G.update({(sh, k): v for k, v in r.get("segnew", {}).items()}); lb = {}
            for s in r["slots"]:
                for c in s["cands"]:
                    if c["k"] >= r["n_old"] and c["lab"] is not None: lb[c["k"]] = lb.get(c["k"], False) or bool(c["lab"][0])
            for k, y in lb.items():
                if (sh, k) in C: Y.append(y); P.append(C[sh, k])
    from sklearn.metrics import roc_auc_score
    for o, f in ((C, f"trace_cnn_{a.sfx}.pkl"), (G, f"segfeat_{a.sfx}.pkl")): pickle.dump(o, open(TS / (f + ".tmp"), "wb"), protocol=4); (TS / (f + ".tmp")).replace(TS / f)
    print(f"★ сеть трассы: оценок {n0} → {len(C)}; новые кандидаты с меткой {len(Y)}, честных {sum(Y)} ({np.mean(Y):.1%}), AUC {roc_auc_score(Y, P):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cache", "scan", "cnn"]); ap.add_argument("--name", default="rn34"); ap.add_argument("--sfx", default="rg"); ap.add_argument("--procs", type=int, default=5); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args(); {"cache": cmd_cache, "scan": cmd_scan, "cnn": cmd_cnn}[a.cmd](a)
