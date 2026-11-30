r"""§6.393 — самопроверка листа: отделить листы (и кривые), которые не надо проверять, по признакам ТОЛЬКО из выдачи.

  _sheet_triage.py [--mode NSE28] [--workers 6]

Признаки листа: число кривых / треков / заселённость, `*_pick.json` (согласие декодера и прода по треку, источник слота),
`*_detour.json` (объезды), `*_auto.nlgx` (покрытие, сегменты уровня, близость кривых одного трека). Метки — pop 24.11.
HistGradientBoosting, OOF по скважинам (GroupKFold 5) на поле+вне; сорт A — модель на всём поле+вне, только проверка.
"""
import sys, json, argparse, hashlib, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

RP = Path(r"F:/nds/output/taskS/rp_lvl")
POP = Path(r"F:/nds/output/sample_2026-11-24/pop_curves.tsv")
ARCH = Path(r"F:/nds/projects/Archive")


def odir(mode, sheet):
    st = Path(sheet).stem
    return RP / mode / f"{st[:40]}_{hashlib.md5(st.encode('utf-8')).hexdigest()[:8]}"


def feats(job):
    mode, sheet = job
    from extract_nlgx import extract, NULL
    from _multi_replica_probe import dense
    d = odir(mode, sheet)
    got = next(iter(sorted(d.glob("*_auto.nlgx"))), None) if d.is_dir() else None
    if got is None:
        return sheet, None
    try:
        m = extract(str(got))
    except Exception:
        return sheet, None
    pk = {}
    try:
        pk = json.loads(next(d.glob("*_pick.json")).read_text(encoding="utf-8"))
    except Exception:
        pass
    det = []
    try:
        det = json.loads(next(d.glob("*_detour.json")).read_text(encoding="utf-8"))
    except Exception:
        pass
    trk = {s["name"]: s.get("track", 0) for s in pk.get("slots", [])}
    src = {s["name"]: s.get("src", "") for s in pk.get("slots", [])}
    T = {t.get("track", 0): t for t in pk.get("tracks", [])}
    da = m.get("depth_axis") or {}
    span = abs(float(da.get("bottom_y") or 0) - float(da.get("top_y") or 0)) or 1.0
    C = []
    for c in m["curves"]:
        nn = sum(1 for x in c["xs"] if x != NULL)
        if (trk and c["name"] not in trk) or (not trk and nn < 50):     # служебные кривые выдачи («DA1», 33 точки)
            continue
        xd = dense(c)
        segs = c.get("segments") or []
        lv_rows = sum(int(b) - int(a) + 1 for a, b, l in segs if int(l) > 0)
        C.append(dict(name=c["name"], track=trk.get(c["name"], 0), src=src.get(c["name"], ""), xd=xd,
                      cov=len(xd) / span, nn=nn, nseg=len(segs), maxlv=max([int(l) for _, _, l in segs] or [0]),
                      lvfrac=lv_rows / max(1, len(xd)),
                      xstd=float(np.std(list(xd.values()))) if xd else 0.0))
    occ = collections.Counter(c["track"] for c in C)
    # близость кривых одного трека
    for c in C:
        c["near_med"], c["near_frac"] = 999.0, 0.0
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            if C[i]["track"] != C[j]["track"]:
                continue
            com = set(C[i]["xd"]) & set(C[j]["xd"])
            if len(com) < 30:
                continue
            dx = np.array([abs(C[i]["xd"][y] - C[j]["xd"][y]) for y in com])
            md, fr = float(np.median(dx)), float(np.mean(dx < 6))
            for k in (i, j):
                C[k]["near_med"] = min(C[k]["near_med"], md)
                C[k]["near_frac"] = max(C[k]["near_frac"], fr)
    ndet = collections.Counter(x.get("curve") for x in det)
    curves = []
    for c in C:
        t = T.get(c["track"], {})
        curves.append(dict(
            name=c["name"], occ=occ[c["track"]], cov=c["cov"], nn=c["nn"], nseg=c["nseg"], maxlv=c["maxlv"], lvfrac=c["lvfrac"],
            xstd=c["xstd"], near_med=min(c["near_med"], 300.0), near_frac=c["near_frac"],
            src_dec=float(c["src"] == "dec"), src_prod=float(c["src"] == "prod"),
            t_agree_med=float(t.get("agree_med", -1) or -1), t_agree_frac=float(t.get("agree_frac", -1) or -1),
            t_len_ratio=float(t.get("len_ratio", -1) or -1), t_spread=float(t.get("spread", -1) or -1),
            t_dec=float(bool(t.get("dec"))), t_ndiff=float(abs((t.get("n_dec") or 0) - (t.get("n_prod") or 0))),
            ndet=ndet.get(c["name"], 0)))
    if not curves:
        return sheet, None
    A = lambda k: [x[k] for x in curves]
    sf = dict(n=len(curves), ntr=len(occ), maxocc=max(occ.values()), flips=sum(1 for s in pk.get("slots", []) if s.get("flip")),
              gated=float(bool(pk.get("gated"))),
              cov_min=min(A("cov")), cov_mean=float(np.mean(A("cov"))), nseg_max=max(A("nseg")), maxlv=max(A("maxlv")),
              lvfrac_mean=float(np.mean(A("lvfrac"))), near_med_min=min(A("near_med")), near_frac_max=max(A("near_frac")),
              src_dec=float(np.mean(A("src_dec"))), agree_med_max=max(A("t_agree_med")), agree_frac_min=min(A("t_agree_frac")),
              len_ratio_min=min(A("t_len_ratio")), spread_max=max(A("t_spread")), ndiff_max=max(A("t_ndiff")),
              ndet=len(det), det_pmin=min([x.get("p", 1.0) for x in det] or [1.0]))
    return sheet, dict(sheet=sf, curves=curves)


def prec_at(y, s, cov):
    o = np.argsort(-s)
    k = max(1, int(round(cov * len(y))))
    return float(np.mean(y[o[:k]]))


def cov_at(y, s, prec):
    o = np.argsort(-s)
    cs = np.cumsum(y[o]) / np.arange(1, len(y) + 1)
    ok = np.where(cs >= prec)[0]
    return float((ok.max() + 1) / len(y)) if len(ok) else 0.0


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--perms", type=int, default=0, help="только лист: N перестановок скважин по фолдам (устойчивость)")
    a = ap.parse_args()
    well = {q.name: q.parent.parent.name for q in ARCH.glob("*/wlg/*.nlgx")}
    lab = collections.defaultdict(dict)          # (часть, лист) → {кривая: причина}
    for ln in POP.read_text(encoding="utf-8").splitlines()[1:]:
        f = ln.split("\t")
        if len(f) >= 5:
            lab[(f[0], f[1])][f[2]] = f[4]
    sheets = sorted({s for _, s in lab})
    F = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (s, r) in enumerate(ex.map(feats, [(a.mode, s) for s in sheets], chunksize=8)):
            if r is not None:
                F[s] = r
            if (i + 1) % 500 == 0:
                print(f"  прочитано {i + 1}", flush=True)
    print(f"листов pop {len(sheets)}, с выдачей {len(F)}", flush=True)
    SK = None
    rows_s, rows_c = [], []
    for (part, s), cv in lab.items():
        if s not in F:
            continue
        sf = F[s]["sheet"]
        SK = SK or list(sf)
        g = well.get(s, "A:" + s) if part != "сорт A" else "A:" + s
        rows_s.append((part, g, [sf[k] for k in SK], float(all(v == "верно" for v in cv.values())), sf["n"]))
        for c in F[s]["curves"]:
            if c["name"] in cv:
                CK = [k for k in c if k != "name"]
                rows_c.append((part, g, [c[k] for k in CK] + [sf[k] for k in SK], float(cv[c["name"]] == "верно"), c["occ"]))
    if a.perms:
        tr = [r for r in rows_s if r[0] != "сорт A"]; te = [r for r in rows_s if r[0] == "сорт A"]
        X = np.array([r[2] for r in tr], float); y = np.array([r[3] for r in tr]); g = [r[1] for r in tr]
        Xa = np.array([r[2] for r in te], float); ya = np.array([r[3] for r in te])
        P, PA = [], []
        for seed in range(a.perms):
            ug = sorted(set(g)); rng = np.random.default_rng(seed); rng.shuffle(ug)
            fold = {w: i % 5 for i, w in enumerate(ug)}
            fo = np.array([fold[w] for w in g])
            oof = np.zeros(len(y))
            for k in range(5):
                mdl = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                                     random_state=seed).fit(X[fo != k], y[fo != k])
                oof[fo == k] = mdl.predict_proba(X[fo == k])[:, 1]
            o = np.argsort(-oof); thr = oof[o[int(round(0.35 * len(y))) - 1]]
            mdl = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                                 random_state=seed).fit(X, y)
            sel = mdl.predict_proba(Xa)[:, 1] >= thr
            P.append(prec_at(y, oof, 0.35)); PA.append(float(ya[sel].mean()) if sel.any() else float("nan"))
            print(f"  перестановка {seed}: лист OOF@35% {P[-1]:.1%}, сорт A {PA[-1]:.1%} (отобрано {sel.mean():.1%})", flush=True)
        print(f"★ устойчивость ({a.perms} перестановок скважин): OOF@35% медиана {np.median(P):.1%} [{min(P):.1%}..{max(P):.1%}], "
              f"сорт A медиана {np.nanmedian(PA):.1%} [{np.nanmin(PA):.1%}..{np.nanmax(PA):.1%}]")
        return
    res = {}
    for lvl, R, cov, base_name in (("лист", rows_s, 0.35, "одна кривая на листе"), ("кривая", rows_c, 0.50, "одна кривая на треке")):
        tr = [r for r in R if r[0] != "сорт A"]
        te = [r for r in R if r[0] == "сорт A"]
        X = np.array([r[2] for r in tr], float); y = np.array([r[3] for r in tr]); g = np.array([r[1] for r in tr])
        oof = np.zeros(len(y))
        for f_tr, f_te in GroupKFold(5).split(X, y, g):
            mdl = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                                 random_state=0).fit(X[f_tr], y[f_tr])
            oof[f_te] = mdl.predict_proba(X[f_te])[:, 1]
        base = np.array([r[4] == 1 for r in tr])
        o = np.argsort(-oof); k = max(1, int(round(cov * len(y)))); thr = oof[o[k - 1]]
        p = prec_at(y, oof, cov)
        print(f"\n## {lvl}: поле+вне {len(y)}, верных целиком {y.mean():.1%}")
        print(f"  база «{base_name}»: покрытие {base.mean():.1%}, точность {y[base].mean():.1%}")
        for cv_ in (0.2, 0.35, 0.5, 0.65):
            print(f"  OOF покрытие {cv_:.0%} → точность {prec_at(y, oof, cv_):.1%}")
        for pr in (0.8, 0.85, 0.9, 0.95):
            print(f"  OOF точность {pr:.0%} → покрытие {cov_at(y, oof, pr):.1%}")
        mdl = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                             random_state=0).fit(X, y)
        pa = float("nan")
        if te:
            Xa = np.array([r[2] for r in te], float); ya = np.array([r[3] for r in te])
            sa = mdl.predict_proba(Xa)[:, 1]
            sel = sa >= thr
            pa = float(ya[sel].mean()) if sel.any() else float("nan")
            print(f"  сорт A: {len(ya)}, верных {ya.mean():.1%}; порог OOF-{cov:.0%} отбирает {sel.mean():.1%}, точность {pa:.1%}; "
                  f"база: покрытие {np.mean([r[4] == 1 for r in te]):.1%}, точность {ya[np.array([r[4] == 1 for r in te])].mean():.1%}")
        res[lvl] = (p, pa)
    ok = res["лист"][0] >= 0.90 and res["лист"][1] >= 0.85
    print(f"\n★ КРИТЕРИЙ §6.393: лист OOF@35% {res['лист'][0]:.1%} ≥ 90%, сорт A {res['лист'][1]:.1%} ≥ 85% → "
          f"{'ФЛАГ В ОТГРУЗКУ' if ok else '⛔'}; справочно кривая OOF@50% {res['кривая'][0]:.1%}")


if __name__ == "__main__":
    main()
