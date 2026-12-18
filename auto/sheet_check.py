"""§6.397: самопроверка листа — оценка «все кривые листа верны» по признакам ТОЛЬКО из выдачи (после записи nlgx).

Признаки (§6.393): число кривых / треков / заселённость, `<stem>_pick.json` (согласие декодера и прода по треку, источник слота, обмены),
`<stem>_detour.json` (объезды), `<stem>_auto.nlgx` (покрытие, сегменты уровня, близость кривых одного трека). Учитываются только кривые
слотов `pick.json` — служебная кривая «DA1» выдачи (~33 точки) иначе ломает счёт (§6.393).
Модель — `HistGradientBoostingClassifier` (`digitizer/rnd/_sheet_triage.py --save-model`), pickle {"model", "keys"}.
Итог — `<stem>_check.json` {"p_all_ok": …}; порядок проверки партии — по возрастанию p_all_ok. Трассы не меняются.
"""
import json, collections
from pathlib import Path
import numpy as np

_MODELS = Path(__file__).resolve().parent / "models"
_CACHE = {}
NULL_X = -9999.0


def _dense(curve, max_gap=200):
    """вершины полилинии nlgx → {строка: x} с интерполяцией разрывов ≤ max_gap (как `_multi_replica_probe.dense`)"""
    from extract_nlgx import NULL
    pts = [(curve["top_y"] + i, x) for i, x in enumerate(curve["xs"]) if x != NULL]
    out = {}
    for (y0v, x0v), (y1v, x1v) in zip(pts, pts[1:]):
        out[y0v] = float(x0v)
        if 0 < y1v - y0v <= max_gap:
            for yy in range(y0v + 1, y1v):
                out[yy] = x0v + (x1v - x0v) * (yy - y0v) / (y1v - y0v)
    if pts:
        out[pts[-1][0]] = float(pts[-1][1])
    return out


def features(nlgx, pick, det):
    """nlgx — путь выдачи; pick / det — разобранные JSON (или {} / []) → {"sheet": {...}, "curves": [...]} или None"""
    from extract_nlgx import extract, NULL
    m = extract(str(nlgx))
    trk = {s["name"]: s.get("track", 0) for s in pick.get("slots", [])}
    src = {s["name"]: s.get("src", "") for s in pick.get("slots", [])}
    T = {t.get("track", 0): t for t in pick.get("tracks", [])}
    da = m.get("depth_axis") or {}
    span = abs(float(da.get("bottom_y") or 0) - float(da.get("top_y") or 0)) or 1.0
    C, empty = [], []
    for c in m["curves"]:
        nn = sum(1 for x in c["xs"] if x != NULL)
        if nn < EMPTY_NN and not c["name"].startswith("DA"):
            empty.append(c["name"])              # 18.12: пустые — и вне слотов `pick.json`
        if (trk and c["name"] not in trk) or (not trk and nn < 50):
            continue
        xd = _dense(c)
        segs = c.get("segments") or []
        lv_rows = sum(int(b) - int(a) + 1 for a, b, l in segs if int(l) > 0)
        C.append(dict(name=c["name"], track=trk.get(c["name"], 0), src=src.get(c["name"], ""), xd=xd,
                      cov=len(xd) / span, nn=nn, nseg=len(segs), maxlv=max([int(l) for _, _, l in segs] or [0]),
                      lvfrac=lv_rows / max(1, len(xd)),
                      xstd=float(np.std(list(xd.values()))) if xd else 0.0))
    if not C:
        return None
    occ = collections.Counter(c["track"] for c in C)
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
    A = lambda k: [x[k] for x in curves]
    sf = dict(n=len(curves), ntr=len(occ), maxocc=max(occ.values()), flips=sum(1 for s in pick.get("slots", []) if s.get("flip")),
              gated=float(bool(pick.get("gated"))),
              cov_min=min(A("cov")), cov_mean=float(np.mean(A("cov"))), nseg_max=max(A("nseg")), maxlv=max(A("maxlv")),
              lvfrac_mean=float(np.mean(A("lvfrac"))), near_med_min=min(A("near_med")), near_frac_max=max(A("near_frac")),
              src_dec=float(np.mean(A("src_dec"))), agree_med_max=max(A("t_agree_med")), agree_frac_min=min(A("t_agree_frac")),
              len_ratio_min=min(A("t_len_ratio")), spread_max=max(A("t_spread")), ndiff_max=max(A("t_ndiff")),
              ndet=len(det), det_pmin=min([x.get("p", 1.0) for x in det] or [1.0]))
    return dict(sheet=sf, curves=curves, empty=empty)


def features_dir(out, stem):
    """признаки по каталогу выдачи: `<stem>_auto.nlgx`, `<stem>_pick.json`, `<stem>_detour.json`"""
    out = Path(out)
    nl = out / f"{stem}_auto.nlgx"
    if not nl.is_file():
        return None
    rd = lambda p, d: json.loads(p.read_text(encoding="utf-8")) if p.is_file() else d
    try:
        pick = rd(out / f"{stem}_pick.json", {}); det = rd(out / f"{stem}_detour.json", [])
    except Exception:
        pick, det = {}, []
    return features(nl, pick, det)


def _load(spec):
    if spec not in _CACHE:
        import pickle
        p = Path(spec)
        if not p.is_file():
            p = _MODELS / spec
        _CACHE[spec] = pickle.load(open(p, "rb")) if p.is_file() else None
    return _CACHE[spec]


EMPTY_NN = 50          # 18.12: кривая выдачи с < 50 точками — пустая, заведомо неверна (FINAL: 25 таких на 13 листах, места 435 / 980 / 2016)


def empty_curves(F):
    return sorted(set((F or {}).get("empty", [])) | {c["name"] for c in (F or {}).get("curves", []) if c["nn"] < EMPTY_NN})


def score(spec, F):
    M = _load(spec)
    if M is None or F is None:
        return None
    if empty_curves(F):
        return 0.0
    x = np.array([[F["sheet"][k] for k in M["keys"]]], float)
    return float(M["model"].predict_proba(x)[0, 1])


def score_curves(spec, F):
    """§6.398: {имя кривой: P(кривая верна)} — модель кривых {"model", "ckeys", "keys"}"""
    M = _load(spec) if spec else None
    if M is None or F is None:
        return {}
    X = np.array([[c[k] for k in M["ckeys"]] + [F["sheet"][k] for k in M["keys"]] for c in F["curves"]], float)
    P = M["model"].predict_proba(X)[:, 1]
    return {c["name"]: (0.0 if c["nn"] < EMPTY_NN else round(float(p), 4)) for c, p in zip(F["curves"], P)}


def check_pass(spec, out, stem, curve_spec=""):
    """пишет `<stem>_check.json`; никогда не роняет отгрузку"""
    try:
        F = features_dir(out, stem)
        p = score(spec, F)
        if p is None:
            return None
        rec = dict(p_all_ok=round(p, 4), n=F["sheet"]["n"], model=str(spec))
        pc = score_curves(curve_spec, F)
        if pc:
            rec["curves"] = dict(sorted(pc.items(), key=lambda kv: kv[1]))
            rec["curve_model"] = str(curve_spec)
        (Path(out) / f"{stem}_check.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        return p
    except Exception:
        return None
