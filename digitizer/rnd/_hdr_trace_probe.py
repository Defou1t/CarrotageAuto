r"""§6.395 — разведка: ведение по маске цвета шапки для слотов с несовпавшим цветом туши (из `hdr_pick_probe.json`, §6.394).

  _hdr_trace_probe.py [--mode NSE28] [--workers 4]
"""
import sys, json, argparse, hashlib, pickle, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")
STEP, JUMP, PEN = 2, 40, 1.0


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def fam_mask(rgb, f):
    from auto.header_swap import FAM
    a = rgb.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1); d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0 % 360.0
    lo, hi = FAM[f]
    inh = (h >= lo) & (h < hi) if lo < hi else (h >= lo) | (h < hi)
    return inh & ((mx - mn) * 255 >= 20) & (a.mean(-1) * 255 < 200)


def viterbi(rows, cents):
    """rows — номера строк; cents — список массивов центров → путь {строка: x} по строкам с маской"""
    idx = [i for i, c in enumerate(cents) if len(c)]
    if len(idx) < 30:
        return {}
    prev_c = cents[idx[0]]; cost = np.zeros(len(prev_c)); back = []
    for i in idx[1:]:
        c = cents[i]
        dx = np.abs(c[:, None] - prev_c[None, :])
        tc = cost[None, :] + PEN * dx
        tc[dx > JUMP] = np.inf
        j = np.argmin(tc, 1); nc = tc[np.arange(len(c)), j]
        if not np.isfinite(nc).any():                     # разрыв — начинаем заново от лучшего
            j = np.full(len(c), int(np.argmin(cost))); nc = np.full(len(c), float(cost.min()) + 50.0)
        back.append(j); cost = nc; prev_c = c
    k = int(np.argmin(cost)); path = {}
    for t in range(len(idx) - 1, -1, -1):
        path[rows[idx[t]]] = float(cents[idx[t]][k])
        if t > 0:
            k = int(back[t - 1][k])
    return path


def interp(path):
    ys = sorted(path); out = {}
    for y0, y1 in zip(ys, ys[1:]):
        out[y0] = path[y0]
        if y1 - y0 <= 40:
            for y in range(y0 + 1, y1):
                out[y] = path[y0] + (path[y1] - path[y0]) * (y - y0) / (y1 - y0)
    if ys:
        out[ys[-1]] = path[ys[-1]]
    return out


def cmp(a, b, base_rows):
    com = [y for y in a if y in b]
    if len(com) < 50:
        return 999.0, 0.0
    return float(np.median([abs(a[y] - b[y]) for y in com])), len(com) / max(1, base_rows)


def job(args):
    mode, sheet, src, recs = args
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    from auto import imaging as im
    im.EXIF_TRANSPOSE = False
    st = Path(sheet).stem
    od = TS / "rp_lvl" / mode / sdir(st)
    pk = next((TS / d / (sdir(st) + ".pkl") for d in ("tcache", "tcache_out") if (TS / d / (sdir(st) + ".pkl")).exists()), None)
    try:
        mt = extract(str(src)); mo = extract(str(next(od.glob("*_auto.nlgx"))))
        pick = json.loads(next(od.glob("*_pick.json")).read_text(encoding="utf-8"))
        cache = pickle.load(open(pk, "rb"))
    except Exception:
        return []
    trk = {s["name"]: s.get("track", 0) for s in pick.get("slots", [])}
    tracks = cache["frame"].tracks
    rgb = im.load_rgb(cache["image"])
    H, W = rgb.shape[:2]
    ours = {c["name"]: dense(c) for c in mo["curves"]}
    gt = {c["name"]: dense(c) for c in mt["curves"]}
    out = []
    for r in recs:
        n = r["name"]; d = ours.get(n); g = gt.get(n)
        if not d or g is None or len(g) < 200:
            continue
        ti = trk.get(n, 0)
        T = next((t for t in tracks if getattr(t, "index", None) == ti), tracks[min(ti, len(tracks) - 1)])
        x0, x1 = max(0, int(T.x_left)), min(W, int(T.x_right))
        y0, y1 = max(0, min(d)), min(H - 1, max(d))
        rows = np.arange(y0, y1 + 1, STEP)
        m = fam_mask(rgb[rows, x0:x1], r["hfam"])
        if m.size == 0:
            continue
        m[:, m.mean(0) > 0.5] = False                       # вертикальные линии бланка
        m[m.mean(1) > 0.3, :] = False                       # горизонтальные
        cents = []
        for row in m:
            xs = np.flatnonzero(row)
            if len(xs) == 0:
                cents.append(np.zeros(0)); continue
            br = np.flatnonzero(np.diff(xs) > 2)
            segs = np.split(xs, br + 1)
            cents.append(np.array([s.mean() + x0 for s in segs if len(s) <= 25], float))
        p = interp(viterbi(rows.tolist(), cents))
        cov_our = sum(1 for y in p if y0 <= y <= y1) / max(1, y1 - y0 + 1)
        md, cv = cmp(p, g, len(g)) if p else (999.0, 0.0)
        out.append(dict(sheet=sheet, name=n, ofam=r["ofam"], hon_our=r["hon_our"], cov=cov_our, md=md, cvg=cv,
                        hon_new=bool(md <= 3 and cv >= 0.9)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    R = json.loads((TS / "hdr_pick_probe.json").read_text(encoding="utf-8"))
    mis = [r for r in R if r["ofam"] != r["hfam"] and r["hon_our"] is not None]
    by = collections.defaultdict(list)
    for r in mis:
        by[r["sheet"]].append(r)
    SRC = {q.name: q for q in Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx")}
    jobs = [(a.mode, s, SRC[s], L) for s, L in by.items() if s in SRC]
    print(f"слотов с несовпавшим цветом {len(mis)} на {len(jobs)} листах", flush=True)
    O = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=2)):
            O += r
            if (i + 1) % 50 == 0:
                print(f"  листов {i + 1}", flush=True)
    (TS / "hdr_trace_probe.json").write_text(json.dumps(O, ensure_ascii=False), encoding="utf-8")
    for title, sel in (("все", lambda r: True), ("наша чёрная", lambda r: r["ofam"] == -1), ("наша другого цвета", lambda r: r["ofam"] != -1)):
        S = [r for r in O if sel(r)]
        act = [r for r in S if r["cov"] >= 0.7]
        fix = sum(1 for r in act if not r["hon_our"] and r["hon_new"]); brk = sum(1 for r in act if r["hon_our"] and not r["hon_new"])
        print(f"{title}: слотов {len(S)} (неверных {sum(1 for r in S if not r['hon_our'])}); трасса по маске верна у "
              f"{sum(1 for r in S if r['hon_new'])}; правило (покрытие ≥ 0.7) трогает {len(act)}: неверно → верно {fix}, верно → неверно {brk}, "
              f"Δ {fix - brk:+d}")
        if title == "все":
            res = (fix, brk)
    fix, brk = res
    print(f"★ КРИТЕРИЙ §6.395: {fix} − {brk} = {fix - brk:+d} ≥ +30, испорченных ≤ ¼ → {'РУЧКА + A/B' if fix - brk >= 30 and brk <= fix / 4 else '⛔'}")


if __name__ == "__main__":
    main()
