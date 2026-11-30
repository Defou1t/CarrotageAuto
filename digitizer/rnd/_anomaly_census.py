r"""_anomaly_census.py — перепись аномалий выдачи против эталона по всем листам (30.11): скачки, уколы, ведение по краю трека (рамка).

  _anomaly_census.py [--mode NSE28] [--workers 6]  → taskS/anomaly_census_<mode>.json, сводка в stdout

На кривую (наша выдача и эталон того же имени, по строкам после интерполяции вершин):
  скачок — |dx| > 40 px между соседними строками (эталон тоже скачет на смене масштаба — считаем ИЗЛИШЕК над эталоном);
  укол — отрезок ≤ 15 строк, где x уходит > 25 px от среднего краёв отрезка и возвращается (|x(край₁) − x(край₂)| ≤ 8);
  край — строки, где x в пределах 4 px от левой / правой границы трека (рамка кадра кэша ведения), а эталон — дальше 10 px.
"""
import sys, json, argparse, hashlib, pickle, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
TS = Path(r"F:/nds/output/taskS")


def sdir(stem):
    return f"{stem[:40]}_{hashlib.md5(stem.encode('utf-8')).hexdigest()[:8]}"


def arr(d):
    ys = np.array(sorted(d), int)
    return ys, np.array([d[y] for y in ys], float)


def jumps(ys, xs):
    k = (np.diff(ys) <= 2) & (np.abs(np.diff(xs)) > 40)
    return int(k.sum())


def spikes(ys, xs, L=15, A=25.0, R=8.0):
    n = 0; i = 0; N = len(xs)
    while i < N - 2:
        j = i + 1
        while j < N and j - i <= L + 1 and ys[j] - ys[j - 1] <= 2:
            if abs(xs[j] - xs[i]) <= R and j - i >= 2:
                mid = xs[i + 1:j]
                if len(mid) and np.max(np.abs(mid - (xs[i] + xs[j]) / 2)) > A:
                    n += 1; i = j; break
            j += 1
        else:
            i += 1
            continue
        if j >= N or j - i > L + 1:
            i += 1
    return n


def job(args):
    mode, src = args
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    st = src.stem
    od = TS / "rp_lvl" / mode / sdir(st)
    try:
        mo = extract(str(next(od.glob("*_auto.nlgx")))); mt = extract(str(src))
        pick = json.loads(next(od.glob("*_pick.json")).read_text(encoding="utf-8"))
    except Exception:
        return None
    pk = next((TS / d / (sdir(st) + ".pkl") for d in ("tcache", "tcache_out") if (TS / d / (sdir(st) + ".pkl")).exists()), None)
    tracks = []
    if pk is not None:
        try:
            tracks = pickle.load(open(pk, "rb"))["frame"].tracks
        except Exception:
            tracks = []
    trk = {s["name"]: s.get("track", 0) for s in pick.get("slots", [])}
    gt = {c["name"]: dense(c) for c in mt["curves"]}
    out = []
    for c in mo["curves"]:
        n = c["name"]
        if n not in trk:
            continue
        d = dense(c)
        if len(d) < 200:
            continue
        ys, xs = arr(d)
        g = gt.get(n) or {}
        rec = dict(sheet=src.name, name=n, rows=len(d), j=jumps(ys, xs), s=spikes(ys, xs))
        if len(g) >= 200:
            gy, gx = arr(g)
            rec.update(gj=jumps(gy, gx), gs=spikes(gy, gx))
        T = next((t for t in tracks if getattr(t, "index", None) == trk[n]), None)
        if T is not None:
            near = (np.abs(xs - T.x_left) <= 4) | (np.abs(xs - T.x_right) <= 4)
            if g:
                far = np.array([(y in g) and min(abs(g[y] - T.x_left), abs(g[y] - T.x_right)) > 10 for y in ys])
                rec["rim"] = int((near & far).sum())
            else:
                rec["rim"] = int(near.sum())
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="NSE28")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    files = sorted(Path(r"F:/nds/projects/Archive").glob("*/wlg/*.nlgx"))
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, [(a.mode, f) for f in files], chunksize=8)):
            R += r or []
            if (i + 1) % 500 == 0:
                print(f"  листов {i + 1}", flush=True)
    (TS / f"anomaly_census_{a.mode}.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    G = [r for r in R if "gj" in r]
    sh = len({r["sheet"] for r in R})
    print(f"листов {sh}, кривых выдачи {len(R)}, с эталоном того же имени {len(G)}")
    ej = [r["j"] - r["gj"] for r in G]; es = [r["s"] - r["gs"] for r in G]
    print(f"СКАЧКИ > 40 px: у нас {sum(r['j'] for r in G)}, у эталона {sum(r['gj'] for r in G)}; кривых с излишком ≥ 1: "
          f"{sum(1 for e in ej if e >= 1)} ({np.mean([e >= 1 for e in ej]):.1%}), ≥ 3: {sum(1 for e in ej if e >= 3)}")
    print(f"УКОЛЫ: у нас {sum(r['s'] for r in G)}, у эталона {sum(r['gs'] for r in G)}; кривых с излишком ≥ 1: "
          f"{sum(1 for e in es if e >= 1)} ({np.mean([e >= 1 for e in es]):.1%}), ≥ 3: {sum(1 for e in es if e >= 3)}")
    rim = [r for r in R if r.get("rim", 0) >= 200]
    print(f"КРАЙ ТРЕКА (≥ 200 строк у границы, эталон дальше 10 px): кривых {len(rim)} на {len({r['sheet'] for r in rim})} листах; "
          f"строк {sum(r['rim'] for r in rim)}")
    W = collections.Counter()
    for r in G:
        W[r["sheet"]] += max(0, r["j"] - r["gj"]) + max(0, r["s"] - r["gs"]) + r.get("rim", 0) // 200
    print("худшие листы (излишек скачков + уколов + край/200):")
    for s, v in W.most_common(15):
        print(f"  {v:4d}  {s}")


if __name__ == "__main__":
    main()
