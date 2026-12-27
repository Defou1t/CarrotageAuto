r"""_rg_sam2.py — §6.411: SAM 2.1 (видеотрекер, веса Meta, Apache-2.0) САМ ВЕДЁТ ЛИНИЮ по листу — против совместного ведения.

Лист дорожки — «видео»: окно WIN строк во всю ширину, сдвиг STEP строк за кадр. На первом кадре, где есть все кривые, трекеру дают маску каждой
линии (эталон, толщина 5 px) — фора: начало линии известно. Дальше он ведёт сам; в кадре берутся только новые STEP строк, x — середина маски
у самого уверенного пикселя строки. Наш способ — на тех же строках: путь, который на первом кадре ближе всего к этой линии.

  _rg_sam2.py run [--paths paths_b1] [--limit N]      59 листов стенда → taskS/rungraph/sam2/<дорожка>.pkl, итог — печать
"""
import sys, os, argparse, json, pickle, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
os.environ.update(HF_HOME=r"F:\nds\output\taskS\ext_models\hf", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
from pathlib import Path
import numpy as np
from _rungraph import OUT, MAPS, slots_of, sheets_of, sheet_dir, TS

WIN, STEP, LIM = 640, 160, 24000                                                            # LIM — строк под началом, не больше (150 кадров); обоим способам одинаково


def predictor():
    from sam2.build_sam import build_sam2_video_predictor
    p = next(Path(os.environ["HF_HOME"]).rglob("sam2.1_hiera_small.pt")); return build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_s.yaml", str(p), device="cuda")


def truth(nm):
    """→ {трек: [(имя, был честный кандидат, {строка: x})]} — только слоты стенда с эталоном"""
    from extract_nlgx import extract
    from _multi_replica_probe import dense
    n = next(q for q in sheets_of(str(TS / "segpath_sheets60.txt")) if q.name == nm); G = {c["name"]: dense(c) for c in extract(str(n))["curves"]}; o = {}
    for s, v in slots_of(nm).items():
        if v[4] and len(G.get(s, {})) >= 50: o.setdefault(v[1], []).append((s, bool(v[0]), G[s]))
    return o


def track(pr, rgb, M0):
    """M0 — маски линий на первом кадре (K×WIN×W) → x по строкам листа, K×H (nan — маски нет)"""
    import torch, cv2
    import sam2.sam2_video_predictor as V
    H, W = rgb.shape[:2]; ys = list(range(0, max(1, H - WIN + 1), STEP)); m, s = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32); S = pr.image_size
    fr = torch.stack([torch.from_numpy(((cv2.resize(rgb[y:y + WIN], (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - m) / s).transpose(2, 0, 1)).half() for y in ys]); old = V.load_video_frames; V.load_video_frames = lambda **k: (fr, WIN, W)
    X = np.full((len(M0), H), np.nan, np.float32)
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = pr.init_state("x", offload_video_to_cpu=True, offload_state_to_cpu=False)
            for i, q in enumerate(M0): pr.add_new_mask(st, 0, i + 1, torch.from_numpy(q > 0))
            for f, ids, L in pr.propagate_in_video(st):
                L = L[:, 0].float(); a = 0 if f == 0 else WIN - STEP; L = L[:, a:]; v, j = L.max(-1); j = j[..., None]; idx = torch.arange(W, device=L.device)
                near = (L > 0) & ((idx - j).abs() <= 12); x = (near * idx).sum(-1) / near.sum(-1).clamp_min(1); x = torch.where(v > 0, x.float(), torch.full_like(x.float(), float("nan"))).cpu().numpy(); X[np.array(ids) - 1, ys[f] + a:ys[f] + WIN] = x
            pr.reset_state(st)
    finally: V.load_video_frames = old
    return X


def cmd_run(a):
    import cv2, torch
    pr = predictor(); D = OUT / "sam2"; D.mkdir(exist_ok=True); T0 = time.time(); R = []; N = [q.name for q in sheets_of(str(TS / "segpath_sheets60.txt"))]; N = N[:a.limit] if a.limit else N
    for q, nm in enumerate(N):
        n = next(z for z in sheets_of(str(TS / "segpath_sheets60.txt")) if z.name == nm)
        for t, C in truth(nm).items():
            f = MAPS / f"{sheet_dir(n)}__t{t}.npz"
            if not f.exists(): continue
            z = np.load(f); y0, x0 = int(z["y0"]), int(z["x0"]); g = D / (f.stem + ".pkl"); rgb = z["rgb"]; H, W = rgb.shape[:2]; G = np.full((len(C), H), np.nan, np.float32)
            for i, (_, _, d) in enumerate(C):
                ys = np.array([y for y in d if 0 <= y - y0 < H]); G[i, ys - y0] = [d[int(y)] - x0 for y in ys]
            ok = np.isfinite(G); c = np.cumsum(np.concatenate([np.zeros((len(C), 1)), ok], 1), 1); s0 = next((s for s in range(0, H - WIN - 2 * STEP, 40) if ((c[:, s + WIN] - c[:, s]) >= .7 * WIN).all()), None)
            if s0 is None: continue
            H = min(H, s0 + LIM); rgb, G, ok = rgb[:H], G[:, :H], ok[:, :H]
            if g.exists(): X = pickle.load(open(g, "rb"))
            else:
                M0 = np.zeros((len(C), WIN, W), np.uint8)
                for i in range(len(C)):
                    r = np.flatnonzero(ok[i, s0:s0 + WIN]); cv2.polylines(M0[i], [np.stack([G[i, s0 + r], r], 1).round().astype(np.int32).reshape(-1, 1, 2)], False, 1, 5)
                X = np.full((len(C), H), np.nan, np.float32); X[:, s0:] = track(pr, rgb[s0:], M0); pickle.dump(X, open(g, "wb"))
            P = []
            for ys, xs in pickle.load(open(OUT / a.paths / (f.stem + ".pkl"), "rb")) if (OUT / a.paths / (f.stem + ".pkl")).exists() else []:
                p = np.full(H, np.nan, np.float32); k = (ys - y0 >= 0) & (ys - y0 < H); p[ys[k] - y0] = xs[k] - x0; P.append(p)
            sh = lambda x, i, lo, hi, tol: float(np.mean(np.abs(x[lo:hi] - G[i, lo:hi])[ok[i, lo:hi]] <= tol)) if ok[i, lo:hi].any() else np.nan
            for i, (s, had, _) in enumerate(C):
                with np.errstate(invalid="ignore"):
                    b = max(P, key=lambda p: sh(p, i, s0, s0 + WIN, 5)) if P else np.full(H, np.nan); e = s0 + WIN; R.append((nm, s, had, sh(X[i], i, e, H, 3), sh(b, i, e, H, 3), sh(X[i], i, e, H, 10), sh(b, i, e, H, 10), sh(X[i], i, e, min(H, e + 2000), 10), sh(b, i, e, min(H, e + 2000), 10)))
        if (q + 1) % 5 == 0 or q + 1 == len(N): print(f"  {q + 1} / {len(N)}, кривых {len(R)}, {time.time() - T0:.0f} с; память {torch.cuda.max_memory_allocated() / 1e9:.1f} ГБ")
    json.dump(R, open(OUT / "sam2.json", "w", encoding="utf-8"), ensure_ascii=False)
    for nm, sel in (("без честного кандидата", [r for r in R if not r[2]]), ("контроль", [r for r in R if r[2]]), ("все", R)):
        A = np.array([r[3:] for r in sel], float); A = A[np.isfinite(A).all(1)]
        if len(A): print(f"{nm} ({len(A)} кривых): строк на своей линии (≤ 3 px) — SAM 2.1 {A[:, 0].mean():.3f}, наш {A[:, 1].mean():.3f}; ≤ 10 px — {A[:, 2].mean():.3f} / {A[:, 3].mean():.3f}; первые 2000 строк, ≤ 10 px — {A[:, 4].mean():.3f} / {A[:, 5].mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run"]); ap.add_argument("--paths", default="paths_b1"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args(); cmd_run(a)
