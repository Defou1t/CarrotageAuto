r"""_rg_emb.py — §6.411 ШАГ 5: ОБУЧАЕМЫЙ «ОТПЕЧАТОК» ЛИНИИ. ResNet-34 (веса ImageNet, timm, Apache-2.0) + пирамида до шага 2 px; признаки усредняются
вдоль куска линии, проекция 64 числа. Обучение контрастное внутри трека: куски одной кривой эталона (в т.ч. на разных глубинах — два кадра
одного трека) — рядом, разных кривых — врозь. Проверка — на чужих скважинах.

  _rg_emb.py train --fold K|test [--epochs 4] [--net resnet34|convnext|scratch]   → taskS/rungraph/emb/<имя>.pt (снимок каждую эпоху, продолжаемо)
  _rg_emb.py eval  --name <имя>                         слияния + «та же линия» на любом расстоянии (кадры листов теста)
"""
import sys, os, argparse, json, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
os.environ.update(HF_HOME=r"F:\nds\output\taskS\ext_models\hf", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from _segpath_var import TS, SEG
from _rg_crops import CR, CS

EM = TS / "rungraph" / "emb"
MP = 64                                                                                    # кусков на кадр, не больше


class Net(nn.Module):
    def __init__(s, kind="resnet34", d=64, pre=True):
        super().__init__(); import timm
        nm = {"resnet34": "resnet34.a1_in1k", "scratch": "resnet34.a1_in1k", "convnext": "convnext_tiny.fb_in22k_ft_in1k"}[kind]; oi = (0, 1, 2, 3) if kind != "convnext" else (0, 1, 2)
        s.kind = kind; s.b = timm.create_model(nm, pretrained=pre and kind != "scratch", features_only=True, out_indices=oi); ch = s.b.feature_info.channels()
        s.st = nn.Conv2d(3, 32, 3, 2, 1) if kind == "convnext" else None; ch = ([32] if s.st else []) + ch
        s.l = nn.ModuleList([nn.Conv2d(c, 96, 1) for c in ch]); s.o = nn.Sequential(nn.Conv2d(96, 96, 3, 1, 1), nn.GELU(), nn.Conv2d(96, 96, 1)); s.h = nn.Sequential(nn.Linear(192, 192), nn.GELU(), nn.Linear(192, d))
        s.register_buffer("m", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)); s.register_buffer("v", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def dense(s, x):
        x = (x - s.m) / s.v; f = s.b(x); f = ([s.st(x)] if s.st else []) + list(f); y = s.l[-1](f[-1])
        for k in range(len(f) - 2, -1, -1): y = F.interpolate(y, size=f[k].shape[-2:], mode="bilinear", align_corners=False) + s.l[k](f[k])
        return s.o(y)

    def pool(s, D, W):
        """D: b×c×h×w, W: b×p×h×w — веса кусков; → b×p×d (среднее и разброс вдоль куска → проекция)"""
        w = W.flatten(2); w = w / (w.sum(-1, keepdim=True) + 1e-6); f = D.flatten(2); m = torch.einsum("bcn,bpn->bpc", f, w); q = torch.einsum("bcn,bpn->bpc", f ** 2, w)
        return F.normalize(s.h(torch.cat([m, (q - m ** 2).clamp_min(1e-6).sqrt()], -1)), dim=-1)


def load_all(files):
    out = []
    for f in files:
        z = np.load(f)
        if len(z["jn"]) >= 4:
            cut = lambda a, n: np.split(z[a], np.cumsum(z[n])[:-1]); out.append((f.stem, str(z["well"]), cut("j", "jn"), cut("l", "ln"), cut("o", "on")))
    return out


def crop(it, k):
    import cv2
    x = cv2.imdecode(it[2][k], 1)[..., ::-1]; m = cv2.imdecode(it[3][k], -1).astype(np.int64); return x, m, it[4][k]


def batch(D, idx, rng, ex, aug=True):
    """→ x (2B×3×CS×CS uint8), L (2B×h×w — номер куска 1…MP, шаг 2), own (2B×MP: номер линии в треке, −1 — нет), grp"""
    def one(q):
        it = D[q]; n = len(it[2]); a, b = rng.choice(n, 2, replace=False); return [crop(it, a), crop(it, b)]
    P = [c for r in ex.map(one, idx) for c in r]; X = np.stack([p[0] for p in P]); M = np.stack([p[1] for p in P]); O = np.full((len(P), MP), -1)
    for k, p in enumerate(P):
        n = len(p[2]); ln = np.bincount(M[k].ravel(), minlength=n + 1)[1:n + 1]; ok = np.flatnonzero((p[2] >= 0) & (ln >= 60)); al = np.flatnonzero((p[2] == -1) & (ln >= 150)); al = al[np.argsort(-ln[al])][:16]; ok = np.concatenate([ok[np.argsort(-ln[ok])], al])[:MP]; mp = np.zeros(n + 1, np.int64); mp[ok + 1] = np.arange(1, len(ok) + 1); M[k] = mp[M[k]]; q = p[2][ok].astype(np.int64); q[q == -1] = 1000 + np.arange((q == -1).sum()) + 100 * k; O[k, :len(ok)] = q
    return torch.from_numpy(X.copy()), torch.from_numpy(M), torch.from_numpy(O)


def weights(M, n=MP):
    """номера кусков (b×H×W) → веса на сетке шага 2 (b×n×h×w)"""
    b, H, W = M.shape; o = torch.zeros(b, n + 1, H // 2 * (W // 2), device=M.device); q = M[:, :H // 2 * 2, :W // 2 * 2]
    for dy in (0, 1):
        for dx in (0, 1): o.scatter_add_(1, q[:, dy::2, dx::2].reshape(b, 1, -1), torch.full((b, 1, H // 2 * (W // 2)), .25, device=M.device))
    return o[:, 1:].reshape(b, n, H // 2, W // 2)


def loss_of(e, own, t=.1):
    """контраст внутри трека: e — B×2MP×d"""
    B = e.shape[0]; S = torch.einsum("bid,bjd->bij", e, e) / t; v = own >= 0; eye = torch.eye(e.shape[1], device=e.device, dtype=torch.bool)[None]; al = v[:, :, None] & v[:, None] & ~eye; pos = al & (own[:, :, None] == own[:, None])
    lp = S.float() - torch.logsumexp(S.float().masked_fill(~al, -1e4), -1, keepdim=True)
    hs = pos.any(-1) & (al & ~pos).any(-1) & (own < 1000)                                      # чужая тушь — только противник, не опора
    l = -(lp.masked_fill(~pos, 0).sum(-1) / pos.sum(-1).clamp_min(1)); return l[hs].mean() if hs.any() else e.sum() * 0


def cmd_train(a):
    folds = json.loads((SEG / "folds.json").read_text(encoding="utf-8")); fs = [f for f in sorted(CR.glob("*.npz")) if ".tmp" not in f.name]
    if a.fold == "test":
        from _trk import eval_wells
        W = eval_wells()[0]; ok = lambda w: w not in W
    else: ok = lambda w: folds.get(w, 5) != int(a.fold)                                   # 5 — скважины вне folds.json (сорт A)
    D = [d for d in load_all(fs) if ok(d[1])]; name = a.name or f"{a.net}_{a.fold}"; EM.mkdir(parents=True, exist_ok=True); f = EM / f"{name}.pt"; torch.manual_seed(0); rng = np.random.default_rng(0)
    net = Net(a.net).cuda().to(memory_format=torch.channels_last); opt = torch.optim.AdamW([dict(params=net.b.parameters(), lr=a.lr * (.3 if a.net != "scratch" else 1)), dict(params=[p for n, p in net.named_parameters() if not n.startswith("b.")], lr=a.lr)], weight_decay=.02)
    st = max(1, len(D) * a.per // a.bs); tot = st * a.epochs; sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / 200) * .5 * (1 + np.cos(np.pi * min(1, k / tot)))); sc = torch.amp.GradScaler(); e0 = 0
    if f.exists():
        c = torch.load(f, map_location="cuda", weights_only=False)
        if c["epoch"] >= a.epochs: print("готово", name); return
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"]); sc.load_state_dict(c["sc"]); e0 = c["epoch"]
    print(f"{name}: треков {len(D)}, шагов на эпоху {st}, эпох {a.epochs}, с эпохи {e0}"); t0 = time.time()
    with ThreadPoolExecutor(6) as ex, ThreadPoolExecutor(1) as pre:
        for ep in range(e0, a.epochs):
            net.train(); od = np.concatenate([rng.permutation(len(D)) for _ in range(a.per)]); ls = []; nx = pre.submit(batch, D, od[:a.bs], rng, ex)
            for k in range(st):
                X, M, O = nx.result(); nx = pre.submit(batch, D, od[(k + 1) * a.bs:(k + 2) * a.bs], rng, ex) if k + 1 < st else None
                X, M, O = X.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255, M.cuda(non_blocking=True), O.cuda(non_blocking=True)
                if rng.random() < .5: X, M = X.flip(-1), M.flip(-1)
                if rng.random() < .5: X, M = X.flip(-2), M.flip(-2)
                n = len(X); g = torch.rand(n // 2, 1, 1, 1, device="cuda").repeat_interleave(2, 0) * .5 + .75; q = torch.rand(n, 1, 1, 1, device="cuda") * .2 + .9; X = 1 - (1 - X) * g * q
                if rng.random() < .3: X = X[:, torch.randperm(3)]
                if rng.random() < .15: X = X.mean(1, keepdim=True).expand(-1, 3, -1, -1)
                with torch.autocast("cuda", torch.float16):
                    d = net.dense(X.clamp(0, 1).to(memory_format=torch.channels_last))
                e = net.pool(d.float(), weights(M)); l = loss_of(e.reshape(n // 2, 2 * MP, -1), O.reshape(n // 2, 2 * MP)); opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); sc.step(opt); sc.update(); sch.step(); ls.append(l.item())
                if (k + 1) % 200 == 0: print(f"  эпоха {ep + 1}: {k + 1}/{st}, потеря {np.mean(ls[-200:]):.4f}, {time.time() - t0:.0f} с")
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), sc=sc.state_dict(), epoch=ep + 1, kind=a.net), f.with_suffix(".tmp")); f.with_suffix(".tmp").replace(f); print(f"  эпоха {ep + 1} готова: потеря {np.mean(ls):.4f}, {time.time() - t0:.0f} с")
    print(f"=== {name} DONE ===")


def load_emb(name):
    c = torch.load(EM / f"{name}.pt", map_location="cuda", weights_only=False); n = Net(c["kind"], pre=False).cuda().eval(); n.load_state_dict(c["net"]); return n


@torch.no_grad()
def embed(net, rgb, T, tile=1024, mg=64):
    """отпечаток каждого куска трека целиком: признаки сети по полосам, среднее и разброс по всем точкам куска → N×64"""
    H, W = rgb.shape[:2]; N = len(T); dv = "cuda"; S1 = torch.zeros(N + 1, 96, device=dv); S2 = torch.zeros(N + 1, 96, device=dv); C = torch.zeros(N + 1, device=dv); Y0 = np.array([t["y0"] for t in T]); Y1 = np.array([t["y1"] for t in T]); W2 = (W + 31) // 32 * 32
    for y in range(0, H, tile):
        u, v = max(0, y - mg), min(H, y + tile + mg); h2 = (v - u + 31) // 32 * 32; X = np.full((h2, W2, 3), 255, np.uint8); X[:v - u, :W] = rgb[u:v]; M = np.zeros((h2, W2), np.int32); hi = min(y + tile, H)
        for i in np.flatnonzero((Y1 >= y) & (Y0 < hi)):
            t = T[i]
            for k in range(max(0, y - t["y0"]), min(len(t["c"]), hi - t["y0"])): M[t["y0"] + k - u, t["a"][k]:t["b"][k] + 1] = i + 1
        if not M.any(): continue
        with torch.autocast("cuda", torch.float16): D = net.dense(torch.from_numpy(X).to(dv)[None].permute(0, 3, 1, 2).float().div_(255).to(memory_format=torch.channels_last))[0]
        D = D.float().flatten(1).T; m = torch.from_numpy(M).to(dv).long()
        for dy in (0, 1):
            for dx in (0, 1):
                q = m[dy::2, dx::2].reshape(-1); z = q > 0; q = q[z]; f = D[z]; S1.index_add_(0, q, f); S2.index_add_(0, q, f ** 2); C.index_add_(0, q, torch.ones_like(q, dtype=torch.float32))
    n = C.clamp_min(1)[:, None]; m = S1 / n; e = F.normalize(net.h(torch.cat([m, (S2 / n - m ** 2).clamp_min(1e-6).sqrt()], -1)), dim=-1); return e[1:].cpu().numpy().astype(np.float32)


def cmd_apply(a):
    """отпечатки кусков стенда 59 листов (карты со сканом внутри)"""
    import pickle
    from _rungraph import MAPS, OUT
    FO = json.loads((SEG / "folds.json").read_text(encoding="utf-8")); NN = {}; d = OUT / "emb_vec" / a.name; d.mkdir(parents=True, exist_ok=True); t0 = time.time(); n = 0
    def net_of(w):
        q = f"{a.name}_{FO.get(w, 5)}" if a.fold == "all" else a.name
        if q not in NN: NN[q] = load_emb(q)
        return NN[q]
    rd = lambda f: (lambda r: (f, r["T"], np.load(MAPS / (f.stem + ".npz"))["rgb"], r["well"]))(pickle.load(open(f, "rb")))
    with ThreadPoolExecutor(3) as ex:                                                      # чтение и распаковка — заранее, видеокарта не ждёт диск
        fs = sorted((OUT / a.dir).glob("*.pkl")); q = [ex.submit(rd, f) for f in fs[:4]]; k = 4
        while q:
            f, T, rgb, w = q.pop(0).result(); np.save(d / (f.stem + ".npy"), embed(net_of(w), rgb, T)); n += len(T)
            if k < len(fs): q.append(ex.submit(rd, fs[k])); k += 1
    print(f"отпечатки {a.name}: кусков {n}, {time.time() - t0:.0f} с")


def cmd_eval(a):
    from _linktest import test_events, OUT as LT, SIDE
    from _trk import eval_wells
    from sklearn.metrics import roc_auc_score
    from _rg_events import src
    FO = json.loads((SEG / "folds.json").read_text(encoding="utf-8")); NN = {}
    def net_of(w):                                                                         # --fold all: сеть, не видевшая эту скважину
        q = f"{a.name}_{FO.get(w, 5)}" if a.fold == "all" else a.name
        if q not in NN: NN[q] = load_emb(q)
        return NN[q]
    D, SH, C4 = [], [], []; t0 = time.time()
    for f in test_events():
        z = np.load(f); net = net_of(src()[str(z["sheet"])].parent.parent.name); X, M = z["X"], np.unpackbits(z["M"], axis=-1)[..., :SIDE]
        for k in range(0, len(X), 16):
            x = torch.from_numpy(X[k:k + 16]).cuda().permute(0, 3, 1, 2).float() / 255; w = F.avg_pool2d(torch.from_numpy(M[k:k + 16]).cuda().float(), 2)
            with torch.no_grad(), torch.autocast("cuda", torch.float16): d = net.dense(x)
            with torch.no_grad(): e = net.pool(d.float(), w)
            C = torch.einsum("bid,bjd->bij", e, e); q = torch.stack([C[:, 0, 2], C[:, 1, 3], C[:, 0, 3], C[:, 1, 2]], 1).cpu().numpy(); C4.append(q); D += (q[:, 0] + q[:, 1] - q[:, 2] - q[:, 3]).tolist(); SH += [f.stem] * len(q)
    d = np.array(D); np.savez(LT / f"emb-{a.name}.npz", d=d, sheet=np.array(SH), c=np.concatenate(C4)); W = eval_wells()[0]; Y, P, A = [], [], []
    for it in load_all([f for f in sorted(CR.glob("*.npz")) if ".tmp" not in f.name and str(np.load(f)["well"]) in W]):
        E, O = [], []; net = net_of(it[1])
        for k in range(len(it[2])):
            x, m, o = crop(it, k); n = len(o); ln = np.bincount(m.ravel(), minlength=n + 1)[1:n + 1]; ok = np.flatnonzero((o >= 0) & (ln >= 60))[:MP]
            if not len(ok): continue
            mp = np.zeros(n + 1, np.int64); mp[ok + 1] = np.arange(1, len(ok) + 1)
            with torch.no_grad(), torch.autocast("cuda", torch.float16): dd = net.dense(torch.from_numpy(x.copy()).cuda()[None].permute(0, 3, 1, 2).float() / 255)
            with torch.no_grad(): e = net.pool(dd.float(), weights(torch.from_numpy(mp[m]).cuda()[None]))[0, :len(ok)]
            E.append(e.cpu().numpy()); O.append(o[ok])
        E, O = np.concatenate(E), np.concatenate(O); S = E @ E.T; i, j = np.triu_indices(len(O), 1); y = O[i] == O[j]
        if y.any() and (~y).any(): Y.append(y); P.append(S[i, j]); A.append(roc_auc_score(y, S[i, j]))
    print(f"{a.name}: слияния верно {np.mean(d > 0):.1%} из {len(d)}; «та же линия» на любом расстоянии — AUC {roc_auc_score(np.concatenate(Y), np.concatenate(P)):.3f}, по трекам {np.mean(A):.3f} ({len(A)} треков); {time.time() - t0:.0f} с")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "eval", "apply"]); ap.add_argument("--fold", default="test"); ap.add_argument("--net", default="resnet34"); ap.add_argument("--name", default=""); ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--dir", default="feats_b"); ap.add_argument("--lr", type=float, default=6e-4); a = ap.parse_args(); {"train": cmd_train, "eval": cmd_eval, "apply": cmd_apply}[a.cmd](a)
