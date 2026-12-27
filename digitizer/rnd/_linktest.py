r"""_linktest.py — §6.411: СРАВНЕНИЕ НЕЙРОСЕТЕЙ на слияниях («кто куда ушёл», монетка = 50%). Одни и те же события `_rg_events.py`, 59 листов.

  _linktest.py zero --net geom|style|hand|sam|sam2|dinov2|convnext|resnet   без обучения: ход, стиль, сходство признаков вдоль кусков
  _linktest.py probe                                                        связка всех сходств (бустинг, вне скважины)
Ответы пишутся в taskS/rungraph/linktest/<сеть>.npz (разность «прямо» − «накрест»: > 0 — верно), таблица — `_linktest.py table`.
"""
import sys, os, argparse, json, pickle, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
os.environ.update(HF_HOME=r"F:\nds\output\taskS\ext_models\hf", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
from pathlib import Path
import numpy as np
from _rg_events import EV, TS, SIDE

OUT = TS / "rungraph" / "linktest"
BS = {"sam": 1, "sam2": 2, "sam2s0": 2, "sam2s1": 2, "dinov2": 4}                                       # кадров в пакете: видеопамять делим с другими
SAM = r"D:\ComfyUI\StabilityMatrix\Data\Models\Sams\sam_vit_b_01ec64.pth"


def test_events():
    from _rungraph import sheet_dir, sheets_of
    sd = {sheet_dir(n) for n in sheets_of(str(TS / "segpath_sheets60.txt"))}; E = []
    for f in sorted(EV.glob("*.npz")):
        if f.stem.rsplit("__t", 1)[0] in sd and ".tmp" not in f.name:
            E.append(f)
    return E


def ext(e, b, dy):
    """промах продолжения: по наклону конца, по наклону начала, по месту"""
    dy = max(dy, 0); dx = b["x"] - e["x"]
    return min(abs(dx - np.clip(e["s"], -40, 40) * dy), abs(dx - np.clip(b["s"], -40, 40) * dy), abs(dx))


def pair(e, b, dy):
    """признаки пары «кусок до → кусок после»"""
    return [ext(e, b, dy), abs(b["x"] - e["x"]), abs(b["x"] - e["x"] - np.clip(e["sl"], -40, 40) * max(dy, 0)), abs(e["s"] - b["s"]), abs(e["sl"] - b["sl"]), float(np.abs(e["col"] - b["col"]).max()), float(abs(e["col"].mean() - b["col"].mean())),
            float(abs((e["col"][0] - e["col"][2]) - (b["col"][0] - b["col"][2]))), abs(e["w"] - b["w"]), abs(np.log((e["rough"] + .1) / (b["rough"] + .1))), abs(np.log((e["amp"] + .1) / (b["amp"] + .1))), abs(e["p"] - b["p"])]


def four(S, I, f):
    """оценки пар: a1a2, b1b2, a1b2, b1a2"""
    a1, b1, a2, b2 = S[:4]; ya, yb, za, zb = I[:4]
    return [f(a1, a2, za - ya), f(b1, b2, zb - yb), f(a1, b2, zb - ya), f(b1, a2, za - yb)]


def cmd_zero(a):
    OUT.mkdir(parents=True, exist_ok=True); D, SH = [], []; t0 = time.time(); fs = test_events()
    if a.net in ("geom", "style", "hand"):
        from _rg_solve import hand_cost
        sc = {"geom": lambda e, b, dy: -min(ext(e, b, dy), 80) / 10, "style": lambda e, b, dy: hand_cost(e, 0, 0, dict(b, x=0), 0) * -1, "hand": lambda e, b, dy: -hand_cost(e, e["x"], e["s"], b, dy)}[a.net]
        for f in fs:
            z = np.load(f, allow_pickle=False); S = pickle.loads(z["S"].tobytes() if z["S"].dtype.kind == "V" else z["S"].item())
            for s, i in zip(S, z["I"]):
                q = four(s, i, sc); D.append(q[0] + q[1] - q[2] - q[3]); SH.append(f.stem)
    else:
        import torch
        net, size, mean, std = load_net(a.net); torch.backends.cudnn.benchmark = True
        for f in fs:
            z = np.load(f, allow_pickle=False); X, M = z["X"], np.unpackbits(z["M"], axis=-1)[..., :SIDE]
            for k in range(0, len(X), BS.get(a.net, 8)):
                x = torch.from_numpy(X[k:k + BS.get(a.net, 8)]).cuda().permute(0, 3, 1, 2).float() / 255; m = torch.from_numpy(M[k:k + BS.get(a.net, 8)]).cuda().float()
                x = torch.nn.functional.interpolate((x - mean) / std, size=(size, size), mode="bicubic", align_corners=False)
                with torch.no_grad(), torch.autocast("cuda", torch.float16):
                    F = net(x)
                F = F.float(); w = torch.nn.functional.interpolate(m, size=F.shape[-2:], mode="area") + 1e-6; w = w * (w > .02 * w.amax((2, 3), keepdim=True))
                F = F - F.mean((2, 3), keepdim=True); e = torch.einsum("bdhw,bkhw->bkd", F, w) / w.sum((2, 3))[..., None]; e = torch.nn.functional.normalize(e, dim=-1); C = torch.einsum("bkd,bjd->bkj", e, e)
                D += (C[:, 0, 2] + C[:, 1, 3] - C[:, 0, 3] - C[:, 1, 2]).cpu().tolist(); SH += [f.stem] * len(x)
    np.savez(OUT / f"{a.net}.npz", d=np.array(D), sheet=np.array(SH)); d = np.array(D); print(f"{a.net}: событий {len(d)}, верно {np.mean(d > 0):.1%}, {time.time() - t0:.0f} с")


def load_net(name):
    import torch
    im = lambda v: torch.tensor(v, device="cuda").view(1, 3, 1, 1)
    IM, IS = im([.485, .456, .406]), im([.229, .224, .225])
    if name == "sam":
        from segment_anything import sam_model_registry
        s = sam_model_registry["vit_b"](checkpoint=SAM).cuda().eval(); return s.image_encoder, 1024, im([123.675 / 255, 116.28 / 255, 103.53 / 255]), im([58.395 / 255, 57.12 / 255, 57.375 / 255])
    if name == "sam2":
        from sam2.build_sam import build_sam2
        p = next(Path(os.environ["HF_HOME"]).rglob("sam2.1_hiera_small.pt")); s = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", str(p), device="cuda").eval()
        return (lambda x: s.image_encoder(x)["backbone_fpn"][-1]), 1024, IM, IS
    import timm
    if name == "dinov2":
        s = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=644).cuda().eval()
        return (lambda x: s.forward_features(x)[:, 1:].transpose(1, 2).reshape(len(x), -1, 46, 46)), 644, IM, IS
    if name.startswith("rn"):                                                  # rn1…rn4 — слои ResNet-34 по отдельности
        s = timm.create_model("resnet34.a1_in1k", pretrained=True, features_only=True, out_indices=(int(name[2]),)).cuda().eval(); return (lambda x: s(x)[0]), 640, IM, IS
    if name.startswith("sam2s"):                                               # sam2s0 / sam2s1 — слои высокого разрешения (шаг 4 и 8)
        from sam2.build_sam import build_sam2
        p = next(Path(os.environ["HF_HOME"]).rglob("sam2.1_hiera_small.pt")); s = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", str(p), device="cuda").eval(); return (lambda x: s.image_encoder(x)["backbone_fpn"][int(name[5])]), 1024, IM, IS
    s = timm.create_model({"convnext": "convnext_tiny.fb_in22k_ft_in1k", "resnet": "resnet34.a1_in1k"}[name], pretrained=True, features_only=True, out_indices=(1,) if name == "convnext" else (2,)).cuda().eval()
    return (lambda x: s(x)[0]), 640, IM, IS


def cmd_table(a):
    R = {f.stem: np.load(f) for f in sorted(OUT.glob("*.npz"))}; ge = R["geom"]["d"]; hard = np.abs(ge) < np.quantile(np.abs(ge), .4); sh = R["geom"]["sheet"]; U = np.unique(sh)
    print(f"событий {len(ge)}, треков {len(U)}; «трудные» — 40%, где ход линий почти не различает варианты\nсеть | верно | по листам | трудные")
    for k, z in sorted(R.items(), key=lambda q: -np.mean(q[1]["d"] > 0)):
        ok = z["d"] > 0; print(f"{k} | {ok.mean():.1%} | {np.mean([ok[sh == u].mean() for u in U]):.1%} | {ok[hard].mean():.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["zero", "table"]); ap.add_argument("--net", default="geom"); a = ap.parse_args(); {"zero": cmd_zero, "table": cmd_table}[a.cmd](a)
