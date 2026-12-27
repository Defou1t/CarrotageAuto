r"""_rg_prod.py — §6.411: веса совместного ведения для прода (`auto/joint_trace.py`, `cv.joint_trace`).

  link  — связь кусков, метрика и местный переход на ВСЕХ дорожках (отпечатки — вне фолда, как в `_rg_all.py models`) → all/models/<name>_all.pkl;
  pack  — сеть, обученная на всех скважинах (`_rg_emb.py train --fold 9 --name <name>_all`), + link → один файл весов (половинная точность);
  oof   — каталог «oof:» для повтора со встроенным расчётом: f0…f5.pt, all.pt (= f5) и folds.json со ВСЕМИ скважинами явно (незнакомая — 5);
"""
import sys, argparse; sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
from _rg_all import *

EMB = TS / "rungraph" / "emb"


def fit_link(G, tr):
    """то же обучение, что у фолда в `_rg_all.py models`: связь, неотрицательная метрика, местный переход"""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression as LR
    c = lambda i: np.concatenate([G[s][i] for s in tr]); m = H(max_iter=250, learning_rate=.08, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(c(0), c(1)); X, y = c(2), c(3); s = X.mean(0) + 1e-6; w = np.zeros(10); act = list(range(10))
    while act:
        q = LR(max_iter=500, class_weight="balanced").fit(X[:, act] / s[act], y)
        if (q.coef_[0] >= 0).all(): w[act] = q.coef_[0] / s[act]; break
        act = [i for i, v in zip(act, q.coef_[0]) if v > 0]
    Z = c(4); return m, w, H(max_iter=200, learning_rate=.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(Z, np.tile([1, 1, 0, 0], len(Z) // 4))


def cmd_link(a):
    from multiprocessing import Pool
    F = fold_of(); W = json.loads((ALL / "wells.json").read_text(encoding="utf-8")); T0 = time.time(); fs = sorted(f.stem for f in (ALL / "feats").glob("*.pkl") if (ALL / "emb" / a.name / (f.stem + ".npy")).exists()); fo = {s: F.get(W[s], UNK) for s in fs}; rng = np.random.default_rng(0)
    pick = [str(s) for k in range(6) for s in rng.permutation([s for s in fs if fo[s] == k])[:a.per]]                 # те же дорожки, что у фолдов
    with Pool(a.procs) as p: G = dict(x for x in p.imap_unordered(train_part, [(s, a.name, 12000, 400, 60) for s in pick]) if x[1] is not None)
    M = fit_link(G, [s for s in pick if s in G]); f = ALL / "models" / f"{a.name}_all.pkl"; pickle.dump(M, open(f.with_suffix(".tmp"), "wb"), protocol=4); f.with_suffix(".tmp").replace(f)
    print(f"дорожек {len(G)}, связей {sum(len(v[1]) for v in G.values()) / 1e6:.1f} млн; {f}; {time.time() - T0:.0f} с\n=== RGLINK DONE ===")


def pack(net, link, out, half=True):
    import torch
    from auto import joint_trace as JT
    c = torch.load(net, map_location="cpu", weights_only=False); sd = {k: (v.half() if half and v.is_floating_point() else v) for k, v in c["net"].items()}
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); torch.save(dict(net=sd, kind=c["kind"], link=Path(link).read_bytes(), opt=dict(JT.OPT)), out.with_suffix(".tmp")); out.with_suffix(".tmp").replace(out); print(f"{out}: {out.stat().st_size / 1e6:.0f} МБ, эпоха {c['epoch']}")


def cmd_pack(a): pack(EMB / f"{a.name}_all.pt", ALL / "models" / f"{a.name}_all.pkl", a.out or rf"F:\nds\Auto\auto\models\joint_v1.pt")


def cmd_oof(a):
    import shutil
    d = Path(a.out or TS / "joint_oof"); F = fold_of(); W = json.loads((ALL / "wells.json").read_text(encoding="utf-8"))
    for k in range(6): pack(EMB / f"{a.name}_{k}.pt", ALL / "models" / f"{a.name}_{k}.pkl", d / f"f{k}.pt", half=a.half)
    shutil.copy2(d / "f5.pt", d / "all.pt"); (d / "folds.json").write_text(json.dumps({**{w: F.get(w, UNK) for w in W.values()}, **F}, ensure_ascii=False), encoding="utf-8"); print("скважин", len({**{w: 0 for w in W.values()}, **F}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["link", "pack", "oof"]); ap.add_argument("--name", default="rn34"); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--per", type=int, default=110); ap.add_argument("--out", default=""); ap.add_argument("--half", action="store_true"); a = ap.parse_args()
    {"link": cmd_link, "pack": cmd_pack, "oof": cmd_oof}[a.cmd](a)
