r"""_rg_vlm.py — §6.411: картинки слияний для местных моделей со зрением (тот же вопрос и вид, что в тесте развилок §6.222 / §6.232).

  _rg_vlm.py [--n 30]   → taskS/rungraph/vlm/caseNN.png + key.json; затем `_vlm_local_test.py --model … --key …/key.json --dir …/vlm`
События — случайные из общего теста `_linktest.py` (по одному на трек), порядок A/B случайный."""
import sys, argparse, json
sys.stdout.reconfigure(encoding="utf-8")
sys.path[:0] = [r"F:\nds\Auto", r"F:\nds\Auto\digitizer", r"F:\nds\Auto\digitizer\rnd"]
import numpy as np, cv2
from _linktest import test_events, SIDE, TS

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=30); a = ap.parse_args(); D = TS / "rungraph" / "vlm"; D.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(3); key = {}; ofs = 0; pool = []
for f in test_events():
    z = np.load(f); n = len(z["X"]); pool.append((f, int(rng.integers(n)), ofs)); ofs += n
for c, q in enumerate(rng.permutation(len(pool))[:a.n]):
    f, k, o = pool[q]; z = np.load(f); x = z["X"][k][..., ::-1].copy(); m = np.unpackbits(z["M"][k], axis=-1)[..., :SIDE].astype(bool); s = 2; L = cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); R = L.copy()
    def dots(mk, col, hollow, lab, tail):
        ys = np.flatnonzero(mk.any(1))
        for y in ys[::7]:
            cx = int(np.flatnonzero(mk[y]).mean() * s); cv2.circle(R, (cx, int(y * s)), 5 if hollow else 3, col, 1 if hollow else -1, cv2.LINE_AA)
        if lab: y = ys[len(ys) // 2]; cv2.putText(R, lab, (min(int(np.flatnonzero(mk[y]).max() * s) + 10, SIDE * s - 24), int(y * s)), 0, .8, col, 2, cv2.LINE_AA)
    who = int(rng.integers(2)); first = int(rng.integers(2)); inn, good, bad = (0, 2, 3) if who == 0 else (1, 3, 2); A, B = (good, bad) if first == 0 else (bad, good)
    dots(m[inn], (0, 170, 0), False, "", True); dots(m[A], (0, 0, 230), True, "A", False); dots(m[B], (230, 60, 0), True, "B", False); cv2.imwrite(str(D / f"case{c:02d}.png"), np.concatenate([L, np.full((L.shape[0], 14, 3), 90, np.uint8), R], 1)); key[f"case{c:02d}"] = dict(answer="A" if first == 0 else "B", event=o + k, sheet=str(z["sheet"]))
json.dump(key, open(D / "key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("картинок", len(key))
