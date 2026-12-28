"""_merge_pkl.py — сложить словари из нескольких pickle в один: _merge_pkl.py <куда> <откуда> <откуда> … (ключи не должны пересекаться)"""
import sys, pickle, os; sys.stdout.reconfigure(encoding="utf-8"); D, n = {}, 0
for f in sys.argv[2:]:
    d = pickle.load(open(f, "rb")); n += len(d); D.update(d); print(f, len(d))
assert len(D) == n, "ключи пересекаются"; t = sys.argv[1] + ".tmp"; pickle.dump(D, open(t, "wb"), protocol=4); os.replace(t, sys.argv[1]); print("->", sys.argv[1], len(D))
