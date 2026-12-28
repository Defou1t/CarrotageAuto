"""§6.412–6.416 → прод: веса совместного ведения и выбора трассы — в auto/models, ручки — в auto/config.py (комментарий с числами A/B — сразу в тексте).
_ship_v24.py --joint joint_v3.pt|joint_v2.pt --ab "текст итога A/B" [--root каталог-копия] [--dry]"""
import argparse, hashlib, shutil, sys; from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(); ap.add_argument("--joint", required=True, choices=["joint_v2.pt", "joint_v3.pt"]); ap.add_argument("--ab", required=True); ap.add_argument("--root", default="F:/nds/Auto"); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
TS, R = Path("F:/nds/output/taskS"), Path(a.root); M = R / "auto/models"; md = lambda p: hashlib.md5(p.read_bytes()).hexdigest()[:10]
for s, d in ((TS / a.joint, a.joint), (TS / "line_choice_v24p/line_choice_all.pkl", "line_choice_v24p.pkl"), (Path("F:/nds/Auto/auto/models/trace_cnn_v19p.pt"), "trace_cnn_v24p.pt"), (TS / "line_choice_v24/line_clean_prod.pkl", "line_clean_v24p.pkl")):
    assert s.is_file() and s.stat().st_size < 95e6, s
    if not a.dry: shutil.copy2(s, M / d); assert md(s) == md(M / d)
    print(f"{s} → {d}: {s.stat().st_size / 1e6:.1f} МБ, {md(s)}")
f = R / "auto/config.py"; t = f.read_bytes().decode("utf-8"); nl = "\r\n" if "\r\n" in t else "\n"
def rep(x, y):
    global t
    x, y = x.replace("\n", nl), y.replace("\n", nl); assert t.count(x) == 1, (t.count(x), x[:90]); t = t.replace(x, y)
rep('''    line_choice: str = "line_choice_v19p.pkl"
''', f'''    # ★ 28.12 (§6.411–6.416): v24p — выбор видит пути СОВМЕСТНОГО ВЕДЕНИЯ (`joint_trace`), 24 признака согласия решений; рядом `trace_cnn_v24p.pt`, `line_clean_v24p.pkl`.
    #   A/B через отгрузку: {a.ab}
    #   ⚠ ОТКАТ = "line_choice_v19p.pkl", joint_trace = "", line_choice_nojoint = "", lc_joint_set = 0, lc_clean = "".
    line_choice: str = "line_choice_v24p.pkl"
''')
rep('''    #   joint_seg — сеть туши для карты. ⚠ ДО A/B — "". Повтор гасит сам (`joint=`, `jointseg=` — только явно).
    joint_trace: str = ""
''', f'''    #   joint_seg — сеть туши для карты. ★ В проде с 28.12 (числа — у line_choice). Повтор гасит сам (`joint=`, `jointseg=` — только явно).
    joint_trace: str = "{a.joint}"
''')
rep('''    line_choice_nojoint: str = ""
''', '''    line_choice_nojoint: str = "line_choice_v19p.pkl"
''')
rep('''    lc_joint_set: float = 0.0
''', '''    lc_joint_set: float = 0.15
''')
rep('''выше на запас
    #   (`auto.line_choice.clean_pick`; веса — `line_clean_X.pkl` рядом с `line_choice_X.pkl`). ⚠ ДО A/B — "". Повтор''', '''выше на запас
    #   (`auto.line_choice.clean_pick`; веса — `line_clean_X.pkl` рядом с `line_choice_X.pkl`). ★ В проде с 28.12. Повтор''')
rep('''    lc_clean: str = ""
''', '''    lc_clean: str = "0.05,0.2"
''')
if not a.dry: f.write_bytes(t.encode("utf-8"))
print("config.py", "проверен" if a.dry else "записан")
f = R / "digitizer/rnd/_trace_cache.py"; t = f.read_bytes().decode("utf-8"); nl = "\r\n" if "\r\n" in t else "\n"      # умолчание прода не должно течь в стенд (§6.346)
rep('''            cfg.cv.lc_joint_set = 0.0             # §6.411 — только явно `lcset=`
''', '''            cfg.cv.line_choice_nojoint = ""       # §6.411 — только явно `lcnojoint=`
            cfg.cv.lc_joint_set = 0.0             # §6.411 — только явно `lcset=`
''')
rep('''"lcset": ("lc_joint_set", float), ''', '''"lcset": ("lc_joint_set", float), "lcnojoint": ("line_choice_nojoint", str), ''')
if not a.dry: f.write_bytes(t.encode("utf-8"))
print("_trace_cache.py", "проверен" if a.dry else "записан")
