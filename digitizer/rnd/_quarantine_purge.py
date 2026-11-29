"""Окончательное удаление содержимого карантина (29.11, по «удаляй» заказчика).

Оставляет описи (README, _manifest*.tsv, опись*.tsv) — запись того, что было удалено.
Точки повторного разбора (junction / symlink) НЕ обходит и не удаляет — только пишет в лог.
Идемпотентен: повторный запуск доудаляет оставшееся.
"""
import os, stat, sys, time

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'E:/Carrotagki_auto/_quarantine'
LOG = sys.argv[2] if len(sys.argv) > 2 else 'E:/Carrotagki_auto/_quarantine/_purge.log'
KEEP_EXT = ('.md', '.tsv', '.log')
REPARSE = 0x400


def say(m):
    line = time.strftime('%m-%d %H:%M:%S') + '  ' + m
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def keep(name):
    n = name.lower()
    return n.endswith(KEEP_EXT) and ('manifest' in n or 'опись' in n or n.startswith('readme') or n == '_purge.log')


def main():
    t0 = time.time(); nf = 0; nb = 0; nk = 0; skipped = []; errs = 0
    stack = [(ROOT, False)]
    dirs = []
    while stack:
        d, _ = stack.pop()
        dirs.append(d)
        try:
            it = list(os.scandir(d))
        except OSError as e:
            say(f'ERR scandir {d}: {e}'); errs += 1; continue
        for e in it:
            try:
                st = e.stat(follow_symlinks=False)
            except OSError as ex:
                say(f'ERR stat {e.path}: {ex}'); errs += 1; continue
            if getattr(st, 'st_file_attributes', 0) & REPARSE or e.is_symlink():
                skipped.append(e.path); say(f'SKIP reparse {e.path}'); continue
            if e.is_dir(follow_symlinks=False):
                stack.append((e.path, False)); continue
            if keep(e.name):
                nk += 1; continue
            try:
                if not st.st_mode & stat.S_IWRITE:
                    os.chmod(e.path, stat.S_IWRITE)
                os.remove(e.path); nf += 1; nb += st.st_size
            except OSError as ex:
                say(f'ERR rm {e.path}: {ex}'); errs += 1
            if nf % 20000 == 0 and nf:
                say(f'удалено файлов {nf}, {nb / 1e9:.1f} ГБ, {time.time() - t0:.0f} с')
    nd = 0
    for d in sorted(dirs, key=len, reverse=True):
        if d == ROOT:
            continue
        try:
            os.rmdir(d); nd += 1
        except OSError:
            pass  # не пуст — в нём опись
    say(f'итог: файлов {nf}, {nb / 1e9:.1f} ГБ, папок {nd}, оставлено описей {nk}, пропущено reparse {len(skipped)}, ошибок {errs}, {time.time() - t0:.0f} с')
    say('=== PURGE DONE ===' if errs == 0 else '=== PURGE DONE WITH ERRORS ===')


if __name__ == '__main__':
    main()
