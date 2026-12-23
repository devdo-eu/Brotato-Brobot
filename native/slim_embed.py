"""Cut the Python embeddable package down to native/python_keep.txt (run by native/build_brobot_embed.sh).

python slim_embed.py PYTHON_DIR KEEP_FILE

Removes every file of PYTHON_DIR that has no "file" line, and rewrites the stdlib zip (python3*.zip) with only the
"mod" and "pkg" entries, less the "drop" ones. Kept files and zip entries are copied byte for byte. Fails when a
listed file or module is missing, so a new Python version with a different layout stops the build.
"""
import os
import sys
import zipfile


def read_keep(path):
    keep = {"file": [], "mod": [], "pkg": [], "drop": [], "opt": []}  # opt: read only by check_keep_deps.py
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            kind, name = line.split(None, 1)
            if kind not in keep:
                raise SystemExit(f"{path}: unknown line {line!r}")
            keep[kind].append(name.strip())
    return keep


def slim_zip(src, mods, pkgs, drops=()):
    with zipfile.ZipFile(src) as z:
        infos = z.infolist()
        names = {i.filename for i in infos}
        want = set()
        for m in mods:
            p = m.replace(".", "/")
            for cand in (p + ".pyc", p + "/__init__.pyc"):
                if cand in names:
                    want.add(cand)
                    break
            else:
                raise SystemExit(f"{src}: module {m} not found")
        for p in pkgs:
            hit = [n for n in names if n.startswith(p + "/") and n.endswith(".pyc")]
            if not hit:
                raise SystemExit(f"{src}: package {p} not found")
            want.update(hit)
        for m in drops:
            p = m.replace(".", "/") + ".pyc"
            if p not in want:
                raise SystemExit(f"{src}: dropped module {m} not in a kept package")
            want.discard(p)
        tmp = src + ".new"
        with zipfile.ZipFile(tmp, "w") as out:
            for i in infos:
                if i.filename in want:
                    out.writestr(i, z.read(i), compress_type=i.compress_type)
    os.replace(tmp, src)
    return len(want), len(infos)


def main():
    pydir, keep_file = sys.argv[1], sys.argv[2]
    keep = read_keep(keep_file)
    files = set(keep["file"])
    for f in sorted(files):
        if not os.path.isfile(os.path.join(pydir, f)):
            raise SystemExit(f"{pydir}: kept file {f} missing")
    removed = []
    for f in sorted(os.listdir(pydir)):
        if f not in files:
            p = os.path.join(pydir, f)
            if os.path.isdir(p):
                raise SystemExit(f"{pydir}: unexpected directory {f}")
            os.remove(p)
            removed.append(f)
    zips = [f for f in files if f.startswith("python3") and f.endswith(".zip")]
    if len(zips) != 1:
        raise SystemExit(f"{keep_file}: expected one python3*.zip file line, got {zips}")
    n, total = slim_zip(os.path.join(pydir, zips[0]), keep["mod"], keep["pkg"], keep["drop"])
    print(f"slim_embed: kept {len(files)} files, removed {len(removed)}: {' '.join(removed)}")
    print(f"slim_embed: {zips[0]}: {n} of {total} entries")


if __name__ == "__main__":
    main()
