"""Import check of native/python_keep.txt, run with the FULL embeddable Python (it needs dis and the whole stdlib):

python check_keep_deps.py KEEP_FILE APP_DIR [OUT]

Collects every import in the code of each kept stdlib module and of app/ (all nested functions too, from the
bytecode: IMPORT_NAME and the names of "from X import Y" that are submodules) and checks that each target is kept
(mod, pkg), built into python3*.dll, a kept .pyd, one of our app modules, or listed as "opt" in the keep file (left
out on purpose: the import is optional or never reached by the bot). Anything else is reported and the exit code is 1,
so a module that a kept module needs indirectly cannot be forgotten.
"""
import dis
import importlib.machinery
import importlib.util
import os
import pkgutil
import sys
import types


def read_keep(path):
    keep = {"file": set(), "mod": set(), "pkg": set(), "drop": set(), "opt": set()}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].split()
            if len(line) == 2 and line[0] in keep:
                keep[line[0]].add(line[1])
    return keep


def code_imports(code, package):
    """Absolute module names imported anywhere in code (with nested code objects)."""
    out = set()
    stack = [code]
    while stack:
        c = stack.pop()
        ins = list(dis.get_instructions(c))
        for i, x in enumerate(ins):
            if x.opname != "IMPORT_NAME":
                continue
            level = ins[i - 2].argval if i >= 2 and ins[i - 2].opname == "LOAD_CONST" else 0
            fromlist = ins[i - 1].argval if i >= 1 and ins[i - 1].opname == "LOAD_CONST" else None
            name = x.argval
            if level:
                base = package.rsplit(".", level - 1)[0] if level > 1 else package
                name = f"{base}.{name}" if name else base
            out.add((name, None))
            for y in fromlist or ():
                if y != "*":
                    out.add((f"{name}.{y}", name))  # "from name import y": y may be a submodule or an attribute
        stack.extend(k for k in c.co_consts if isinstance(k, types.CodeType))
    return out


def main():
    keep_file, app = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else None
    keep = read_keep(keep_file)
    pyds = {f[:-4] for f in keep["file"] if f.endswith(".pyd")}
    builtin = set(sys.builtin_module_names)
    app_mods = {}
    for d in ("harness", "native"):
        for f in os.listdir(os.path.join(app, d)):
            if f.endswith(".py"):
                app_mods[f[:-3]] = os.path.join(app, d, f)

    def kept(name):
        top = name.split(".")[0]
        if importlib.machinery.FrozenImporter.find_spec(name) is not None:
            return True  # frozen into python3*.dll (zipimport, _frozen_importlib, ...)
        return (name in keep["mod"] or top in keep["pkg"] and name not in keep["drop"]
                or name in builtin or name in pyds
                or name in app_mods or name in keep["opt"] or top in keep["opt"])

    todo = []
    for m in sorted(keep["mod"]):
        todo.append(m)
    for p in keep["pkg"]:
        spec = importlib.util.find_spec(p)
        for mi in pkgutil.iter_modules(spec.submodule_search_locations, p + "."):
            if mi.name not in keep["drop"]:
                todo.append(mi.name)
    problems = []
    seen = set()

    def deps_of(name, code, package):
        for d, parent in sorted(code_imports(code, package), key=str):
            if d in seen or kept(d):
                continue
            if parent is not None and not kept(parent):
                continue  # the parent module itself is reported
            try:
                mod = importlib.import_module(d)
            except ImportError:
                if parent is not None:
                    continue  # "from parent import y" with y an attribute of a kept module
                mod = None
            if mod is not None and mod.__spec__ is not None and kept(mod.__spec__.name):
                continue  # an alias of a kept module: os.path is ntpath, collections.abc is _collections_abc
            problems.append(f"{d}  (imported by {name})")
            seen.add(d)

    for m in todo:
        spec = importlib.util.find_spec(m)
        try:
            code = spec.loader.get_code(m)
        except ImportError:
            continue  # frozen into python3*.dll under another name (importlib._bootstrap): no zip entry needed
        if code is None:
            continue
        pkg = m if spec.submodule_search_locations is not None else m.rpartition(".")[0]
        deps_of(m, code, pkg)
    for m, path in sorted(app_mods.items()):
        if m.startswith("test_") or m in ("watchfeed",):
            continue
        with open(path, encoding="utf-8") as f:
            code = compile(f.read(), path, "exec")
        deps_of(f"app {m}", code, "")
    text = "\n".join(problems) + ("\n" if problems else "")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text or "ok\n")
    else:
        sys.stdout.write(text or "ok\n")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
