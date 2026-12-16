#!/usr/bin/env python
"""Fail if a generated notebook uses a name before an earlier cell assigns it.

The 262/264 folder lost time twice to a builder `str.replace` that matched
nothing: the notebook still built, still parsed, and failed at runtime with a
NameError. Run this after every `build_nb*.py`.

    python check_nb.py step0a_convert.ipynb
"""
import ast, builtins, json, sys

def names(src):
    tree = ast.parse(src)
    used, assigned = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (assigned if isinstance(node.ctx, ast.Store) else used).add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for al in node.names:
                assigned.add((al.asname or al.name).split('.')[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assigned.add(node.name)
            for a in [*node.args.args, *node.args.kwonlyargs,
                      *([node.args.vararg] if node.args.vararg else []),
                      *([node.args.kwarg] if node.args.kwarg else [])]:
                assigned.add(a.arg)
        elif isinstance(node, ast.Lambda):
            for a in node.args.args:
                assigned.add(a.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            assigned.add(node.name)
    return used, assigned

def main(path):
    cells = [''.join(c['source']) for c in json.load(open(path))['cells']
             if c['cell_type'] == 'code']
    defined, bad = set(dir(builtins)), []
    for i, src in enumerate(cells):
        used, assigned = names(src)
        bad += [(i, n) for n in sorted(used - assigned - defined)]
        defined |= assigned
    if bad:
        print(f'{path}: NAMES USED BEFORE ASSIGNMENT')
        for i, n in bad:
            print(f'  code cell {i}: {n}')
        return 1
    print(f'{path}: OK, {len(cells)} code cells, every name assigned before use')
    return 0

if __name__ == '__main__':
    sys.exit(max(main(p) for p in sys.argv[1:]))
