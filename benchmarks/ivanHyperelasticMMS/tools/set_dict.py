#!/usr/bin/env python3
"""Set entries of an OpenFOAM dictionary sub-block, in place.

  set_dict.py <file> <anchor> <settings-file>

<anchor> is the name of the block the entries go into ("options" for the
PETSc options of fvSolution, the solid-model Coeffs name for solidProperties).
Each line of <settings-file> is either a full entry to add or replace
("key value;", or a sub-dictionary "key { ... }" on one line), or "-key" to
remove an entry. Blank lines and lines starting with # are ignored. An entry
already in the block with the same key is replaced in place; new entries are
appended at the end of the block. The block's other lines are not touched.
"""
import re, sys

path, anchor, settings = sys.argv[1:4]
text = open(path).read().split('\n')

# Locate the block: line "<anchor>" (optionally followed by "{" on the next line)
start = None
for i, l in enumerate(text):
    if re.match(r'^\s*' + re.escape(anchor) + r'\s*(\{.*)?$', l):
        start = i
        break
if start is None:
    sys.exit(f'set_dict: no block {anchor} in {path}')
open_i = start if '{' in text[start] else start + 1
depth, end = 0, None
for i in range(open_i, len(text)):
    depth += text[i].count('{') - text[i].count('}')
    if depth == 0:
        end = i
        break
indent = re.match(r'^(\s*)', text[open_i]).group(1) + '    '

def key_of(entry):
    return re.match(r'^\s*"?([^\s";{]+)"?', entry).group(1)

def find(key):
    """(first, last) line of a top-level entry of the block with this key"""
    d = 0
    i = open_i + 1
    while i < end:
        l = text[i]
        if d == 0 and re.match(r'^\s*"?' + re.escape(key) + r'"?(\s|;|$|\{)', l):
            j, dd = i, l.count('{') - l.count('}')
            if dd == 0 and '{' not in l and i + 1 < end and text[i + 1].strip() == '{':
                j += 1; dd = 1
            while dd > 0:
                j += 1; dd += text[j].count('{') - text[j].count('}')
            return i, j
        d += l.count('{') - l.count('}')
        i += 1
    return None

for raw in open(settings):
    s = raw.strip()
    if not s or s.startswith('#'):
        continue
    if s.startswith('-'):
        loc = find(s[1:])
        if loc:
            del text[loc[0]:loc[1] + 1]
            end -= loc[1] - loc[0] + 1
        continue
    loc = find(key_of(s))
    line = indent + s
    if loc:
        text[loc[0]:loc[1] + 1] = [line]
        end -= loc[1] - loc[0]
    else:
        text.insert(end, line)
        end += 1
open(path, 'w').write('\n'.join(text))
