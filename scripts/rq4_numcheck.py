"""Number bookkeeping for RQ4_RESULTS.md (copy of rq3_numcheck.py with the RQ4 root): the generator registers every number it prints, the checker re-derives it.

Generator side (make_rq4_results_md.py):
    N = Numbers()
    N.get('metrics/directional_gap.csv', "population=='all_gt' and grouping=='overall' and method=='none' and "
          "blur_length==21", 'dR', fmt='{:+.1f}', scale=100)   -> '+3.2' (string put in the document)
    N.const(0.25)                                              -> '0.25' (a design constant, not a result)
    N.save('experiments/rq3/RQ4_numbers.json')
Checker side (python scripts/rq4_numcheck.py):
    1. every registered number: reload the CSV, apply the same query (must give exactly one row), apply scale and
       format again, compare with the stored text, and check that the text occurs in RQ4_RESULTS.md;
    2. every decimal number written in RQ4_RESULTS.md (pattern d.d) must be one of the registered texts
       (results or constants), so no number can be typed by hand without a source.
Exit code 1 and a list of problems if anything does not match.
"""
import json
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RQ3 = os.path.join(ROOT, 'experiments', 'rq4')  # (name kept from the RQ3 version; points to RQ4)


def _fmt(v, fmt, scale):
    """fmt 'p3': p-values, printed as '< 0.001' below 0.001, otherwise with 3 decimals."""
    if fmt == 'p3':
        return '< 0.001' if v < 0.001 else f'{v:.3f}'
    t = fmt.format(v * scale)
    if t[:1] in '+-' and float(t) == 0:  # a value that rounds to zero is printed without a sign ('-0.0' -> '0.0')
        t = t[1:]
    return t


def _kv(path):
    return {a: float(b) for a, b in (l.split() for l in open(path) if l.strip())}


class Numbers:
    def __init__(self):
        self.items = []
        self._cache = {}

    def _df(self, f):
        if f not in self._cache:
            self._cache[f] = pd.read_csv(os.path.join(RQ3, f), low_memory=False)
        return self._cache[f]

    def value(self, f, query, col):
        d = self._df(f).query(query)
        if len(d) != 1:
            raise ValueError(f'{f}: query {query!r} gives {len(d)} rows')
        return d.iloc[0][col]

    def get(self, f, query, col, fmt='{:.1f}', scale=1.0, mapping=None):
        """mapping: for text cells such as verdicts, the label printed in the document for each raw value."""
        v = self.value(f, query, col)
        if mapping is not None:
            txt = mapping[str(v)]
        else:
            txt = _fmt(v, fmt, scale) if isinstance(v, (int, float)) or hasattr(v, 'dtype') else str(v)
        it = dict(kind='csv', file=f, query=query, col=col, fmt=fmt, scale=scale, text=txt)
        if mapping is not None:
            it['mapping'] = mapping
        self.items.append(it)
        return txt

    def getkv(self, f, key, fmt='{:.1f}'):
        """Plain text file with one 'key value' pair per line (e.g. smoke/wall_seconds.txt)."""
        txt = fmt.format(_kv(os.path.join(RQ3, f))[key])
        self.items.append(dict(kind='kv', file=f, key=key, fmt=fmt, scale=1.0, text=txt))
        return txt

    def getj(self, f, key, fmt='{:.1f}', scale=1.0):
        v = json.load(open(os.path.join(RQ3, f)))[key]
        txt = fmt.format(v * scale)
        self.items.append(dict(kind='json', file=f, key=key, fmt=fmt, scale=scale, text=txt))
        return txt

    def const(self, v, fmt='{:g}'):
        txt = fmt.format(v)
        self.items.append(dict(kind='const', text=txt))
        return txt

    def save(self, path):
        json.dump(self.items, open(path, 'w'), indent=1)


def check(md_path=os.path.join(RQ3, 'RQ4_RESULTS.md'), num_path=os.path.join(RQ3, 'RQ4_numbers.json')):
    md = open(md_path).read().replace('\\|', '|')  # table cells escape '|' as '\|'
    items = json.load(open(num_path))
    N = Numbers()
    problems, n_csv = [], 0
    for it in items:
        if it['kind'] == 'const':
            continue
        n_csv += 1
        try:
            if it['kind'] == 'json':
                v = json.load(open(os.path.join(RQ3, it['file'])))[it['key']]
            elif it['kind'] == 'kv':
                v = _kv(os.path.join(RQ3, it['file']))[it['key']]
            else:
                v = N.value(it['file'], it['query'], it['col'])
            if 'mapping' in it:
                txt = it['mapping'][str(v)]
            else:
                txt = _fmt(v, it['fmt'], it['scale']) if not isinstance(v, str) else v
        except Exception as e:  # noqa: BLE001
            problems.append(f'cannot re-derive {it}: {e}')
            continue
        if txt != it['text']:
            problems.append(f'{it["file"]} [{it.get("query", it.get("key"))}] {it.get("col", "")}: '
                            f'document {it["text"]} != data {txt}')
        if it['text'] not in md:
            problems.append(f'registered number {it["text"]} ({it.get("col", it.get("key"))}) not in the document')
    known = {it['text'].lstrip('+-') for it in items}
    body = re.sub(r'`[^`]*`', '', md)  # code spans (file names, commands) are not results
    body = re.sub(r'\]\([^)]*\)', ']', body)  # link targets
    stray = sorted({m.lstrip('+-') for m in re.findall(r'[-+]?\d+\.\d+', body)} - known)
    for s in stray:
        problems.append(f'decimal number {s} in the document has no registered source')
    return n_csv, len(items), problems


if __name__ == '__main__':
    n_csv, n_all, problems = check()
    print(f'checked {n_csv} data-derived numbers ({n_all} registered incl. constants); problems: {len(problems)}')
    for p in problems:
        print('  -', p)
    sys.exit(1 if problems else 0)
