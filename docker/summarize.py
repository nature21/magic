"""Compare $MAGIC_OUT/results.jsonl with the MAGIC row of Table I (arXiv 2411.09627)."""
import json
import math
import os
import statistics
import sys
from pathlib import Path

from benchmark import CYLINDERS, README_HOOKS, SUITES, TOOLS

REFERENCE_BALL = 0.025  # half size of the ball in the hooking demonstration


def wilson(good, total, z=1.959964):
    """95 % interval of a success rate, in percent."""
    if total == 0:
        return 0.0, 100.0
    rate = good / total
    middle = (rate + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return 100 * max(0.0, middle - half), 100 * min(1.0, middle + half)


def load():
    path = Path(os.environ.get('MAGIC_OUT', 'out')) / 'results.jsonl'
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row['status'] != 'infra':
            rows[row['suite'], row['case']] = row
    return rows


def select_tools(rows):
    """Own rule after the score of the paper: smallest |r_ref / o_ref - r_tool / o| of the top-0 candidates."""
    chosen = []
    for size in CYLINDERS:
        scores = {}
        for tool in TOOLS:
            row = rows.get(('hooking_fg', f'{tool}_o{size}_s0'))
            if row and row['radii']:
                reference, target = row['radii'][0]
                scores[tool] = abs(reference / REFERENCE_BALL - target / size)
        if scores:
            chosen.append((min(scores, key=scores.get), size))
            print(f'  cylinder {size}: ' + ', '.join(f'{t} {s:.3f}' for t, s in sorted(scores.items())))
    return chosen


def in_pairs(row, pairs):
    tool, size, _ = row['case'].split('_')
    return (tool, float(size[1:])) in pairs


def main():
    rows = load()
    print('tool selection scores (smaller is better):')
    chosen = select_tools(rows)
    print('  selected:', ', '.join(f'{t} for {s}' for t, s in chosen))

    def suite(name, pairs=None):
        return [r for (s, _), r in rows.items() if s == name and (pairs is None or in_pairs(r, pairs))]

    table = [
        ('Scooping FG', 'scooping_fg', None, 94.4), ('Scooping Arm', 'scooping_arm', None, 65.4),
        ('Hanging FG', 'hanging_fg', None, 92.9), ('Hanging Arm', 'hanging_arm', None, 84.3),
        ('Hooking FG, no tool selection', 'hooking_fg', None, 65.0),
        ('Hooking FG, tool selected', 'hooking_fg', chosen, 100.0),
        ('Hooking Arm, tool selected', 'hooking_arm', chosen, 63.3),
        ('Hooking FG, README pairs', 'hooking_fg', README_HOOKS, None),
        ('Hooking Arm, README pairs', 'hooking_arm', README_HOOKS, None),
    ]
    passed = []
    print(f"{'number':32s} {'ours':>16s} {'95 % interval':>15s} {'paper':>6s}  verdict  median s/case")
    for label, name, pairs, paper in table:
        some = suite(name, pairs)
        good, total = sum(r['success'] for r in some), len(some)
        low, high = wilson(good, total)
        verdict = '-'
        if paper is not None:
            planned = 15 if pairs is not None else len(list(SUITES[name]()))
            if total == 0:
                ok, verdict = False, 'NO DATA'
            else:
                ok = good / total >= 0.8 if paper == 100.0 else paper <= high
                verdict = ('pass' if ok else 'FAIL') + ('' if total == planned else f' ({total}/{planned})')
            passed.append(ok)
        rate = 100 * good / total if total else float('nan')
        seconds = statistics.median(r['seconds'] for r in some) if some else float('nan')
        print(f'{label:32s} {good:4d}/{total:<4d}{rate:6.1f} % {low:6.1f}-{high:5.1f} % '
              f"{'-' if paper is None else paper:>6}  {verdict:8s} {seconds:6.1f}")
    for name, label in (('scooping_fg', 'Scooping FG'), ('hooking_fg', 'Hooking FG')):
        some = suite(name)
        first = sum(bool(r['tops'] and r['tops'][0]) for r in some)
        print(f'{label}: first candidate alone succeeds in {first}/{len(some)}')
    for name in ('scooping_fg', 'hanging_fg', 'hanging_arm'):
        again = suite(f'{name}_repeat')
        if again:
            same = sum(r['success'] == rows[name, r['case']]['success'] for r in again if (name, r['case']) in rows)
            print(f'repeat of {name}: {same}/{len(again)} cases with the same outcome')
    bad = [r for r in rows.values() if r['status'] != 'ok']
    print(f'cases without a normal end (counted as failures): {len(bad)}')
    for row in bad:
        print('  ', row['suite'], row['case'], row['status'])
    print(f"[table] {sum(passed)} of {len(passed)} numbers pass")
    print(f"[table] RESULT: {'PASS' if all(passed) else 'FAIL'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
