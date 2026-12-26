"""Hooking: read the matching score of the paper for each tool, and test mirrored images (information only).

usage: python3 docker/tool_scores.py run [--use_e2 1] [--channels 1] [--repeat N]
                                                                       one match per tool, then the five cylinders without robot
       python3 docker/tool_scores.py table [results.jsonl]             tool choice for every weight, and success rates

match() computes the DINOv2 score of every candidate and does not return it. This script keeps the value that the authors'
patch_match returns, and uses their analogy() and plan_without_robot() as they are. Paper (Sec. III): score = s_dino + lambda * s_curv,
with s_curv = |r_ref / o_ref - r_tool / o|. s_curv is 0 for a perfect match and lambda is not given, so the table uses
s_dino - L * s_curv and covers every L >= 0. --channels 1 normalises the features along the channels in patch_match (cosine
similarity, as in the paper) instead of along the image rows; the change is made in memory. Output: $MAGIC_OUT/tool_scores.jsonl.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from benchmark import CYLINDERS, OUT, ROOT, TOOLS

REFERENCE_BALL = 0.025  # size of the ball in the hooking demonstration
SCORES = OUT / 'tool_scores.jsonl'


class ChannelNormalize:
    """torch.nn.functional for patch_match, with normalize() along the channels of (C, H, W) tensors."""

    def __init__(self, functional):
        self.functional = functional

    def __getattr__(self, name):
        return getattr(self.functional, name)

    def normalize(self, tensor, dim):
        return self.functional.normalize(tensor, dim=0 if tensor.dim() == 3 else dim)


def run(use_e2, channels, repeat):
    import numpy as np

    work = OUT / 'work'
    work.mkdir(parents=True, exist_ok=True)
    for folder in ('assets', 'reference'):
        if not (work / folder).exists():
            (work / folder).symlink_to(ROOT / folder)
    os.chdir(work)

    import image_features.match as feature_match
    import magic.match as matching
    from scripts import hooking

    if channels:
        feature_match.F = ChannelNormalize(feature_match.F)
    kept = []
    patch_match = matching.patch_match

    def keep_scores(*args, **kwargs):
        result = patch_match(*args, **kwargs)
        if kwargs.get('return_match_scores'):
            kept.append((result[1], result[3]))
        return result

    matching.patch_match = keep_scores
    desc = f'scores_e{use_e2}_c{channels}_{repeat}'
    for tool in TOOLS:
        dino = None
        for size in CYLINDERS:
            np.random.seed(0)
            result = hooking.analogy(tool, target_name='cylinder', top_k=3, read_from_result=dino is not None,
                                     target_half_size=size, desc=desc, use_reflection=bool(use_e2))
            if dino is None:
                order, scores = kept[-1]
                chosen = [int(i) for i in np.argsort(-order)[:3]]
                dino = [float(scores[i]) for i in chosen]
            radii = [[float(c['reference_radius_of_curvature']), float(c['target_radius_of_curvature'])]
                     for c in result['analogy_results']]
            tops = []
            for candidate in result['analogy_results']:
                tops.append(bool(hooking.plan_without_robot(result['target_scene'], candidate['transfer_tool_pose'])))
                if tops[-1]:
                    break
            row = {'use_e2': use_e2, 'channels': channels, 'repeat': repeat, 'tool': tool, 'cylinder': size,
                   'images': chosen, 's_dino': dino, 'radii': radii, 'tops': tops, 'success': tops[-1]}
            with SCORES.open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            print('[scores]', json.dumps(row), flush=True)


def choices(lines):
    """lines: (tool, a, b) with score a - L * b. Returns [(from L, to L, tool)] for L from 0 to infinity."""
    cuts = {0.0}
    for _, a1, b1 in lines:
        for _, a2, b2 in lines:
            if b1 != b2 and (a1 - a2) / (b1 - b2) > 0:
                cuts.add((a1 - a2) / (b1 - b2))
    cuts = sorted(cuts)
    pieces = []
    for low, high in zip(cuts, [*cuts[1:], float('inf')]):
        middle = low + 1 if high == float('inf') else (low + high) / 2
        tool = max(lines, key=lambda line: line[1] - middle * line[2])[0]
        if pieces and pieces[-1][2] == tool:
            pieces[-1] = (pieces[-1][0], high, tool)
        else:
            pieces.append((low, high, tool))
    return pieces


def table(results):
    rows = [json.loads(line) for line in SCORES.read_text().splitlines()]
    def setting(row):
        return row['use_e2'], row.get('channels', 0), row['repeat']

    for use_e2, channels, repeat in sorted({setting(r) for r in rows}):
        some = [r for r in rows if setting(r) == (use_e2, channels, repeat)]
        good = [f"{r['tool']} {r['cylinder']}" for r in some if r['success']]
        print(f'\nuse_e2 {use_e2}, channels {channels}, repeat {repeat}: '
              f'hooking FG without tool selection {len(good)}/{len(some)}: {", ".join(good)}')
        for tool in TOOLS:
            first = next(r for r in some if r['tool'] == tool)
            print(f"  {tool:9s} s_dino of the 3 candidates {[round(s, 4) for s in first['s_dino']]}, images {first['images']}, "
                  f"r_ref {1000 * first['radii'][0][0]:.1f} mm, r_tool {[round(1000 * r[1], 1) for r in first['radii']]} mm")
        for label, count in (('first candidate', 1), ('best of 3 candidates', 3)):
            print(f' tool choice, {label}:')
            pieces = {}
            for size in CYLINDERS:
                lines = [(r['tool'], s, abs(ref / REFERENCE_BALL - own / size)) for r in some if r['cylinder'] == size
                         for s, (ref, own) in list(zip(r['s_dino'], r['radii']))[:count]]
                pieces[size] = choices(lines)
            cuts = sorted({low for p in pieces.values() for low, _, _ in p})
            for low, high in zip(cuts, [*cuts[1:], float('inf')]):
                picks = [next(t for a, b, t in pieces[size] if a <= low and high <= b) for size in CYLINDERS]
                same = sum(r['success'] for r in some if (r['tool'], r['cylinder']) in set(zip(picks, CYLINDERS)))
                print(f'  L {low:.4f} to {high:.4f}: {", ".join(picks)} | this run {same}/5{rates(results, picks)}')


def rates(results, picks):
    text = ''
    for suite in ('hooking_fg', 'hooking_arm') if results else ():
        found = [r for tool, size in zip(picks, CYLINDERS) for r in results
                 if r['suite'] == suite and r['case'].startswith(f'{tool}_o{size}_s')]
        text += f" | {suite} {sum(r['success'] for r in found)}/{len(found)}"
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'table'])
    parser.add_argument('results', nargs='?', help='results.jsonl of benchmark.py, to look up the success of the chosen pairs')
    parser.add_argument('--use_e2', type=int, default=0)
    parser.add_argument('--channels', type=int, default=0)
    parser.add_argument('--repeat', type=int, default=0)
    args = parser.parse_args()
    if args.action == 'run':
        run(args.use_e2, args.channels, args.repeat)
        return 0
    results = []
    if args.results:
        results = [json.loads(line) for line in Path(args.results).read_text().splitlines()]
        results = [r for r in results if r['status'] != 'infra']
    table(results)
    return 0


if __name__ == '__main__':
    sys.exit(main())
