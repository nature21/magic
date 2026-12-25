"""Run the released scripts over the cases of Table I, one process per case, and store the results.

usage: python3 docker/benchmark.py <suite> [<suite> ...] [--limit-minutes N]

Each case writes a log and one line of $MAGIC_OUT/results.jsonl; finished cases are skipped, so the
run can be stopped and started again. If a GPU is visible, every case first checks that nobody else
uses it (waits for at most --gpu-wait seconds, then ends with code 75). With --jobs N the cases run in
groups of N at a time, and the check is made before every group.
"""
import argparse
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get('MAGIC_OUT', 'out')).resolve()
RESULTS = OUT / 'results.jsonl'
CASE_LIMIT = 900  # seconds

SPOONS = range(1, 7)
BALLS = (0.015, 0.035, 0.045)
TOOLS = ('caliper', 'hanger', 'scissors', 'watch')
CYLINDERS = (0.015, 0.02, 0.025, 0.03, 0.035)
INFRA = re.compile(r'CUDA out of memory|ErrorDeviceLost|ErrorOutOfDeviceMemory|CUDA error|No space left')


def mug_ids():
    """The mugs that hanging.py does not skip (read from the source, without importing SAPIEN)."""
    source = (ROOT / 'env/envs/mugScene.py').read_text()
    skipped = {int(i) for i in re.findall(r"^    (\d+): '", source, re.M)}
    return [i for i in range(201) if i not in skipped]


def shuffled_mugs():
    ids = mug_ids()
    random.Random(898).shuffle(ids)
    return ids


def scooping(arm, seeds, desc='exp', cases=None):
    for seed in seeds:
        for spoon, ball in cases or [(s, b) for s in SPOONS for b in BALLS]:
            yield (f'spoon{spoon}_r{ball}_s{seed}', 'scooping.py',
                   ['--spoon_id', spoon, '--target', ball, '--seed', seed, '--with_robot', arm,
                    '--save_video', arm, '--desc', desc])


def hanging(arm, seeds, desc='exp', cases=None):
    for seed in seeds:
        for mug in cases or shuffled_mugs():
            yield (f'mug{mug:03d}_s{seed}', 'hanging.py',
                   ['--mug_id', mug, '--seed', seed, '--with_robot', arm, '--save_video', arm, '--desc', desc])


def hooking(arm, seeds, desc='exp', cases=None):
    for seed in seeds:
        for tool, size in cases or [(t, c) for t in TOOLS for c in CYLINDERS]:
            yield (f'{tool}_o{size}_s{seed}', 'hooking.py',
                   ['--tool', tool, '--target', size, '--seed', seed, '--with_robot', arm,
                    '--save_video', arm, '--desc', desc])


README_HOOKS = [('scissors', 0.015), ('hanger', 0.02), ('caliper', 0.025), ('watch', 0.035)]


# tools selected by summarize.py from hooking_fg (seed 0), and the README pairs
NEEDED = {('caliper', 0.015), ('hanger', 0.02), ('hanger', 0.025), ('watch', 0.03), ('watch', 0.035), *README_HOOKS}


def hooking_arm():
    """The pairs that count for the table first, then the other ones."""
    pairs = sorted(((t, c) for t in TOOLS for c in CYLINDERS), key=lambda pair: pair not in NEEDED)
    split = len(NEEDED)
    return [*hooking(1, [0, 1, 2], 'exp', pairs[:split]), *hooking(1, [0, 1, 2], 'exp', pairs[split:])]


SUITES = {
    'scooping_fg': lambda: scooping(0, [0]),
    'scooping_arm': lambda: scooping(1, [0, 1, 2]),
    'hanging_fg': lambda: hanging(0, [0]),
    'hanging_arm': lambda: hanging(1, [0]),
    'hooking_fg': lambda: hooking(0, [0, 1, 2]),
    'hooking_arm': hooking_arm,
    # repeats, with a new match (own --desc)
    'scooping_fg_repeat': lambda: scooping(0, [0], 'repeat', [(s, 0.035) for s in SPOONS]),
    'hanging_fg_repeat': lambda: hanging(0, [0], 'repeat', shuffled_mugs()[:10]),
    'hanging_arm_repeat': lambda: hanging(1, [0], 'repeat', shuffled_mugs()[:5]),
}


def wait_for_gpu(limit):
    """Wait until the GPU (if there is one) has no other load. False if it stays busy or hot."""
    if shutil.which('nvidia-smi') is None:
        return True
    end = time.time() + limit
    while True:
        query = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.free,temperature.gpu',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, check=False)
        if query.returncode != 0:
            return True  # no GPU in this container
        load, used, free, heat = (int(v) for v in query.stdout.splitlines()[0].split(','))
        if load <= 15 and used < 1500 and free > 8000 and heat < 75:
            return True
        if time.time() > end:
            print(f'GPU not free: load {load} %, {used} MiB used, {heat} C', flush=True)
            return False
        time.sleep(10)


def parse(script, text):
    """Success of the last candidate, results of every printed candidate, radii of curvature."""
    if script == 'hanging.py':
        tops = re.findall(r'^-+ Mug \d+ success: (True|False) -+', text, re.M)
    else:
        tops = re.findall(r'top \d+, .*?success: (True|False)', text)
    radii = re.findall(r'^radii_of_curvature: (\S+) (\S+)', text, re.M)
    tops = [t == 'True' for t in tops]
    return (tops[-1] if tops else None), tops, [[float(a), float(b)] for a, b in radii]


def run_case(suite, name, script, options, no_frames=False):
    work = OUT / 'work'
    work.mkdir(parents=True, exist_ok=True)
    for folder in ('assets', 'reference'):  # the scripts open these from the current folder
        try:
            (work / folder).symlink_to(ROOT / folder)
        except FileExistsError:
            pass
    log = OUT / 'logs' / suite / f'{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    prefix = []
    if no_frames and options[options.index('--save_video') + 1]:
        prefix = [str(ROOT / 'docker/no_frames.py')]
    command = [sys.executable, *prefix, str(ROOT / 'scripts' / script), *map(str, options)]
    start = time.time()
    status = 'ok'
    with log.open('w') as stream:
        process = subprocess.Popen(command, cwd=work, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(CASE_LIMIT)
            if code != 0:
                status = f'exit {code}'
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            status = 'time limit'
    text = log.read_text(errors='replace')
    success, tops, radii = parse(script, text)
    if success is None and status == 'ok':
        status = 'no result'
    if status != 'ok' and INFRA.search(text):
        status = 'infra'
    row = {'suite': suite, 'case': name, 'success': bool(success) and status == 'ok', 'status': status,
           'tops': tops, 'radii': radii, 'seconds': round(time.time() - start, 1), 'frames': not no_frames,
           'device': 'cpu' if shutil.which('nvidia-smi') is None else 'gpu'}
    with RESULTS.open('a') as stream:
        stream.write(json.dumps(row) + '\n')
    print(f"{suite:20s} {name:24s} success={row['success']!s:5s} {status:10s} {row['seconds']:6.1f} s", flush=True)
    return row


def finished():
    if not RESULTS.exists():
        return set()
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines()]
    return {(r['suite'], r['case']) for r in rows if r['status'] != 'infra'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('suites', nargs='+', choices=sorted(SUITES))
    parser.add_argument('--limit-minutes', type=float, default=1e9, help='start no new case after this time')
    parser.add_argument('--max-cases', type=int, default=10 ** 9, help='first N cases of each suite')
    parser.add_argument('--jobs', type=int, default=1, help='cases at the same time (changes the times)')
    parser.add_argument('--no-frames', action='store_true', help='Arm: do not draw the video (docker/no_frames.py)')
    parser.add_argument('--gpu-wait', type=float, default=600)
    args = parser.parse_args()
    end = time.time() + 60 * args.limit_minutes
    OUT.mkdir(parents=True, exist_ok=True)
    done = finished()
    for suite in args.suites:
        cases = [c for c in list(SUITES[suite]())[:args.max_cases] if (suite, c[0]) not in done]
        for first in range(0, len(cases), args.jobs):
            if time.time() > end:
                print('time of this batch is over', flush=True)
                return 0
            if not wait_for_gpu(args.gpu_wait):
                return 75
            with ThreadPoolExecutor(args.jobs) as pool:
                list(pool.map(lambda case: run_case(suite, *case, no_frames=args.no_frames), cases[first:first + args.jobs]))
    print('all cases of these suites are done', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
