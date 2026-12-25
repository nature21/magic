"""Three README commands (scooping, hanging, hooking), each without (FG) and with the robot arm.

PASS: all three FG cases and at least two of the three Arm cases succeed. The grasps and motion plans of the arm
are random and not seeded, so a single Arm case can fail.
"""
import shutil
import sys

from benchmark import hanging, hooking, run_case, scooping, wait_for_gpu


def main():
    wait_for_gpu(60)
    no_frames = shutil.which('nvidia-smi') is None  # software rendering: leave out the videos
    good = {}
    for label, arm in (('demo_fg', 0), ('demo_arm', 1)):
        cases = [*scooping(arm, [0], 'demo', [(1, 0.035)]), *hanging(arm, [0], 'demo', [1]),
                 *hooking(arm, [0], 'demo', [('caliper', 0.025)])]
        good[label] = sum(run_case(label, *case, no_frames=no_frames)['success'] for case in cases)
    passed = good['demo_fg'] == 3 and good['demo_arm'] >= 2
    print(f"[demo] without robot: {good['demo_fg']} of 3, with robot: {good['demo_arm']} of 3 succeeded")
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
