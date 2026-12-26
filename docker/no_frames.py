"""Run one of the released scripts without drawing its video (for software rendering, which is slow).

usage: python3 docker/no_frames.py <scooping|hanging|hooking>.py [options]

Only the images of the video camera ('+x+z') are replaced by black ones and the mp4 file is not written.
The images for the matching, the options, the planning and the simulation steps stay the same.
"""
import runpy
import sys
from pathlib import Path

import numpy as np

import env.tableScene as table_scene
import utils.camera_utils as camera_utils

BLACK = np.zeros((8, 8, 4), dtype=np.uint8)
draw = table_scene.get_rgba_img


def draw_unless_video(camera, *args, **kwargs):
    if camera.get_name() == '+x+z':
        return BLACK
    return draw(camera, *args, **kwargs)


def no_video(*_args, **_kwargs):
    print('no video written')


def main():
    table_scene.get_rgba_img = draw_unless_video
    camera_utils.imgs2mp4 = no_video
    path = Path(__file__).resolve().parent.parent / 'scripts' / Path(sys.argv[1]).name
    sys.argv = sys.argv[1:]
    runpy.run_path(str(path), run_name='__main__')


if __name__ == '__main__':
    main()
