---
venue: ICRA
year: 2025
repo: nature21__magic
url: https://github.com/nature21/magic
commit: 84a8f80
paper: One-Shot Manipulation Strategy Learning by Making Contact Analogies
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/fetch_assets.sh, docker/constraints.txt, docker/benchmark.py, docker/summarize.py, docker/no_frames.py, docker/tool_scores.py, docker/demo.py, docker/cpu/Dockerfile, docker/cpu/lavapipe_layer.c, docker/cpu/lavapipe_layer.json
base_image: python:3.10-slim-bookworm
gpu_required: optional
data: "downloaded: assets of the authors (Google Drive, 49 MB: 7 spoons, 201 mugs, tools, robot) and public DINOv2 ViT-B/14 weights (346 MB)"
demo: "one README case of each task (scooping, hanging, hooking), without and with the robot arm"
run_command: "bash docker/fetch_assets.sh ./magic_data && docker build -t magic:demo . && docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v $PWD/magic_data/assets:/magic/assets:ro -v $PWD/out:/out magic:demo"
result: partial
result_detail: "Table I, MAGIC, authors' scripts, 6 of 7 preset numbers met: scooping FG 17/18 = 94.4 % (paper 94.4), Arm 39/54 = 72.2 % (65.4); hanging FG 124/134 = 92.5 % (92.9), Arm 108/134 = 80.6 % (84.3); hooking without tool selection 31/60 = 51.7 % (65.0, FAIL); with own tool selection rule (not in the code) FG 12/15 = 80 % (100), Arm 10/15 = 66.7 % (63.3)"
fixes: "pip rejects typing-extensions from the PyTorch index (torch installed with --no-deps, the rest from PyPI with uv, versions as of March 2025); VK_ICD_FILENAMES set, because SAPIEN 2.2.2 looks only in /usr/share; DINOv2 code and weights stored in the image; own runner, tool selection rule and summary; small Vulkan layer so that SAPIEN also renders on the CPU (lavapipe); upstream files unchanged"
image_size: 7.8 GB
build_minutes: 10
work_minutes: 640
date: "2026-12-25"
---

## Summary

MAGIC finds on a new object the contact point that corresponds to the one of a single demonstration: first with
DINOv2 features (global), then with the radius and sign of the curvature of the outline (local). SAPIEN 2 checks the
resulting motion, and the best three candidates are tried. The released scripts cover the three simulation tasks
with the paper's objects: 6 spoons x 3 balls, 134 mugs, 4 tools x 5 cylinders. They were run **unmodified, with the
released settings, over all these cases**, without robot ("FG", floating gripper)
and with the Panda arm ("Arm"). Two exceptions: Hooking Arm covers 8 of the 20 pairs (all that the table needs), and most
Arm cases ran without drawing the video (step 7).

| Table I, row MAGIC (success rate) | paper | ours | cases | 95 % interval (Wilson) | criterion |
| --- | --- | --- | --- | --- | --- |
| Scooping FG | 94.4 % | **94.4 %** | 17/18 | 74.2-99.0 % | pass |
| Scooping Arm | 65.4 % | **72.2 %** | 39/54 (3 seeds) | 59.1-82.4 % | pass |
| Hanging FG | 92.9 % | **92.5 %** | 124/134 | 86.8-95.9 % | pass |
| Hanging Arm | 84.3 % | **80.6 %** | 108/134 | 73.1-86.4 % | pass |
| Hooking FG, no tool selection | 65.0 % | **51.7 %** | 31/60 (3 seeds) | 39.3-63.8 % | **FAIL** |
| Hooking FG, tool selected (own rule) | 100 % | **80.0 %** | 12/15 (3 seeds) | 54.8-93.0 % | pass (limit 80 %) |
| Hooking Arm, tool selected (own rule) | 63.3 % | **66.7 %** | 10/15 (3 seeds) | 41.7-84.8 % | pass |

Scooping and hanging are reproduced. Hooking is only partly reproduced: without tool selection the rate is
lower than in the paper, and the tool selection of the paper is not in the released code. The criterion, fixed before
the first run, asked for all seven numbers, so the overall verdict is FAIL and the result **partial**. The baselines
of Table I and the hardware experiments are not in the repository.

## Repository

- `scripts/scooping.py`, `hanging.py`, `hooking.py`: one case per call. `--with_robot 0` = FG, `1` (default) = Arm.
  Each scene has its own `is_success()`; the scripts print it, so success is judged by the authors' code.
- `magic/` (matching, curvature), `image_features/` (DINOv2, SD-DINO, DIFT), `env/`, `manipulation_utils/`.
- `env/envs/mugScene.py` lists 67 of 201 mugs as unsuitable; the other 134 are the number in the paper.
- Not in the repository: PCA, FPFH+ICP, DINO-only and curvature-only baselines (only a leftover `only_dino` argument),
  tool selection, hanging from a held-out mug (Table II), KETO tasks (Table IV), real robot code.
- One issue (closed; how to convert meshes), one branch.

## Steps

1. **Paper.** Table I read from the page image (arXiv 2411.09627, p. 5). Set-up from Sec. IV and the appendix: 6 spoons
   and 3 balls, 134 mugs, 4 tools and 5 cylinders.
2. **Criterion** written before the first run: all 18 / 134 / 20 cases; seeds 0-2 for Scooping Arm and Hooking; a
   number passes if the paper's value is not above the upper end of the 95 % Wilson interval of our rate; for
   "Hooking FG, tool selected" (paper 100 %) at least 80 %; overall PASS only if all seven pass. It was not changed.
   The hanging-arm sample would have been cut to 60 random mugs (seed 898) above 4 h; the estimate was 3.8 h, so all ran.
3. **Tool selection (own rule, also written before)**, after the score of Sec. III: for a cylinder of radius o take the
   tool with the smallest |r_ref/0.025 - r_tool/o|, with the radii of curvature that `hooking.py` prints for its
   first candidate (seed 0). It chose caliper (0.015), hanger (0.02, 0.025) and watch (0.03, 0.035).
4. **Build.** `pip install torch ... --index-url https://download.pytorch.org/whl/cu121` stops at typing-extensions (the
   pip of the image rejects the file: "inconsistent Name: expected 'typing-extensions'"), so torch is installed with `--no-deps`. pip also chose OpenCV 5.1 for
   the unpinned `opencv-python`; it is held at 4.10, the version in the requirements for the headless package. `jupyter`,
   `diffusers` and `accelerate` were left out (only for the notebook, DIFT and SD-DINO).
5. **Vulkan.** `Cannot find a suitable rendering device`: SAPIEN 2.2.2 fills `VK_ICD_FILENAMES` only from
   `/usr/share/vulkan/icd.d`; the NVIDIA container runtime puts its file in `/etc/vulkan/icd.d`. Setting the variable helps.
6. **CPU path.** SAPIEN 2.2.2 rejects lavapipe of Mesa 22.3 (Debian 12). Mesa 25.0 (Debian 13) only lacks
   `VK_KHR_external_semaphore_fd`, which SAPIEN needs for CUDA; a small Vulkan layer (`docker/cpu/`) hides this.
   Then everything runs without a GPU, with about 5.5 s per image for DINOv2 on 3 cores.
7. **Runs**, three cases at a time in one container (`--cpus=3 --memory=24g`). The GPU was shared and often busy; a check
   before every group of three stopped the start in that case, and the group ran on the CPU image instead (GPU / CPU cases: Scooping FG 18/0, Scooping Arm 18/36, Hanging FG 100/34, Hanging Arm 36/98, Hooking FG 60/0, Hooking Arm 10/12).
   The code is the same on both. To save time, most Arm cases ran through `docker/no_frames.py`, which returns black
   images for the video camera only; the options, the planning and the simulation steps are those of the scripts.
8. **Repeats:** 6 FG scooping (ball 0.035), 10 FG hanging and 5 Arm hanging cases were run again with a new match, on the CPU: the outcome
   was the same in 21/21, also where the first run had used the GPU.

Cases repeated for a fault of the set-up, as the criterion allows: the first 3 hooking cases (the runner's work folder
lacked `reference/`) and 10 cases that ended with "CUDA out of memory" when other work filled the GPU.

## Result

```
tool selection scores (smaller is better):
  cylinder 0.015: caliper 0.680, hanger 2.515, scissors 2.921, watch 0.922
  cylinder 0.02: caliper 0.716, hanger 0.097, scissors 1.923, watch 0.567
  cylinder 0.025: caliper 0.133, hanger 0.048, scissors 1.359, watch 0.281
  cylinder 0.03: caliper 0.751, hanger 0.265, scissors 1.037, watch 0.050
  cylinder 0.035: caliper 0.337, hanger 0.362, scissors 0.695, watch 0.037
  selected: caliper for 0.015, hanger for 0.02, hanger for 0.025, watch for 0.03, watch for 0.035
number                                       ours   95 % interval  paper  verdict  median s/case
Scooping FG                        17/18    94.4 %   74.2- 99.0 %   94.4  pass       94.8
Scooping Arm                       39/54    72.2 %   59.1- 82.4 %   65.4  pass      436.6
Hanging FG                        124/134   92.5 %   86.8- 95.9 %   92.9  pass       66.0
Hanging Arm                       108/134   80.6 %   73.1- 86.4 %   84.3  pass       53.7
Hooking FG, no tool selection      31/60    51.7 %   39.3- 63.8 %   65.0  FAIL       76.8
Hooking FG, tool selected          12/15    80.0 %   54.8- 93.0 %  100.0  pass       77.6
Hooking Arm, tool selected         10/15    66.7 %   41.7- 84.8 %   63.3  pass      424.7
Hooking FG, README pairs           12/12   100.0 %   75.8-100.0 %      -  -          76.6
Hooking Arm, README pairs           9/12    75.0 %   46.8- 91.1 %      -  -         302.9
Scooping FG: first candidate alone succeeds in 13/18
Hooking FG: first candidate alone succeeds in 28/60
repeat of scooping_fg: 6/6 cases with the same outcome
repeat of hanging_fg: 10/10 cases with the same outcome
repeat of hanging_arm: 5/5 cases with the same outcome
cases without a normal end (counted as failures): 2
   hanging_fg mug179_s0 exit -11
   hooking_arm scissors_o0.015_s2 exit 1
[table] 6 of 7 numbers pass
[table] RESULT: FAIL
```

- **Scooping.** The only FG failure is spoon 3 (the one with the deep bowl) with the smallest ball. With the arm, spoon 3 gives
  7 of the 15 failures and the smallest ball 10 of them. The first candidate alone would give 13/18 (72 %; Table V
  "without simulation verification": 77.8 %).
- **Hanging.** 10 FG failures; one of them (mug 179) is a segmentation fault of our CPU run, not a judged failure, and that
  mug was hung with the arm later. 17 of the 26 Arm failures are mugs that succeed in FG, so they come from grasping or planning.
- **Hooking FG by pair (successes in 3 seeds).** The outcome depends on the pair much more than on the seed:

| | 0.015 | 0.02 | 0.025 | 0.03 | 0.035 |
| --- | --- | --- | --- | --- | --- |
| caliper | 3 | 3 | 3 | 3 | 0 |
| hanger | 0 | 3 | 3 | 2 | 1 |
| scissors | 3 | 3 | 1 | 0 | 0 |
| watch | 0 | 0 | 0 | 0 | 3 |

  This is 11, 10 and 10 of 20 per seed; the paper's 65.0 % would be 13 of 20. For every cylinder there is a tool that works in
  all three seeds, so 100 % is possible with a good choice. The four pairs of the README succeed in 12/12. Our rule fails
  only for 0.03, where it takes the watch (score 0.050) and not the hanger (0.265) or the caliper (0.751).
  The authors' rule may differ (for example, a choice after the simulation check); this is not known.
- **Time.** Median 66 s per FG case for hanging and 95 s for scooping (three at a time on 3 cores, mostly GPU), 34 s average in
  the paper. The times are only indicative: shared host, unknown hardware of the authors.

### Findings in the code

- `--seed` only sets NumPy. The point sampling of Open3D, which also places the objects (`load_mug`, `load_spoon` and
  others use the mean of sampled points), is not seeded, so the input image shifts slightly between runs: with the same seed the first
  candidate of the caliper had a radius of curvature of 2.1 mm or 17 mm. The paper calls the method "almost
  deterministic"; for the FG outcome this is nearly right (17 of 20 hooking pairs gave the same outcome in all seeds).
- `hooking.py`: when no grasp point is found near the match, `transfer()` returns `None` for it, but `plan()` computes with
  it: `TypeError: unsupported operand type(s) for -: 'NoneType' and 'float'` (line 226; scissors 0.015, seed 2; counted as a failure).
- (Withdrawn, see the last section.) `scooping.py` calls `plan(..., human_viewer=True)`, so `--with_robot 1` without `--save_video 1` opens a window (read
  in the code, not run). The README command has `--save_video 1` and works headless.
- README: the archive has `custom_obj` and `spoons` (as the code expects), not `custom_objects` and `shapenet_spoon`;
  the hanging videos go to `video/`, not `videos/`.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/nature21__magic.git
cd nature21__magic
bash docker/fetch_assets.sh ./magic_data
docker build -t magic:demo .
mkdir -p out && chmod 777 out
RUN="docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v $PWD/magic_data/assets:/magic/assets:ro -v $PWD/out:/out magic:demo"
$RUN                                       # demo
# Table I (hours; finished cases are skipped after a restart)
$RUN python3 docker/benchmark.py scooping_fg hanging_fg hooking_fg scooping_arm hanging_arm hooking_arm --jobs 3 --no-frames
$RUN python3 docker/summarize.py
# without a GPU
docker build -t magic:cpu --build-arg BASE=magic:demo docker/cpu
docker run --rm -v "$PWD/magic_data/assets:/magic/assets:ro" -v "$PWD/out:/out" magic:cpu
```

## Limitations / notes

- Not run: the baselines and Table II, IV (no code); SD-DINO and DIFT (Table III: the DIFT weights
  `stabilityai/stable-diffusion-2-1` now answer 401 without an account, and SD-DINO needs Stable Diffusion weights under a
  licence to accept); the ablations of Table V (the arguments exist in `match()`, but there was no time on the shared GPU).
- Hooking Arm: only the pairs that count for the table and the README pairs were completed (3 seeds each), 22 of the 60 planned cases.
- The seeds of one pair are not independent samples, so the Wilson intervals with 3 seeds are too narrow. With 20 pairs as
  the sample, 10-11 of 20 would not differ significantly from the paper's 65 %.
- The planning limit (60 s) is wall-clock time, so Arm rates can depend on the machine and its load.
- The first start on the GPU (a 10 s test that ended before any GPU work) was made while other work used the card; after
  that the check stopped such starts. Other work sometimes started while a group of ours was running.
- Demo with the final image: PASS on the GPU (3/3 without robot, 3/3 with robot, about 9 min) and PASS on the CPU image (3/3 and 3/3, about 23 min, without videos).
- Asset meshes come from ShapeNet and iGibson through the authors' archive; they are not in the image or this repository.

## Reviewer note (2026-12-25)

- The success rates were counted again from the case logs (the last `success:` line that the authors' scripts print), not from the summary.
  They agree with the table: scooping 17/18 and 39/54, hanging 124/134 and 108/134, hooking FG 31/60; hooking Arm 15 of the 22 cases run.
- The paper's values were compared with the public copy of the paper (arXiv 2411.09627). The criterion is older than the first run and was not changed.
- `--seed` seeds NumPy only in the three scripts, as the log says.
- The result stays **partial**: the hooking rate without tool selection is below the paper, and the tool selection is our own rule. The
  80 % limit of "Hooking FG, tool selected" was met exactly (12/15), so that pass is weak, and it is far from the paper's 100 %.
- The paper selects the tool with the highest score, and its score is a DINOv2 part plus a weighted curvature part (Sec. III). Our rule
  has only the curvature part. So the two "tool selected" rows test our rule, not the paper's; the difference for the 0.03 cylinder may come from this.

## Test of this branch

Done on 2026-12-25 with the files of this branch, on the CPU image, with 2 CPU cores and 24 GB (the shared GPU was in use). The criterion, the table and
the verdict above (6 of 7, FAIL) stay as they are. The rule of each test below was written before its first run; parts C and D were added after A and B had been seen.

**Demo from a fresh clone:** both images were built from a new clone of this branch (Docker reused the layers of the earlier build where the steps are equal), and the assets
were downloaded again. PASS in 32 min: 3 of 3 without robot and 2 of 3 with robot. The caliper with the arm failed this time with all three candidates (it
succeeded in the two earlier demos and in all three seeds of the table): the grasps and plans are random. The demo asks for at least 2 of 3 with robot.

**A. Tool selection with the full score of the paper** (`docker/tool_scores.py`). `match()` computes the DINOv2 score s_dino of each candidate
(`match_scores`, from `patch_match`) but does not return it; it returns the radii, so s_curv can be computed; the sum and the weight lambda are
nowhere in the code, and the paper gives no value. s_curv is 0 for a perfect match, so we used s_dino - L * s_curv with the first candidate of each tool,
and list the choice for every L from 0 to infinity. One match per tool serves the five cylinders. "Earlier results" are the 3 seeds of the table above.

| Released code: L | tools for 0.015, 0.02, 0.025, 0.03, 0.035 | FG, same run | FG, earlier results | Arm, earlier results |
| --- | --- | --- | --- | --- |
| 0 to 1.09 | hanger, hanger, hanger, hanger, hanger | 3/5 | 9/15 | 4/6 |
| 1.09 to 1.45 | hanger, hanger, hanger, hanger, watch | 4/5 | 11/15 | 7/9 |
| 1.45 to 13.7 | hanger, hanger, hanger, watch, watch | 3/5 | 9/15 | 7/12 |
| 13.7 to 95.5 | hanger, hanger, caliper, watch, watch | 3/5 | 9/15 | 8/12 |
| above 95.5 | hanger, caliper, caliper, watch, watch | 3/5 | 9/15 | 7/10 |

With the best of the 3 candidates instead of the first, the earlier FG results give 9 to 12 of 15. So with the scores of the released code no weight gives the
100 % of the paper. (Arm: only pairs that had been run; the others are missing, not failed.)

**B. Mirrored images.** The paper matches 24 images (12 rotations and their mirror images). The scripts have this as `--use_e2 1`; the default, and so our
replication, uses 12. Hooking FG over the 20 pairs, one match per tool: 11/20 with `--use_e2 1`, 10/20 with the default. The earlier seeds gave 11, 10 and 10,
so this option does not explain the gap to 65 % (one run only).

**C, D. Normalisation in `patch_match`.** The s_dino of the hanger was 1.30, which a mean of cosine similarities cannot be. In `image_features/match.py`,
lines 57 and 67, `F.normalize(..., dim=1)` gets tensors of shape (C, 13, 13) and (C, 60, 60), so it normalises along the image rows and not along the
feature channels (checked by printing the shapes; with random features, an image matched with itself gets the score 9.0 instead of 1). The best point can therefore differ, and the scores of
two tools are not on the same scale. With `dim=0` (changed in memory only, `--channels 1`), three runs with new matches:

| Normalised along the channels | run 0 | run 1 | run 2 |
| --- | --- | --- | --- |
| Hooking FG without tool selection | 11/20 | 12/20 | 12/20 |
| Range of L where all five chosen pairs succeed in the same run (first candidate) | above 0.88 | above 0.30 | 0.52 to 1.43 |
| Same, best of 3 candidates | none (4/5 at most) | none (4/5 at most) | above 1.56 |

- For L from 0.88 to 1.43, L = 1 among them, the first-candidate rule chooses pairs that succeed in 15 of 15 cases, as in the paper (100 %). This range was
  found after the runs, and the 15 cases come from 3 matches per tool, so it is a hint and not a confirmation. With the earlier results (released
  normalisation) the same pairs give 12/15.
- Without tool selection the sum is 35/60 = 58.3 % (released code: 31/60 = 51.7 %, paper 65.0 %). This difference alone is not significant.
  The clearest change is the watch with the 0.03 cylinder: 3 of 3, against 0 of 3 before (and 0 of 2 in A and B).
- Not tested: scooping and hanging with this change (they agree with the paper without it), and hooking with the arm.

**Remarks on the code, checked again**
- Seeds: besides the point sampling of Open3D, `torch.pca_lowrank` (the feature PCA) is also random and not seeded. With `o3d.utility.random.seed(0)` and
  `torch.manual_seed(0)`, two processes gave the same tool position and the same PCA; without them they differ (0.1 to 0.6 mm for the position).
- `hooking.py` line 226: confirmed (`plan()` with `None` stops with the `TypeError`). A check at the start of `plan()` that returns a failure solves it (tested in memory).
  In our run the case would still count as a failure: it happened at the third and last candidate.
- `scooping.py` and the window: withdrawn. The README command has `--save_video 1`, and without it a window is a sensible default on a computer with a display.
- README folder names: confirmed (`utils/sapien_utils.py` opens `assets/custom_obj` and `assets/spoons`, as in the archive; `hanging.py` writes to `video/`).

New in this branch, compared with the image of the replication: `docker/tool_scores.py` and one comment line in the `Dockerfile`.
