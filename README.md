# PedRecNet
This repository contains the code for the PedRecNet (Paper: https://arxiv.org/pdf/2204.11548.pdf) as well as EHPI3D. It is the successor of our EHPI2D work (https://github.com/noboevbo/ehpi_action_recognition). The PedRecNet is a multi-purpose network that provides the following functions:

- Human BB Detection (via RT-DETRv2).
- Human Tracking
- 2D Human Pose Estimation
- 3D Human Pose Estimation
- Human Body Orientation (currently only Phi) Estimation
- Human Head Orientation (currently only Phi) Estimation
- "Pedestrian recognizes the camera" estimation
- Human Action Recognition (ST-GCN on EHPI skeleton sequences)

Note: This work is currently unpublished. It is part of my PhD dissertation and we are currently in the process to prepare (a? maybe more) paper. Note also, that, for now, I am no longer active in research, thus this code is provided as is.

[![PedRecNet: Demo01 - Pedestrian crossing the street + Hitchhike](https://img.youtube.com/vi/IPeJK1Bk5qY/0.jpg)](https://www.youtube.com/watch?v=IPeJK1Bk5qY)

[![PedRecNet Demo 02: Multiple Pedestrians](https://img.youtube.com/vi/xUcTKKGHfEs/0.jpg)](https://www.youtube.com/watch?v=xUcTKKGHfEs)

# PedRec v2 (branch `v2`)
`v2` is the reworked network and pipeline (one configuration, no switches for the old components). `main` keeps the
published v1.

| Part | v1 (`main`) | v2 |
| --- | --- | --- |
| Detector | YoloV4 608 x 320 + NMS (33.8 GMACs) | RT-DETRv2 R18, NMS free, aspect preserving 640 x 352 for 16:9 (~28 GMACs) |
| PedRecNet backbone & pose | ResNet-50 + three deconvolutions (6.28 GMACs / crop), 64 x 48 heatmaps | HGNetV2-B3 + stride-8 FPN neck + SimCC-2D (384 x 512) / SimCC-3D (256³) 1D classifier heads + GAU + CLIFF bbox perspective FiLM + bone/symmetry loss (2.42 GMACs / crop, 13.9M params) |
| Orientation | regression of theta / phi | biternion (cos, sin) with normalized chord-distance loss + CLIFF bbox perspective + stride-4 head RoI |
| Joint confidence | FC head | 5-axis 1D SimCC logit statistics + local neck features + cross-joint context + BCE with logits |
| Coordinates | original affine transform | UDP (unbiased data processing) |
| Multi task loss | learned sigmas | Kendall log variances, clamped |
| Training augmentation | flip, scale, rotation | + half body, color jitter, random erasing; optional dataset balancing |
| 3D pose over time | 2 frame mean | causal temporal lifter per track (27 frames, 0.7M parameters) |
| Tracking | optical flow + pose merging | ByteTrack + One Euro filter (3D poses and orientations) |
| Action recognition | ResNet-50 on the EHPI image (167 MMACs) | ST-GCN on the same EHPI input (116 MMACs, 0.2M parameters) |

Pipeline timings on the CPU (4 threads, random weights, 1920 x 1080, 6 persons, median ms per frame, `mise run bench
--random-weights --cpu`; on the GPU run `mise run bench --fast` on both branches):

| Stage | v1 | v2 |
| --- | --- | --- |
| detection | 509 | 362 |
| pose (6 persons) | 544 | 249 |
| 3D lifting | - | 5 |
| action recognition | 51 | 30 |
| total | 1129 | 648 |

The data formats are the same (dataframes, heatmaps, EHPI images), so all datasets are used unchanged. The v1 weights
do not fit v2; v2 is trained with this code (backbone from ImageNet):

```bash
mise run download:models   # RT-DETR detector + ImageNet weights of the backbone (Hugging Face cache)
mise run train:all         # PedRecNet stages -> demo weights -> 3D lifter -> action recognition
```

# Citation
Please cite the following paper if this code is helpful in your research.

```bash
D. Burgermeister and C. Curio, “PedRecNet: Multi-task deep neural network for full 3D human pose and orientation estimation,” in 2022 IEEE Intelligent 
Vehicles Symposium (IV), 2022.
```

# Quick start
The repository uses [mise](https://mise.jdx.dev) as task runner and environment manager. All entry points (demo, training,
evaluation, tools) are available as `mise` tasks (`mise tasks` lists them) and as plain Python scripts with `--help`.

```bash
mise install                 # pinned Python 3.14 + uv
mise run setup               # .venv with PyTorch 2.14 (CUDA 13.0), PyQt6, ...; see below for other CUDA versions
mise run gpu:info            # check that PyTorch sees the GPU
mise run download:models     # RT-DETR detector + backbone ImageNet weights (Hugging Face cache)
mise run download:datasets   # dataset overview, e.g. download:datasets:pedrec / :coco (see Datasets)
mise run data:check           # what is downloaded / converted / missing, next steps (run before training)
mise run train:all           # train the v2 weights (see above), then:
mise run demo --video my_video.mp4
mise run test                # unit tests (no data / GPU needed)
mise run clean               # free disk space when idle (.venv + build/uv/Torch/HF caches + overlay-safe Nix GC + fstrim; --dry-run, --local-only)
```

### GPU / CUDA
The code runs on current consumer GPUs incl. the RTX 50xx (Blackwell, e.g. RTX 5070 / 5080, compute capability 12.0):

| Task | PyTorch wheels | NVIDIA driver |
| --- | --- | --- |
| `mise run setup` | PyPI (Linux): CUDA 13.0, sm_75 - sm_120 | >= 580 |
| `mise run setup:cu128` | CUDA 12.8 (also the GPU build for Windows) | >= 570 |
| `mise run setup:cpu` | CPU only | - |

Training uses bf16 mixed precision by default (`--amp`), the default batch size of 48 fits into 12 GB; with less memory
use e.g. `--batch-size 24 --accumulate 2` (same effective batch size).

Data (datasets, models, demo videos) live below the data root, `./data` by default. Change it via the
`PEDREC_DATA_DIR` environment variable, e.g. in a git-ignored `mise.local.toml`:

```toml
[env]
PEDREC_DATA_DIR = "/mnt/storage/pedrec_data"
```

## Dev VM (`dev-sandbox`)
`sandbox.toml` defines an isolated MicroVM via `dev-sandbox` (`profiles = ["python", "ml", "desktop"]`) with `mise`, `uv`,
Mesa / Xvfb (`DISPLAY=:99` or `ssh -X`) for the Qt demo, and the system libraries needed by the Python wheels. The project is
mounted at `/workspace`, while `.venv` lives on the VM's persistent disk (separate from the host's `.venv`).
`$PEDREC_CONTI01_DIR` (default `/mnt/DataNVME/datasets/Conti01`, also read from `.env`) is optionally shared read-only at
`/mnt/conti01` and picked up automatically when present.

```bash
sandbox up                   # build/start the VM (CPU only), or `sandbox open` for Zed / VS Code
sandbox ssh                  # shell in /workspace
mise install && mise run setup:cpu && mise run test
```

Training and GPU tests run on the host (`mise run ...` in the same checkout); the VM has no GPU access unless you enable
the `nvidia` profile with VFIO PCI passthrough.

## Manual installation (without mise)
- Python 3.12 or newer (3.14 tested), venv suggested
- `pip install -r requirements.txt` (`requirements-dev.txt` for the tests)
- Run the scripts from the repository root, e.g. `python pedrec/demo.py --help`

## Compatibility with the original data and weights
All datasets / dataframes work unchanged. The dataframes were pickled with pandas 1.3 / numpy 1.21; they are read through
`pedrec.utils.pandas_helper.read_pedrec_df`, which converts numeric categorical columns that current pandas can not
sum (tested with fixtures written by the original versions, `tests/data`). Optionally rewrite them once with the
current versions: `mise run tools:convert-dfs data/datasets/ROMb/rt_rom_01b.pkl ...` (keeps a `.bak` copy).

## Required Data
### Pretrained models
`mise run download:models` fetches the RT-DETRv2 detector (Apache 2.0, `PekingU/rtdetr_v2_r18vd`, `--rtdetr-model`
selects another size or a local copy) and the ImageNet weights of the PedRecNet backbone (timm `hgnetv2_b3`) into the
Hugging Face cache. The v2 weights are trained with this code (`mise run train:all`) and expected in

- *data/models/pedrec/experiment_pedrec_v2_p2d3d_c_o_0_net.pth* (PedRecNet, `mise run tools:extract-net --stage p2d3d_c_o`)
- *data/models/pedrec/pedrec_v2_lifter.pth* (temporal 3D lifter)
- *data/models/ehpi3d/ehpi_stgcn_sim_c01_actionrec_gt_pred_64frames.pth* (action recognition)

### Datasets
All datasets are expected below `$PEDREC_DATA_DIR/datasets` (default *data/datasets*). `mise run download:datasets`
prints an overview, the downloads are resumable and skip existing files. `mise run data:check` shows what is downloaded,
converted and missing (incl. sampled images at the dataframe rows the training reads), whether `train:pedrec` /
`train:lifter` / `train:all` can run, the commands for the next steps and the recommended additional datasets. Licenses: all datasets are restricted to
non-commercial research (COCO annotations: CC BY 4.0), check them before use.

| Dataset | Content | Used for | Get it |
|---|---|---|---|
| COCO 2017 | 2D, in the wild | PedRecNet 2D / confidence | `mise run download:datasets:coco` |
| MEBOW | COCO body orientations | PedRecNet orientation | by e-mail, see `mise run download:datasets:info mebow` |
| Human3.6m | 3D studio (50 fps) | PedRecNet 3D, lifter | registration (`info h36m`), then `download:datasets:pedrec` (dataframes) + `data:h36m:images` |
| SIM-ROM (ROMb), SIM-Circle (RT3DValidate) | simulated pedestrians, range of motion, orientations | PedRecNet 3D / orientation, lifter | `mise run download:datasets:pedrec` |
| SIM-C01 | simulated pedestrian actions (dataframes only) | action recognition, lifter | `mise run download:datasets:pedrec` (optional disk cleanup on full image set: `mise run data:cleanup:sim-c01 [--apply]`) |
| TUD multiview pedestrians | orientation benchmark | evaluation | `mise run download:datasets:info tud` |
| **MPI-INF-3DHP** (new) | 3D, 8 actors, green screen + outdoor test set, 14 cameras | PedRecNet 3D (images), lifter | `mise run download:datasets:3dhp --accept-license`, `mise run data:convert:3dhp` |
| **Fit3D** (new) | fitness exercises with large range of motion, 4 cameras; also HumanSC3D / CHI3D | PedRecNet 3D (images), lifter | registration (`info fit3d`), `mise run data:convert:fit3d` |
| **AIST++** (new) | dance (jumps, spins, floor moves), 9 views, 10M frames | PedRecNet 3D (images), lifter | `mise run download:datasets:aistpp --accept-terms [--views c01 c05 --max-sequences 300]` (annotations 0.9 GB, videos: size printed before the download, a few hundred GB for all views; `--annotations-only` for the lifter only), `mise run data:convert:aistpp` |
| **AMASS** (new) | 40+ hours of mocap as SMPL-H, incl. **PosePrior** (formerly MPI_Limits: joint limits / range of motion) | lifter only (no images) | registration (`info amass`), `mise run data:convert:amass` |
| **3DPW** (new) | real outdoor 3D (moving phone camera + IMU, 60 sequences, ~33k frames, ~4.9 GB) | **outdoor 3D eval** (`eval:3dpw`, keep test split out of training) | `mise run download:datasets:3dpw --accept-license`, `mise run data:convert:3dpw` |
| **MuPoTS-3D** (new) | real outdoor multi-person 3D with occlusions (20 sequences, ~8k frames, ~5.6 GB) | **outdoor 3D eval** (`eval:mupots`) | `mise run download:datasets:mupots --accept-license`, `mise run data:convert:mupots` |
| **BEDLAM v1 MP4** (new) | photorealistic synthetic multi-person 3D (SMPL-X, ~20 GB MP4 instead of 2.44 TB PNGs) | PedRecNet 3D (images), lifter | accept license on HF + `hf auth login`, `mise run download:datasets:bedlam --accept-license`, `mise run data:convert:bedlam` |
| **COCO 3D Pseudo-GT** (new) | 2D-GT-verified NLF-L 3D labels on COCO train2017 (0 GB new images, ~150-250 MB) | PedRecNet in-the-wild 3D (`--no-coco-pseudo3d` disables) | `mise run data:coco:pseudo3d --download-teacher` |

The converters (`pedrec/tools/datasets/convert_*.py`) write PedRec dataframes (`<name>_{train,val}_pedrec.pkl`,
images `img_<frame>.jpg`, same columns as the H36M / SIM dataframes: 26 joints 2D + 3D in mm relative to the hip,
`supported` = 0 for joints the dataset does not have) and sequence dataframes for the lifter
(`<name>_{train,val}_seq.pkl`). The conversion decodes the videos in parallel (`--workers`, default: CPUs, max 8)
with a progress bar and can be interrupted and restarted (extracted images are kept). MPI-INF-3DHP images are
downscaled from 2048x2048 to 1024x1024 (`--max-image-size`, 0 = original size; the crops of PedRecNet are 192x256
anyway). Expect hours for the full MPI-INF-3DHP / AIST++ conversion (all frames of all videos have to be decoded). As soon as they exist, `train:pedrec` uses them for training and validation
(disable with `--no-extra-3d`, sampled with the stage dataset weights, see below)
and `train:lifter` adds the sequences. The new datasets have no orientation labels (orientation loss masked).

Recommendations: for real-life outdoor 3D quality, start with **3DPW** (~8.8 GB) as an outdoor benchmark (`eval:3dpw`),
generate **COCO 3D Pseudo-GT** (`data:coco:pseudo3d --download-teacher`, 0 GB new images) and add **BEDLAM v1 MP4**
(~20 GB). **AMASS** (at least PosePrior + CMU) gives the temporal lifter a far larger pose / motion variety than
H36M + SIM; Fit3D, AIST++ and MPI-INF-3DHP further broaden extreme poses and camera views. **EMDB** (`info emdb`) is
another outdoor real-video option.

The expected layout below the data root (see `pedrec/training/experiments/experiment_path_helper.py`, every path can be
overridden there or via the script options):

```
data/
  datasets/COCO, Human3.6m/{train,val}, ROMb, RT3DValidate, cvpr10_multiview_pedestrians, Conti01,
           MPI-INF-3DHP, Fit3D, AIST++, AMASS (optional)
  models/pedrec, models/pedrec/single_results (training checkpoints), models/ehpi3d, models/body_models/smplh (AMASS)
  demo/
```

### Demo files
- [Some C01 real examples](https://dennisnotes.com/files/pedrec/demo/05070850_9672.m4v) - `mise run download:demo` or place it in *data/demo/*.
- [Pedestrians crossing a street](https://www.pexels.com/de-de/video/855565/) - place it as *data/demo/multi_person_crossing_street.mp4* (the default demo input).

## Installation tips
Currently I would recommend to use a PIP environment instead of Anaconda. I tried the (recommended) Anaconda environment for PyTorch various times, but the performance is hugely inferior to the PIP environment on my system(s). Using Anaconda I get about 9FPS on videos with a single human compared to 25FPS on my PIP environment. One thing I noticed is that the performance difference shrinks the more people are in a video, thus with 7+ people the performance of the Anaconda and the PIP environment are almost equal. If someone has an idea what the problem could be, please notify me. Things tested:

- CUDA / CUDNN are working enabled and recognized by PyTorch on both environments
- Pillow-SIMD installed
- Usage of opencv-contrib-python-headless instead of the Conda version.

# Demo / Run
`pedrec/demo.py` runs the pipeline (RT-DETR -> PedRecNet -> ByteTrack + One Euro filter -> ST-GCN) on videos, image
directories, single images or a webcam, with the Qt GUI or headless. Every stage can be switched off, so the parts of
the network can be run on their own.

| Task | What it does |
| --- | --- |
| `mise run demo` | Qt GUI on the default demo video (`--video`, `--images`, `--image`, `--webcam` select the input) |
| `mise run demo:video <file>` / `demo:images <dir>` / `demo:image <file>` / `demo:webcam [id]` | Qt GUI on the given input |
| `mise run demo:fast` | GUI with fp16 autocast + channels_last (Tensor Cores) |
| `mise run demo:headless --video in.mp4 --output out.mp4 --json out.json` | Full pipeline without GUI, writes an annotated video / images and all results as JSON |
| `mise run demo:detector --video in.mp4 --output out.mp4` | RT-DETR detector only |
| `mise run demo:pose --image person.jpg --output out.jpg --json out.json` | PedRecNet only: 2D / 3D pose + orientation on the full frame (no detector, tracking, actions) |
| `mise run demo:detector-pose --video in.mp4 --output out.mp4` | Detector + PedRecNet without tracking / actions |
| `mise run demo:no-action` | GUI without action recognition |
| `mise run bench` | Timings of the networks and of the pipeline per stage (`--fast`, `--video`, `--random-weights`) |

GUI player controls (below the video): play / pause (`Space`), previous / next frame while paused (`Left` /
`Right`, while playing they skip 5 s), replay (`Home`), skip back / forward and a seek bar. Processed frames are cached,
so stepping back, replaying and seeking into the processed part show the same tracked results instantly; after a jump
into an unprocessed part the tracking starts anew. Left of the video a magnifier shows the plain camera image of the
selected person (no overlays) to see what the person is doing; the button in its corner pops it out into an own,
resizable window (closing the window docks it again).

Useful options (see `python pedrec/demo.py --help`):
- stages: `--no-detector`, `--no-pose`, `--no-tracking`, `--no-action`, `--action-list c01|c01_real`
- speed: `--fast` (= `--half --channels-last`), `--compile`, `--prefetch N`, `--cpu`
- `--no-lifter` (per frame 3D poses), `--size WxH`, `--max-frames N`, `--rtdetr-model`, `--pedrec-weights`,
  `--lifter-weights`, `--ehpi3d-weights`
- `--track-recovery-frames N` (default 3; 0 disables): re-estimate poses on Kalman-predicted crops during short
  detector gaps. Recovery requires a previously accepted pose track and sufficient current pose confidence; it does
  not reset the detector's lost-track counter. `--track-min-pose-score` (default 0.4) sets the continuation threshold;
  new pose tracks still require `--human-min-score` (default 0.65).

The pipeline (`pedrec/inference/pipeline.py`, `PedRecPipeline`) can be embedded in your own code. It uploads every
frame once, runs the person crops, normalization and coordinate transformations batched on the GPU and runs PedRecNet
once on detected crops, plus a recovery batch for eligible lost tracks when needed. The batched path is tested against a plain OpenCV implementation
(`tests/test_inference_equivalence.py`).

# Training
`mise run train:all` runs the complete chain; the single steps:

```bash
mise run train:list                       # stage table
mise run train:pedrec:chain               # p2d_c -> p2d3d_c_o; skips completed stages, resumes interrupted ones
mise run tools:extract-net --stage p2d3d_c_o  # export final PedRecNet weights for the demo
mise run train:lifter:data                # current 2D/3D predictions on all available lifter image datasets
mise run train:lifter                     # temporal 3D lifter
mise run train:ehpi3d:data                # SIM-C01 results with the lifted 3D poses
mise run train:ehpi3d                     # action recognition (ST-GCN)
```

## PedRecNet
To train only one stage, use `mise run train:pedrec:2d` or `mise run train:pedrec:full` (requires the 2D checkpoint).
`mise run train:pedrec:chain p2d3d_c_o --fresh` archives the previous stage outputs and retrains both stages.

Two stages (`pedrec/training/experiments/pedrec_stages.py`): `p2d_c` trains the neck and the 2D / confidence heads on
COCO, Human3.6m and SIM starting from the ImageNet backbone, `p2d3d_c_o` adds the 3D pose and the orientations (COCO
with the MEBOW labels). Each stage trains two rounds (frozen backbone, then the full network), writes
`experiment_pedrec_v2_<stage>_0_01.pth` / `experiment_pedrec_v2_<stage>_0.pth` (EMA weights), the best epoch
`experiment_pedrec_v2_<stage>_0_best.pth` and a markdown protocol into *data/models/pedrec/single_results/*. The epochs
per round are stage defaults (`--epochs-round-1/2` override them). Both stages use a fixed lr (`p2d_c`: 1e-2, round 2 backbone
1e-3 / heads 5e-3; `p2d3d_c_o`: v1 level, 1e-3 with frozen backbone, then backbone 1e-4 / heads 2e-4); the LR range
test proposed values 100x apart between runs. `--lr` sets another lr, `--lr-finder` runs the LR range test (plot next
to the checkpoint). Every stage starts with equal multi task loss weights (Kendall uncertainty
weighting, the learned log variances are logged every epoch).

Dataset balancing: every stage samples the training datasets with fixed relative probabilities per dataset group
(`DATASET_WEIGHTS_2D` / `DATASET_WEIGHTS_3D` in `pedrec_stages.py`), independent of their sizes, so adding a large
dataset does not shift the mix:

| Stage | COCO | SIM | H36M | MPI-INF-3DHP | Fit3D | AIST++ |
| --- | --- | --- | --- | --- | --- | --- |
| `p2d_c` | 40 % | 25 % | 15 % | 10 % | 5 % | 5 % |
| `p2d3d_c_o` | 25 % | 30 % | 20 % | 10 % | 10 % | 5 % |

At least 70 % real images (synthetic SIM: precise 3D labels and head orientations, but a domain gap), COCO for 2D in
the wild, Human3.6m limited because of its 5 subjects in one studio. Missing datasets are ignored and the other shares
renormalized; the protocol lists the used shares. `--dataset-weights sim=0.4,h36m=0.1` overrides single groups,
`--dataset-weights size` samples proportional to the dataset sizes.

Joint conventions: the datasets place some joints differently (hips of Human3.6m / MPI-INF-3DHP / Fit3D ~10 cm higher
and ~5 cm wider than in SIM, narrower shoulders, lower head top, AIST++ neck derived from the shoulders). PedRecNet
predicts one canonical skeleton in the SIM convention (as SIM-C01 for the lifter / action recognition); during
training a per dataset adapter (`pedrec/networks/net_pedrec/pedrec_convention_adapter.py`) maps the prediction to the
dataset convention before the pose losses, as offsets built from bone vectors of the neighbouring joints (they rotate
and scale with the body). Knees, ankles, elbows and wrists stay fixed, so it cannot learn body proportions. Validation
compares in the dataset convention; the learned offsets are logged every epoch, together with the mean signed 3D error
per set ("SIM 3D bias": the canonical skeleton should stay within ~1 cm of the SIM convention; a weak pull of the
adapter towards the identity, `convention_adapter_reg`, keeps it there). The adapter is part of the loss head
only (no effect on inference or the extracted network); `--no-convention-adapter` trains every dataset on the
canonical skeleton.

SIM validation: 4 of the 15 SIM avatars (`SIM_VAL_HOLDOUT_SUBJECTS` in `pedrec/configs/dataset_configs.py`, none of
them in the ROM set) are held out of the training and form the SIM validation set (rt_validate_3d.pkl, ~2.6k frames).
Until 10/2026 the complete rt_validate_3d.pkl was trained and validated, so older SIM validation results (also v1) are
training set results and not comparable.

Training stability options (PedRecNet and action recognition):

| Option | Default | Effect |
| --- | --- | --- |
| `--amp auto/bf16/fp16/off` | auto (bf16 on RTX 30xx-50xx) | mixed precision; loss heads always in fp32, `off` = original fp32 training |
| `--grad-clip-rel F` | 5 (PedRecNet only) | clip the global gradient norm at F x its running mean (only spikes) |
| `--grad-clip N` | 0 = off (action recognition 10) | absolute gradient norm limit (the norm scales with the MTL weights, a fixed limit ends up clipping every step) |
| `--accumulate N` | 1 | gradient accumulation for GPUs with less memory |
| `--ema-decay D` | 0.9998 (action recognition 0.999) | exponential moving average of the weights, used for validation and the checkpoints |
| `--resume` | - | continue an interrupted stage from `experiment_pedrec_v2_<stage>_<cycle>_state.pth` (written every epoch) |

Steps with a non-finite loss or gradient are skipped (the run stops after 50 in a row). The best epoch is selected by
the mean relative improvement of all validation metrics (PCK, MPJPE, joint accuracy, orientation errors) compared to
the first epoch. A warning is logged if more than half of the optimizer steps are clipped.

## Temporal 3D lifter
Run `mise run train:lifter:data` after training PedRecNet. It generates canonical 2D/3D predictions from the current
final `p2d3d_c_o` checkpoint on available images of **Human3.6m, SIM-ROM, SIM-C01, MPI-INF-3DHP, Fit3D and
AIST++**, for their available train/val splits. It uses the annotated person boxes, without detector/tracker or
training augmentation. Sequence frames without extracted images are skipped. AMASS has no RGB images and remains
a source of GT-based inputs. Dataframes without valid annotations are not useful validation sets.

```bash
mise run train:lifter:data                       # regenerate all available image datasets, train + val
mise run train:lifter:data --datasets h36m fit3d  # regenerate only selected datasets
mise run train:lifter --prediction-ratio 0.5 --clean-gt-ratio 0.1
```

The result writer stores explicit positional row IDs for alignment to the full sequence dataframes. Additional
datasets use sparse `<sequence-name>_predictions.pkl` files; SIM-C01 keeps the dense `*_allframes.pkl` filenames
needed by EHPI3D. A JSON sidecar records the pose-weight hash and sequence-file signature. Training rejects these
new result files if the pose weights or source dataframe changed; regenerate the affected predictions. Older
result files without a sidecar are accepted with a provenance warning.

`pedrec/training/train_lifter.py` consumes the prepared dataframes, without reading images. The default global
input mixture is **50% real predictions, 40% noisy GT, 10% unchanged GT**, configurable with `--prediction-ratio`
and `--clean-gt-ratio`. Datasets are sampled uniformly within each input source; large AMASS/AIST++ sets therefore
do not dilute the configured prediction share. Only targets with actual predictions are eligible for the
prediction source. With no predictions, generate them first or explicitly select `--prediction-ratio 0`.
`--gt-result-ratio` remains an alias for `1 - prediction_ratio`; the clean-GT share must fit within the GT share.
`--samples-per-epoch` can limit the training budget (default: sum of available GT targets).

**Joint conventions:** prediction inputs and runtime outputs remain canonical. For their training loss and
validation, the lifter output is mapped to the dataset's GT convention using the frozen adapter from the matching
PedRecNet MTL checkpoint (`--pose-weights`, default final `p2d3d_c_o`). The adapter is not retrained or exported into
the lifter. Clean/noisy GT inputs stay in their native convention and use a direct identity/denoising loss against
that same GT; no inverse of the learned adapter is used.

Each epoch labels validation inputs as `[pred]` (only real predictions) or `[GT+noise]` (synthetic inputs), and
logs the actual training input counts. Empty validation sets are skipped instead of reporting `0 -> 0 mm`.
The best checkpoint minimizes the mean lifted/input error ratio across real-prediction validation sets; if none
exist, it uses the synthetic-noise sets with an explicit warning. The model state dict remains compatible with the
demo; `<lifter.pth>.json` records the selected epoch, mixture, matching pose-weight hash and validation results.
After retraining the lifter, rerun `train:ehpi3d:data` before training EHPI3D.

## Action recognition (ST-GCN on EHPI sequences)
```bash
mise run train:ehpi3d:list                     # variants (gt / pred / mixed skeletons x 30 fps / 15 fps / 64 frames)
mise run train:ehpi3d --variant gt_pred_64frames
mise run train:ehpi3d --lr 1e-3                # skip the optional LR search with an explicit OneCycle max LR
```

Without `--lr`, EHPI3D runs a learning-rate range test. If the test cannot recommend a rate (for example, loss
still decreases at the end of its range), training logs a warning and uses `1e-3` as a conservative starting
maximum LR. The endpoint of the search is not used as a recommendation. The search restores the original model
weights before training; inspect the saved plot or set `--lr` explicitly to tune the rate.

The training uses the SIM-C01 skeleton dataframes and the PedRecNet results on them with the lifted 3D poses
(`*_allframes_lifted.pkl`, `mise run train:ehpi3d:data`), i.e. the same 3D poses the pipeline produces at runtime.
`mise run tools:ehpi-videos` creates the skeleton dataframe of the real EHPI videos with the full pipeline.

# Evaluation
| Task | What it does |
| --- | --- |
| `mise run eval:pedrec --weights <ckpt>` | 2D / 3D pose, joint confidence and orientation metrics on COCO, SIM and Human3.6m (training validation code) |
| `mise run eval:h36m --weights <net.pth>` | Per-action MPJPE on Human3.6m |
| `mise run eval:3dpw --weights <net.pth>` | Outdoor 3D MPJPE / PA-MPJPE / 3D-PCK@150mm on 3DPW (default: test split) |
| `mise run eval:mupots --weights <net.pth>` | Outdoor multi-person 3D-PCK@150mm / MPJPE / PA-MPJPE on MuPoTS-3D |
| `mise run eval:coco-orientation --weights <net.pth>` | Body orientation accuracy on COCO (MEBOW) |
| `mise run eval:tud-orientation --weights <net.pth>` | Body orientation accuracy on TUD |
| `mise run eval:ehpi3d --variants gt_pred_64frames` | Action recognition metrics on SIM-C01 |
| `mise run results:coco` / `results:h36m` / `results:sim-c01` | Write PedRecNet result dataframes (`--experiments <stages>`) |
| `mise run export:coco` / `export:h36m` / `export:sim-c01` | Markdown / LaTeX result tables from the result dataframes (as used in `doc/diss_eval`) |
| `mise run results:collect add <protocol.md> --run ... --model ... --stage ...` / `compare --metrics ...` | Comparison values of the trainings (v1, v2 runs) in `doc/experiments/results.csv`, see `doc/experiments/README.md` |

# Project structure
```
pedrec/demo.py                  demo / inference CLI (GUI + headless)
pedrec/inference/pipeline.py    PedRecPipeline: detector -> pose -> tracking -> 3D lifting -> actions
pedrec/inference/gpu_ops.py     batched device side crops, resize, coordinate transforms
pedrec/tracking/                ByteTrack style tracker, One Euro filter
pedrec/training/train_pedrec.py PedRecNet training (stages: pedrec/training/experiments/pedrec_stages.py)
pedrec/training/train_lifter.py temporal 3D lifter training
pedrec/training/train_ehpi3d.py action recognition training (variants: pedrec/training/experiments/ehpi3d_variants.py)
pedrec/evaluations/             validation / evaluation scripts
pedrec/tools/                   dataset generators, result writers, weight tools
pedrec/networks/                PedRecNet, temporal 3D lifter, ST-GCN, RT-DETR wrapper
pedrec/datasets/, pedrec/configs/, pedrec/utils/, pedrec/tracking/, pedrec/ui/, pedrec/visualizers/
doc/                            experiment protocols, evaluation results, architecture review
tests/                          unit tests (mise run test)
```

# Generate own training data
Check out the panda dataframes (e.g. the rt_conti_01_train_FIN.pkl from SIM-C01 dataset, or the pkls from the H36M dataset). If you provide a dataset of the same structure you can just use the pedrec dataset class.
You can find some scripts I used to generate the dataframes in `pedrec/tools/datasets/`, but I have not tested them in a while.
The same applies for EHPI3D action recognition data: Check out the dataframes from the rt_conti_01_train_FIN.pkl file! You might want to checkout the notebook *dataset_rtsim_conti01_ehpi* as well. The PedRecNet result dataframes for SIM-C01 can be regenerated with `mise run train:lifter:data`. You can find the result files of v1 (e.g. the C01F_train_pred_df_experiment_pedrec_p2d3d_c_o_h36m_sim_mebow_0_allframes.pkl) at https://dennisnotes.com/files/pedrec/result_dfs/filename; v2 writes its own (`experiment_pedrec_v2_p2d3d_c_o_0`).

# Notebooks
I've just pasted a few of my notebooks in the notebooks folder. They are not cleaned up and may contain absolute paths etc. but maybe they help the one or other to understand some concepts / validation results.

# Appendix
Note: probably outdated information! Need to recheck this part.

## Numpy "Datatypes"
note: not really datatypes, those types are stored in numpy arrays due to performance considerations.
There are helper methods providing more userfriendly access to those values (e.g. joint_helper(_3d), bb_helper).
Those datatypes are the ones used internally in the PedRecNet application, there might be differences in types used in e.g. datasets etc.

| "Datatype" name | Shape |
| -------------------------- |----------- |
| bb_2d | center_x, center_y, width, height, confidence, class_idx |
| joint_2d | x, y, confidence | 
| joint_3d | x, y, z, confidence | 

## Expected shapes of PedRecNet HDF5 dataset files
note: n = dataset length

| dataset name               | Shape      | DType   | Description |
| -------------------------- |----------- | ------- | ----------  |
| img_paths                  | (n)        | str     |img path, relative to the dataset root |
| joints2d                   | (n,17,4)   | float32 |17 = joints, 4 = x, y, confidence, visibility (coordinates in pixels, starting from top left of the image) |
| skeleton_3d_hip_normalized | (n,17,5)   | float32 | 17 = joints, 5 = x, y, z, confidence, visibility (coordinates in mm) |
| env_position               | (n,3)      | float32 | 3 = x, y, z (mm) |
| body_orientation           | (n,4)      | float32 | 4 = theta, phi, confidence, visibility |
| head_orientation           | (n,4)      | float32 | 4 = theta, phi, confidence, visibility |
| bbs                        | (n,6)      | float32 | 5 = center_x, center_y, width, height, confidence, class_idx |
| scene_idx_range            | (n,2)      | uint32  | 2 = scene_idx_start, scene_idx_stop the index range in the hdf5 file containing data from the same scene |
| actions                    | (n)        | uint32  | List = dynamic sized list of action ids, e.g. [[1, 2], [3, 4, 5]] |
| movements                  | (n)        | uint32  | ids, see constants for ID <-> NAME mapping |
| movement_speeds            | (n)        | uint32  | ids, see constants for ID <-> NAME mapping |
| genders                    | (n)        | uint32  | ids, see constants for ID <-> NAME mapping |
| skin_colors                | (n)        | uint32  | ids, see constants for ID <-> NAME mapping |
| sizes                      | (n)        | uint32  | ids, see constants for ID <-> NAME mapping |
| weights                    | (n)        | uint32  | ids, see constants for ID <-> NAME mapping |
| ages                       | (n)        | uint32  | ids, see constants for ID <-> NAME mapping |
| frame_nr_locals            | (n)        | uint32  | frame number of the current scene |
| frame_nr_global            | (n)        | uint32  | frame number of the complete record |


## Original dataset notes
Some notes to original datasets.
Important: Those notes do NOT apply to internal PedRec usage, the original datasets are converted to PedRec Datasets before usage, thus those notes can usually be ignored.

### Human3.6M

#### BB Structure
They use a binary mask containing 1s in the bounding box area.
#### Joint Order
- 0 = 'Hips'
- 1 = 'RightUpLeg'
- 2 = 'RightLeg'
- 3 = 'RightFoot'
- 4 = 'RightToeBase'
- 5 = 'Site'  - ????
- 6 = 'LeftUpLeg'
- 7 = 'LeftLeg'
- 8 = 'LeftFoot'
- 9 = 'LeftToeBase'
- 10 = 'Site'  - ????
- 11 = 'Spine'
- 12 = 'Spine1'
- 13 = 'Neck'
- 14 = 'Head'
- 15 = 'Site'
- 16 = 'LShoulder'
- 17 = 'LeftArm'
- 18 = 'LeftForeArm'
- 19 = 'LeftHand'
- 20 = 'LeftHandThumb'
- 21 = 'Site'
- 22 = 'L_Wrist_End'
- 23 = 'Site'
- 24 = 'RightShoulder'
- 25 = 'RightArm'
- 26 = 'RightForeArm'
- 27 = 'RightHand'
- 28 = 'LeftHandThumb'
- 29 = 'Site'
- 30 = 'L_Wrist_End'
- 31 = 'Site'

# Attributions
- RT-DETRv2 object detection: https://github.com/lyuwenyu/RT-DETR (weights via Hugging Face transformers)
- ST-GCN: Yan et al., AAAI 2018; adaptive graph as in 2s-AGCN, Shi et al., CVPR 2019
- Pose-resnet as base network: https://github.com/microsoft/human-pose-estimation.pytorch

## Icons
- Skeleton by Wolf Böse from the Noun Project
- Head by Naveen from the Noun Project
- body by Makarenko Andrey from the Noun Project
- Eye by Simon Sim from the Noun Project
- jogging by Adrien Coquet from the Noun Project
- Walk by Adrien Coquet from the Noun Project
- stand by Gan Khoon Lay from the Noun Project
- sit by Adrien Coquet from the Noun Project

# Contact
- Dennis Burgermeister, Cognitive Systems Research Group, Reutlingen University (no longer active)
- Cristóbal Curio, Cognitive Systems Research Group, Reutlingen University

# Acknowledgment
This project was funded by the Continental AG.
