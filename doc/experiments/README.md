# PedRecNet experiments: comparison values

All validation results of PedRecNet v1 / v2 that are compared against each other, in
[results.csv](results.csv) (one value per row). The tables below summarize them; the CSV is the source.

## Files

| File | Content |
| --- | --- |
| [results.csv](results.csv) | `run, model, stage, checkpoint, dataset, metric, value, note` |
| [../../pedrec/tools/experiments/collect_results.py](../../pedrec/tools/experiments/collect_results.py) | imports training protocols, prints comparison tables |
| [../../notebooks/pelvis_consistency.ipynb](../../notebooks/pelvis_consistency.ipynb) | paired canonical pelvis diagnostics on real validation images, orientation error distributions |
| [v2_assessment_2026-10-31.md](v2_assessment_2026-10-31.md) | v1/v2 architecture assessment, comparability and next controlled experiments |

Columns:

* **run**: `v1-diss` (dissertation) or `v2-<start date of the training>`; several stages belong to one run
* **stage**: training stage (`p2d_c`, `p2d3d_c_o`, v1: `p2d3d_c_o_h36m_sim[_mebow]`)
* **checkpoint**: `R<round>E<epoch>` as in the training log (1-based, `(last)` = last epoch of the protocol), `eval` =
  separate evaluation script (`mise run eval:*`) instead of the validation during training
* **note**: what limits the comparability of this run (read it before comparing)

## Adding results

```bash
# last epoch of a finished stage (or --epochs all / --epochs R2E28,R2E40)
python pedrec/tools/experiments/collect_results.py add data/models/pedrec/single_results/experiment_pedrec_v2_p2d_c_protocol.md \
    --run v2-2026-10-28 --model v2 --stage p2d_c --note "..."
# comparison table
python pedrec/tools/experiments/collect_results.py compare --metrics "COCO PCK@0.05" "H36M MPJPE" --runs v1-diss v2-2026-10-28
```

Rows with the same run / stage / checkpoint / dataset / metric are replaced, so a run in progress (values taken from
the log) is overwritten by its protocol once it is finished.

## Metrics

| Metric | Unit | Meaning |
| --- | --- | --- |
| PCK@0.05 / PCK@0.2 | % | 2D joints within 5 % / 20 % of the person bounding box (GT boxes) |
| MPJPE | mm | mean 3D joint error, root (hip center) relative, all supported joints incl. hand / foot ends |
| PCJP / PCD | fraction | correct relative joint positions / correct relative depth of joint pairs (protocol: MRCJP / MRCD) |
| JointAcc | fraction | joint visibility (confidence) accuracy |
| Body / Head phi deg | ° | mean azimuth error of the orientation (protocols store radians with 2 decimals: ~0.6° resolution) |
| Body / Head sph | - | mean spherical distance of the orientation |
| AP (COCO-eval) | % | COCO keypoint AP (`eval:coco`), the standard 2D measure |
| MPJPE (H36M-eval) | mm | per action mean on the Human3.6m validation subjects (`eval:h36m`), the v1 thesis number |
| Body phi mean deg / Acc22.5 (MEBOW-, TUD-eval) | ° / % | body orientation on COCO-MEBOW / TUD (`eval:coco-orientation`, `eval:tud-orientation`) |

## Comparability

* **SIM validation**: up to `v2-2026-10-23` (and in v1) `rt_validate_3d.pkl` was trained *and* validated, SIM values
  of these runs are training set results. Since `v2-2026-10-28` 4 SIM avatars are held out (`SIM_VAL_HOLDOUT_SUBJECTS`):
  SIM values are only comparable from that run on.
* **Joint conventions**: since `v2-2026-10-28` H36M / MPI-INF-3DHP / Fit3D / AIST++ / COCO are validated in their own
  joint convention (convention adapter), before against the canonical prediction. This mainly affects MPJPE.
* **Fit3D in `v2-2026-10-23`**: left / right legs mirrored in the labels (training and validation).
* **Training validation vs. eval**: the validation during training uses subsampled sets (H36M every 64th frame) and GT
  boxes; `eval` rows come from the evaluation scripts. Compare like with like (v1 H36M: 64.4 mm validation vs. 55.0 mm
  eval for the same network).
* **Canonical vs. adapted 3D (`v2-2026-10-28`)**: the training validation of this run maps the prediction to each
  dataset's convention with the convention adapter. Its root row took 86 % of the hip mean (free, the canonical root
  is the hip mean), so the canonical skeleton drifted ~20 cm from its root on studio images: H36M 74.8 mm adapted vs.
  236.3 mm canonical (`eval:h36m`). The 3D values of this run describe the adapted, not the deployed network. Since the
  fix (root adapts only along the spine) the training also logs the canonical results ("Canonical (no adapter)"). They
  include the real convention differences (SIM convention vs. dataset labels, e.g. H36M 2D PCK@0.05 ~25 canonical vs.
  ~37 adapted after the first p2d_c epoch), only a gap growing during the training indicates a drift.
* **Joints in MPJPE**: the training validation and `eval:h36m` average all 21 joints with H36M labels incl. hand / foot
  ends (v1 too: 64.54 mm in `doc/diss_eval/h36m_results.md`), `export:h36m` reports the standard 17 joints (v1: 54.95 mm).
  `v2-2026-10-28` R2E39 adapted: 74.8 mm (21) / 66.2 mm (17); `v2-2026-11-30` R2E34 canonical: 63.27 mm (21) / 56.07 mm (17).
* **v1 reference network**: `p2d3d_c_o_h36m_sim_mebow` (demo, SIM-C01 results of the lifter / action recognition).

## Summary (state 2026-12-01)

`v2-2026-11-30` (after commits `228d8cd`, `0f4e0b2`, `5f391be`: upgraded neck 256/128, dedicated 3D head 256 with
dilated ResBlock and structural hip-centering, upgraded confidence head, linear chord `BiternionLoss`, 1D adapter root
with `reg=1e-4`, training bugfixes) is finished (`p2d_c` R2E60 = best, `p2d3d_c_o` best = R2E34, last = R2E40).
`v2-2026-10-30` (spine-only adapter root with `reg=1e-6`, `p2d_c` best = R2E59, `p2d3d_c_o` best = R2E37) is also
recorded in [results.csv](results.csv).

In `v2-2026-11-30`, the H36M adapter root offset shrank to `0.014 * neck` (vs. `0.731 * spine_center - 0.184 * neck`
in `v2-2026-10-30`), and Kendall task weights shifted from orientation-heavy (`exp(-s)` 2D/3D/ori/conf = 123/108/146/4.2)
to 3D-focused (136/234/108/9.7).

### 2D (training validation)

| Metric | v1 p2d_c (COCO only) | v1 reference (mebow) | v2-10-28 p2d_c R2E60 | v2-10-28 p2d3d_c_o R2E39 | v2-10-30 p2d_c R2E59 | v2-10-30 p2d3d_c_o R2E37 | v2-11-30 p2d_c R2E60 | v2-11-30 p2d3d_c_o R2E34 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COCO PCK@0.05 | 56.44 | 53.72 | 56.82 | 55.70 | 56.78 | 55.42 | 58.10 | 56.89 |
| COCO PCK@0.2 | 92.68 | 91.88 | 92.90 | 92.46 | 92.90 | 92.54 | 92.97 | 92.44 |
| COCO JointAcc | 0.90 | 0.89 | 0.82 | 0.84 | 0.83 | 0.83 | 0.91 | 0.91 |
| H36M PCK@0.05 | 17.64 | 61.23 | 63.71 | 63.28 | 64.78 | 63.13 | 64.50 | 64.77 |
| H36M PCK@0.2 | 53.17 | 92.66 | 93.64 | 93.60 | 93.63 | 93.55 | 93.92 | 93.85 |
| Fit3D PCK@0.05 | - | - | 54.04 | 55.00 | 56.57 | 56.78 | 59.69 | 56.91 |
| AIST++ PCK@0.05 | - | - | 72.94 | 72.28 | 73.09 | 72.21 | 73.68 | 73.37 |
| SIM PCK@0.05 | (30.15) ² | 97.12 ² | 67.61 | 66.90 | 67.83 | 67.80 | 66.53 | 66.81 |

### 3D and orientation (training validation)

| Metric | v1 reference (mebow) | v1 without MEBOW | v2-10-28 p2d3d_c_o R2E39 | v2-10-30 p2d3d_c_o R2E37 | v2-11-30 p2d3d_c_o R2E34 |
| --- | --- | --- | --- | --- | --- |
| H36M MPJPE mm | 64.37 | 64.50 | 74.78 ³ | 70.53 ³ | 61.58 ³ |
| H36M PCJP / PCD | 0.80 / 0.92 | 0.79 / 0.92 | 0.77 / 0.91 | 0.77 / 0.91 | 0.81 / 0.92 |
| Fit3D MPJPE mm | - | - | 55.38 ³ | 56.31 ³ | 47.22 ³ |
| AIST++ MPJPE mm | - | - | 68.25 ³ | 67.95 ³ | 57.98 ³ |
| SIM MPJPE mm | 15.13 ² | 17.69 ² | 65.73 | 62.84 | 57.74 |
| SIM PCJP / PCD | 0.86 / 0.96 ² | 0.85 / 0.95 ² | 0.70 / 0.88 | 0.68 / 0.88 | 0.77 / 0.91 |
| COCO body phi ° (MEBOW) | 10.3 | 16.0 | 9.2 | 9.2 | 9.2 |
| SIM body / head phi ° | 2.3 / 3.4 ² | 4.6 / 3.4 ² | 4.6 / 4.6 | 4.6 / 4.6 | 3.4 / 3.4 |

### Evaluation scripts (`mise run eval:*`, `export:coco`)

| Metric | v1 p2d_c | v1 without MEBOW | v1 reference (mebow) | v2-11-30 (`R2E34` / `R2E60` `p2d_c`) |
| --- | --- | --- | --- | --- |
| COCO AP (no flip / flip-test) | 70.4 / 71.5 | 67.1 / 68.7 | 67.6 / 68.9 | `p2d_c`: – / **71.44**; `p2d3d_c_o`: – / **69.76** ⁴ |
| H36M MPJPE 21J / 17J mm (canonical) | - | 64.65 / 55.10 | 64.54 / 54.95 | **62.40** (`eval:h36m`) / **56.07** (`eval:pedrec --no-adapter`) |
| MEBOW body phi mean ° / Acc22.5 % | - | 16.0 / 80.5 | 10.1 / 91.7 | **9.12** / **92.74** (std 17.73°, Acc45 97.60 %) |
| TUD body phi mean ° / Acc22.5 % | - | 15.9 / 77.0 | 14.4 / 77.3 | **14.11** / **78.96** (std 14.20°, Acc45 99.03 %) |

¹ Fit3D legs mirrored (in `v2-2026-10-23`, see [results.csv](results.csv)). ² SIM validation set was part of the training. ³ validated in the dataset's joint convention. ⁴ `export:coco` with flip-test on `p2d3d_c_o` R2E40 (last).
