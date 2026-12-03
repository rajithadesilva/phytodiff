# Training and execution

The stages are deliberately separate. Do not skip ahead, mix preprocessing hashes, change K between stages, or tune any setting on the test split. Use `--resume PATH` to resume the same stage; checkpoint validation rejects incompatible caches.

Run `make help` for the Docker workflow commands, grouped as `data-*`, `stage1-*`,
`stage2-*`, and `check-*`.

Every training stage reports epoch and batch progress, running component losses, ETA, and elapsed epoch time. Interactive terminals update one line in place; redirected or captured logs emit periodic progress lines.

## 1. Build Docker and verify GPU

- Prerequisite: Docker with BuildKit and NVIDIA Container Toolkit.
- Command: `docker compose -f docker/docker-compose.yml build train`, then `docker compose -f docker/docker-compose.yml run --rm train python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
- Expected: a cached image and CUDA `True` on a GPU host.
- Verify: record `docker image inspect ... --format '{{json .RepoDigests}}'` for the final archive.

## 2. Mount or download TomatoWUR v3 outside the image

- Prerequisite: access to TomatoWUR v3.
- Command: place or mount it at `data/TomatoWUR`; run `test -d data/TomatoWUR/point_clouds && test -d data/TomatoWUR/ann_versions`.
- Expected: original point clouds, annotations/splits, images, and camera poses remain outside the image.
- Verify: update `data.raw_root` if the mount differs. No project command downloads the data.

## 3. Preprocess and inspect fixed-K statistics

- Prerequisite: Step 2 and plant-level splits.
- Command: `docker compose -f docker/docker-compose.yml run --rm preprocess python scripts/prepare_tomatowur.py --config configs/data/tomatowur_v3.yaml`.
- Expected: deterministic NPZ/graph/parameter caches and one `manifest.json` containing the official train, validation, and test partitions.
- Verify: `split_counts` is `train: 35`, `val: 4`, `test: 5`, `skeleton_annotation_version` is `0-paper-2Dto3D_improved`, and `skeleton_modified_count` is zero. Also inspect source hashes, warnings, and the label map. Every GT skeleton must fit K=256 without resampling or reduction.

## 4. Visualise three plants

- Prerequisite: three processed plants.
- Command: `python scripts/visualize_dataset.py data/dataset --count 3 --output outputs/dataset_preview`.
- Expected: three PNG previews, each with X-Z, Y-Z, and X-Y projections. Red edges are copied directly from the official corrected GT.
- Verify: visually inspect roots, labels, support-pole separation, tips, junctions, scale, and connectivity.

## 5. Train Stage 1 encoder

- Prerequisite: verified caches and `make stage1-prepare-models` when running Sonata.
- Combined command: `python -m tomato_recon.train.train_encoder --config-name encoder data.dataset=combined output.dir=outputs/encoder/combined`.
- Individual command: replace `combined` with `tomatowur`, `tomatopgt`, or `pheno4d` and use a distinct output directory.
- Supported encoders: `pointnext`, `sonata_ptv3`, and `kpconvx`.
- Expected: the selected output directory contains `best.ckpt`, `last.ckpt`, metrics, run metadata, and `smoke_predictions.pt`. Training uses only `train`, validates on `val`, and selects `best.ckpt` by validation overall score.
- Verify: inspect `val_semantic_miou`, validation skeleton precision/recall, centreline offset MAE, junction F1, and checkpoint stage/hash/K fields. The test split is not loaded during training or checkpoint selection.
- Make target: `make stage1-train` trains KPConvX on the combined dataset with all three views and writes `outputs/encoder/combined/kpconvx/best.ckpt`. Set `STAGE1_EPOCHS` or `STAGE1_TRAIN_OUTPUT` to change the run. `STAGE1_CHECKPOINT` selects the checkpoint for held-out visualisation.

Visualise predictions from the trained Stage 1 checkpoint:

```bash
docker compose -f docker/docker-compose.yml run --rm train \
  python scripts/visualize_encoder_predictions.py \
  --checkpoint outputs/encoder/combined/best.ckpt \
  --processed-root data/dataset \
  --split test --dataset combined --count 3 \
  --output outputs/encoder/combined/test_visualizations
```

Run the three-model architecture comparison, live global progress, held-out evaluation,
and all test-plant visualizations with `make stage1-compare-backbones`. It uses one source
selection and one ordered point-cloud view array. Reports and the validation-selected
`winner.json` are written under `outputs/stage1_ablation_1/`.

Run `make stage1-compare-views` after Ablation 1. It retrains the winning architecture on
all seven nonempty combinations of `full`, `top_down`, and `side`, then evaluates the
seven checkpoints on all seven test configurations. The 49-cell JSON/CSV/Markdown
reports and five task heatmaps are written under `outputs/stage1_ablation_2/`.

Each plant PNG contains six front-view panels: input RGB, ground-truth semantics,
predicted semantics, ground-truth structure, predicted skeleton probability with
offset-corrected centreline points, and junction probability with detections. Both
probability panels use the shared Turbo colourbar. In the junction panel, small cyan
dots with black outlines mark ground-truth junctions and magenta dots with white
outlines mark visualization-only clustered prediction centroids; both use the same
marker size, three times the ground-truth skeleton-node radius. The command defaults
to `test` and writes
`metrics.json` for the selected plants. Use `--plant-id PLANT_ID` (repeatable) to
select exact plants, `--count 0` for all 5 test plants, or `--device cpu` to disable
GPU inference. Run this only after model selection is complete.

Every source retains its plant-level split. The combined selector is the union of those
source splits. Do not move plants between partitions, use test previews to tune thresholds,
or repeatedly choose models using test results.

## 6. Cache encoder predictions

- Prerequisite: Stage 1 output.
- Command: `python scripts/cache_stage_predictions.py --stage encoder --checkpoint outputs/stage1_ablation_1/combined/kpconvx/best.ckpt --input outputs/stage1_ablation_1/combined/kpconvx/smoke_predictions.pt --output outputs/cache/encoder`.
- Expected: prediction file plus a manifest tied to its checkpoint SHA-256.
- Verify: recalculate or inspect both hashes in `outputs/cache/encoder/manifest.json`.

## 7. Train Stage 2

EA-SLF uses the processed manifest's source-plant splits. Phase A reads each
complete training skeleton once per epoch. Phases B and C use the selected
observation views. All phases train on `train`, select checkpoints on `val`,
and keep `test` for held-out evaluation.

These commands use TomatoWUR and the top-down view. The Stage 1 checkpoint must
cover the selected dataset's preprocessing. Its training view combination can differ.

```bash
make stage2-train-ae STAGE2_DATASET=tomatowur

make stage2-train-predictor STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_AE_CHECKPOINT=outputs/stage2/tomatowur/ae/best.ckpt \
  STAGE2_ENCODER_CHECKPOINT=outputs/encoder/combined/kpconvx/best.ckpt

make stage2-train-uncertainty STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_PREDICTOR_CHECKPOINT=outputs/stage2/tomatowur/top_down/predictor/best.ckpt

make stage2-train-flow STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_FLOW_VARIANT=evidence_adaptive \
  STAGE2_PREDICTOR_CHECKPOINT=outputs/stage2/tomatowur/top_down/uncertainty/best.ckpt
```

- Phase A learns a topology-aware Transformer encoder and graph decoder. The
  decoder uses separate coordinate and connectivity heads. Hungarian node
  matching aligns the proposal slots with ground-truth nodes and remaps parent
  indices before supervision.
- Phase B initialises the observation query slots from Phase A. It trains against
  the frozen teacher latent and backpropagates graph losses through the frozen
  decoder. Set `stage2.predictor.normalise_latent=true` to standardise each channel
  across training skeletons and slots. The saved statistics are reused downstream.
- Phase C first calibrates the uncertainty head, using Gaussian NLL with a
  bounded standard deviation and a quadratic log-scale regulariser. It then
  trains the conditional velocity network. Adaptive variants use the calibrated
  checkpoint. Gaussian and fixed-variance variants can start from Phase B
  directly. See the [model contracts](MODEL_CONTRACTS.md#stage-2-ea-slf) for the
  source distributions, objectives, and graph decoding rules.

The default output paths are
`outputs/stage2/<dataset>/ae`,
`outputs/stage2/<dataset>/<views>/predictor`,
`outputs/stage2/<dataset>/<views>/uncertainty`, and
`outputs/stage2/<dataset>/<views>/flow/<variant>`. The view directory uses
alphabetically sorted names joined with `+`. Use
`STAGE2_OVERRIDES='stage2.run=my_run'` for additional runs with the same
dataset, view set, phase, and variant. Point dependency overrides at those runs'
checkpoints explicitly. Resume the same run with `STAGE2_RESUME=last` and an
updated `STAGE2_EPOCHS`, or supply a checkpoint path. `best.ckpt` tracks the
lowest validation objective. `last.ckpt` includes the optimiser, scheduler,
and RNG state for resuming. `history.jsonl` logs component losses and calibration
statistics by epoch.

KPConvX, PointNeXt, and Sonata PTv3 load through the Stage 1 registry. Sonata
requires the pinned foundation checkpoint at the path recorded in the Stage 1
configuration. Prepare it with `make stage1-prepare-models`. Stage 2 checkpoints
embed the learned upstream weights and architecture. The saved architecture
sets the latent width, slot count, decoder query budget, and upstream feature
dimensions in subsequent phases. Use the defaults below for a standard run or
set the corresponding variables before training the phase that owns them.

| Make variables | Effect |
| --- | --- |
| `STAGE2_MODEL` | `autoencoder`, `latent_predictor`, or `easlf` for `stage2-train` and prediction commands. |
| `STAGE2_DATASET`, `STAGE2_PCL_TYPES`, `STAGE2_PROCESSED_ROOT` | Source selection, space-separated list of views, and processed manifest root. |
| `STAGE2_ENCODER_CHECKPOINT`, `STAGE2_AE_CHECKPOINT`, `STAGE2_PREDICTOR_CHECKPOINT`, `STAGE2_CHECKPOINT` | Stage 1, autoencoder, deterministic or calibrated source, and evaluation or inference checkpoint. Upstream Stage 2 paths default to the relevant `best.ckpt` under the current output root. The Stage 1 path defaults to `model.encoder.checkpoint`. |
| `STAGE2_FREEZE_STAGE1` | `true` by default. Set to `false` for Stage 1 fine-tuning in Phase B and in joint Phase C runs. |
| `STAGE2_EPOCHS`, `STAGE2_BATCH_SIZE`, `STAGE2_LEARNING_RATE`, `STAGE2_MAX_POINTS` | Default 50 epochs, batch size 1, learning rate 0.001, and 20,000 observation points. |
| `STAGE2_MAX_NODES`, `STAGE2_LATENT_TOKENS`, `STAGE2_LATENT_DIM` | Phase A defaults to 256 decoder slots, 32 structural tokens, and 128 channels. The decoder slot budget must fit every target in the run. |
| `STAGE2_FLOW_STEPS`, `STAGE2_FLOW_VARIANT` | Default 20 ODE steps and `evidence_adaptive`. |
| `STAGE2_RESUME`, `STAGE2_OVERRIDES`, `STAGE2_OUTPUT_ROOT` | Resume path or `last`, dot-list overrides or CLI options, and output root. |
| `STAGE2_SPLIT`, `STAGE2_VIS_COUNT` | Evaluation/inference/visualisation split, default `test`. Render five plants by default, or all with count `0`. |

### Ablations

Run A0 and A2 with the Phase A and Phase B commands above. Run A1 using
one token and a separate autoencoder. Use the same Phase B checkpoint when
comparing multi-token flow variants. The following commands assume the
defaults above and use A6 and A7 as distinct runs.

```bash
make stage2-train-ae STAGE2_DATASET=tomatowur STAGE2_LATENT_TOKENS=1 \
  STAGE2_OVERRIDES='stage2.run=global'
make stage2-train-predictor STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_AE_CHECKPOINT=outputs/stage2/tomatowur/ae/global/best.ckpt \
  STAGE2_ENCODER_CHECKPOINT=outputs/encoder/combined/kpconvx/best.ckpt \
  STAGE2_OVERRIDES='stage2.run=global'

# A3
make stage2-train-flow STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_FLOW_VARIANT=gaussian

# A4
make stage2-train-flow STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_FLOW_VARIANT=fixed_variance

# A5
make stage2-train-flow STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_FLOW_VARIANT=adaptive_variance

# A6
make stage2-train-flow STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_FLOW_VARIANT=evidence_adaptive \
  STAGE2_OVERRIDES='stage2.run=preserve stage2.flow.observation_weight=0'

# A7
make stage2-train-flow STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_FLOW_VARIANT=evidence_adaptive
```

Use `stage2.autoencoder.topology=false` for a geometry-only encoder. Optional
anatomy inputs use `stage2.autoencoder.anatomy_input=true`. To predict junction
or anatomy labels, enable the respective Phase A heads with
`stage2.autoencoder.junction=true` or `stage2.autoencoder.anatomy_output=true`
and set positive `stage2.graph_loss.junction`, `organ`, or `role` weights.
Matching defaults to geometry. Set `stage2.matching.root` or
`stage2.matching.junction` to add structural costs.

For coordinates only, set `stage2.predictor.point_features=false` and
`stage2.predictor.global_features=false`. For coordinates and per-point features,
disable only `global_features`. Both feature sources are enabled by default.
The optional `semantic`, `skeleton`, `offset`, and `junction` switches under
`stage2.predictor` add the corresponding Stage 1 outputs to the conditioning
tokens. For coordinates-only experiments, supply a Stage 1 checkpoint in Phase B
if you plan to use the observation-consistency term in Phase C.

Set `stage2.predictor.graph_weight=0` for latent-only supervision or
`stage2.predictor.latent_weight=0` for graph-only supervision.
`stage2.uncertainty.per_channel=true` learns a separate standard deviation for
each latent channel. `stage2.uncertainty.joint_predictor=true` and
`stage2.flow.joint_source=true` enable the corresponding joint experiments.
`stage2.flow.graph_weight`, `stage2.flow.preserve_weight`, and
`stage2.flow.observation_weight` independently control auxiliary objectives.

### Evaluation, visualisation, and inference

```bash
make stage2-evaluate STAGE2_MODEL=autoencoder STAGE2_DATASET=tomatowur
make stage2-evaluate STAGE2_MODEL=latent_predictor STAGE2_DATASET=tomatowur \
  STAGE2_PCL_TYPES=top_down
make stage2-evaluate STAGE2_MODEL=easlf STAGE2_DATASET=tomatowur \
  STAGE2_PCL_TYPES=top_down STAGE2_FLOW_VARIANT=evidence_adaptive
make stage2-visualize STAGE2_MODEL=easlf STAGE2_DATASET=tomatowur \
  STAGE2_PCL_TYPES=top_down STAGE2_VIS_COUNT=3 \
  STAGE2_OVERRIDES='stage2.evaluation.hypotheses=3'
make stage2-infer STAGE2_MODEL=easlf STAGE2_DATASET=tomatowur \
  STAGE2_PCL_TYPES=top_down \
  STAGE2_OVERRIDES='--input data/example_observation.npz stage2.evaluation.hypotheses=3'
```

Set `STAGE2_CHECKPOINT` explicitly to evaluate a named run or compare an
observation view other than those used for training. For A1 select the
`predictor/global/best.ckpt` checkpoint. For A3–A5 set the matching
`STAGE2_FLOW_VARIANT`. For A6 select
`flow/evidence_adaptive/preserve/best.ckpt` within its dataset and view directory.
Evaluate the corresponding single-token autoencoder to track the A1
reconstruction reference. Pass the calibrated `uncertainty/best.ckpt` with
`STAGE2_MODEL=latent_predictor` to evaluate its calibration and deterministic
mean before flow training.

Evaluation writes per-plant and dataset/view aggregate JSON and CSV. It uses
one-to-one geometric matches at the configured metre thresholds, reports raw
and tree-constrained topology separately, and includes parent repairs and
existence fallbacks. Visibility partitions use the target view annotation.
Occluded metrics cover all nodes marked partial or inferred, and partial nodes
also have their own metrics. Branch recovery counts complete maximal
chains between root, junctions, and tips, with a separate mean per-branch edge
recall. Calibration compares the source distribution's predicted scale with
teacher-latent errors around its mean. Error correlations are undefined for
constant source scales.
The primary prediction is hypothesis 0. Additional samples are available for
export and visualisation, and evaluation scores only the primary sample.

The visualisation uses a common metre scale and viewpoint for the input,
target, autoencoder, deterministic prediction, and decoded flow states.
Adaptive runs include a latent-token uncertainty chart. The exports contain the
raw and repaired parents, coordinates, and validated `PlantGraph` JSON.

The observation NPZ accepts `xyz [N,3]`, optional `rgb [N,3]`, optional
`normals [N,3]`, and optional `point_valid [N]`. Prepare these in the same
Z-up, root-relative metre frame used by preprocessing. Use the Stage 1 input
conventions for RGB and normals for meaningful pretrained-feature conditioning.
Without `--input`, inference uses selected processed views. Set
`stage2.flow.solver=euler` to select Euler, or use the default Heun solver.
The seed and hypothesis index determine which sample is exported first.

## Later stages

Stages 3–5 and the legacy full-pipeline inference entry point are outside the
standalone Stage 2 workflow.
