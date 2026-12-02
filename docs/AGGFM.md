# Anatomically Guided Graph Flow Matching (AG-GFM)

AG-GFM is a Stage 2 backend for skeleton reconstruction. Select it with
`STAGE2_MODEL=aggfm` and configure the dataset and point-cloud views separately.
The commands below use the Docker training service.

`make help` lists the workflow commands. Use `stage2-train`, `stage2-evaluate`,
`stage2-infer`, and `stage2-visualize` with `STAGE2_MODEL=aggfm`.

## Stem-and-branch comparison

Select `configs/flow_matching/stem_branch.yaml` to train the opt-in variant. It
predicts one ordered root-to-tip stem from the frozen Stage 1 encoder, traces
branch curves from centreline-shifted scan points, and connects them at scored
positions along parent curves. Unsupported components are recorded in the
graph diagnostics. The optional refiner learns geometry displacements while
keeping the traced topology, parent arc fractions, and attachment connectors.

The following commands use the combined dataset, all three views, and the
same Stage 1 checkpoint. All new runs use scan-median translation, computed from
valid points before subsampling, and the same per-scan sampling seeds. Use a new
`study` directory for each comparison. The trainer selects by plant-averaged
attachment F1 at 20 mm, then lower root distance and skeleton Chamfer.

```bash
study=outputs/aggfm/stem_branch_study
stem_config=configs/flow_matching/stem_branch.yaml
shared='data.stage2_frame=scan_median trainer.selection_metric=attachment'

# 1. Direct stem and branches.
make stage2-train STAGE2_MODEL=aggfm STAGE2_AGGFM_CONFIG="$stem_config" \
  STAGE2_AGGFM_OUTPUT="$study/direct" STAGE2_FLOW_STEPS=5

# 2. Train the geometry refiner on the frozen direct model.
make stage2-train STAGE2_MODEL=aggfm STAGE2_AGGFM_CONFIG="$stem_config" \
  STAGE2_AGGFM_OUTPUT="$study/refined" STAGE2_FLOW_STEPS=5 \
  STAGE2_AGGFM_OVERRIDES="model.aggfm.stem_branch.refine=true --warm-start $study/direct/best.ckpt"

# 3. Retrain the 256-slot observed-only control in the same input frame.
make stage2-train STAGE2_MODEL=aggfm STAGE2_AGGFM_OUTPUT="$study/observed_256" \
  STAGE2_MAX_NODES=256 \
  STAGE2_AGGFM_OVERRIDES="$shared model.aggfm.seeds.mode=observed_only model.aggfm.observed_seeds=256"

# 4. Retrain the coverage control and the latest loss settings in this frame.
coverage="$shared model.aggfm.seeds.mode=adaptive_axial model.aggfm.seeds.activation=coverage"
make stage2-train STAGE2_MODEL=aggfm STAGE2_AGGFM_OUTPUT="$study/coverage" \
  STAGE2_AGGFM_OVERRIDES="$coverage"
make stage2-train STAGE2_MODEL=aggfm STAGE2_AGGFM_OUTPUT="$study/coverage_parent040_edge003" \
  STAGE2_AGGFM_OVERRIDES="$coverage model.aggfm.loss.parent=0.4 model.aggfm.loss.edge_vector=0.03"
```

Run paired evaluations on validation. Compare `plant_averaged` and
`plant_averaged_by_source_view` in the JSON files. The attachment metrics use
one-to-one matching conditioned on a matching parent curve, at 10 and 20 mm.
Stem recall uses uniform sampling along the reference curve. The existing
node-level metrics are also retained.

```bash
for run in direct refined; do
  make stage2-evaluate STAGE2_MODEL=aggfm STAGE2_SPLIT=val \
    STAGE2_AGGFM_OUTPUT="$study/$run" STAGE2_FLOW_STEPS=5
done

for run in observed_256 coverage coverage_parent040_edge003; do
  make stage2-evaluate STAGE2_MODEL=aggfm STAGE2_SPLIT=val \
    STAGE2_AGGFM_OUTPUT="$study/$run" STAGE2_FLOW_STEPS=20
done

# Run the refined checkpoint with refinement disabled as an additional paired control.
make stage2-evaluate STAGE2_MODEL=aggfm STAGE2_SPLIT=val \
  STAGE2_AGGFM_OUTPUT="$study/refined" STAGE2_FLOW_STEPS=0 \
  STAGE2_EVAL_OUTPUT="$study/refined/evaluation_val_without_refinement.json"

# Preview and export using the selected experiment.
make stage2-visualize STAGE2_MODEL=aggfm STAGE2_SPLIT=val \
  STAGE2_AGGFM_OUTPUT="$study/refined" STAGE2_FLOW_STEPS=5 STAGE2_SELECTED_VIS_COUNT=3
make stage2-infer STAGE2_MODEL=aggfm STAGE2_AGGFM_OUTPUT="$study/refined" \
  STAGE2_FLOW_STEPS=5 STAGE2_INPUT=data/dataset/plant_000040/top_down.npz
```

Use `STAGE2_SPLIT=test` after choosing the configuration on validation.
When resuming training, pass the same options and
`STAGE2_RESUME="$study/<run>/last.ckpt"`. For the refined run, keep
`model.aggfm.stem_branch.refine=true` and omit `--warm-start` on resume.

Standalone exports return XYZ to the supplied NPZ frame. Datasets with a
measured plant base can train with `data.stage2_frame=measured_base` and a
`stage2_measured_base_xyz` field in each sample's metadata. At standalone
inference, `python -m tomato_recon.stage2 infer --model aggfm` also accepts
`--base-xyz X Y Z` for those checkpoints. The input arrays remain in Z-up metres
and use the processed NPZ and preprocessing provenance contract.

## Architecture and supervised objective

1. **Anatomical seeds.** The complete trained Stage 1 `PointEncoder`, including
   semantic, skeleton, centreline-offset and junction heads, runs on the actual
   input points. Seed generation shifts those points by their predicted centreline
   offsets and uses confidence-weighted farthest sampling with a minimum spacing.
   The seed budget defaults to `data.max_nodes` (256). Short or closely spaced input
   clouds can produce fewer candidates. Learned organ probabilities can embed anatomical classes.
2. **Structure-aware partial transport.** A SciPy Hungarian solver matches slots
   to unpadded full GT nodes. Costs combine Euclidean distance divided by
   `xyz_scale_m`, negative log organ probability, and L1 structural distance.
   Source descriptors predict `log(1 + root-path-length / xyz_scale_m)` and
   junction probability from seed conditioning features; target descriptors use
   the annotated parent hierarchy and role. These source predictions receive
   explicit supervised auxiliary losses. They are also defined without GT at
   inference. A square matrix with source and target dummy assignments allows
   both surplus slots and uncovered target nodes; each unmatched source or
   target costs `matching.unmatched_cost`. A match can be rejected when its cost
   exceeds the two unmatched penalties. Metrics record every cost component,
   matched counts, unmatched counts, and target coverage.
3. **Conditional graph flow.** Four query Transformer blocks default to width
   192, eight attention heads and dropout 0.1. They combine node self-attention,
   cross-attention to spatially pooled Stage 1 point features, local kNN geometric
   messages, sinusoidal time features, and soft time-conditioned parent context.
   The parent head scores each other slot. Self-connections are excluded;
   existence probabilities gate intermediate parent messages. The output heads
   predict velocity, parent logits, topology role and organ class.

State is `Z = [x, y, z, existence_logit]`. Training samples a uniform continuous
time, interpolates `Z_t = (1-t) Z_0 + t Z_1`, and regresses `Z_1-Z_0`. Matched
endpoints use GT XYZ and logit +3; unmatched endpoints retain the initial,
detached XYZ and use logit -3. Thus inactive coordinate targets remain defined.
XYZ velocity is divided by 0.1 metres and existence velocity by 6 before MSE.

The base objective is
`w_flow L_flow + w_exist L_exist + w_parent L_parent + w_role L_role + w_geom L_geom`.
Existence BCE uses the one-step endpoint estimate `Z_t+(1-t)V`. Parent CE uses
the matched GT parent only when both child and parent were matched; root,
unmatched, self, and inactive connections are masked. Role CE ignores missing
labels. Endpoint node Chamfer uses matched predictions and the full valid target.
`L_geom` also includes configurable seed structural/organ auxiliaries, so the
descriptors used by the discrete matcher are learned despite non-differentiable
assignments. Unknown organ labels are excluded from semantic costs and CE.
Padded nodes and unmatched slots do not enter parent, role or geometry losses.
Loss weights are `1.0 / 0.2 / 0.2 / 0.1 / 0.5` by default; auxiliary weights live
under `model.aggfm.loss.structure` and `.organ`.

### Geometry regularisation

The full objective adds `λ_vector L_vector + λ_curvature L_curvature` to the
base objective. Both losses use the XYZ coordinates `p` of the one-step endpoint
estimate `Z_t + (1-t)V`. They use the existing Hungarian matches to look up the
predicted candidates for nodes in the annotated GT parent hierarchy. Gradients
flow through the endpoint estimate to the velocity network. Tree decoding runs
at inference.

- **Edge-vector consistency.** For each matched GT parent–child edge `(i, j)`,
  predict `d_pred = p_j - p_i` and compare with `d_gt = g_j - g_i`. The loss is the
  mean of `||(d_pred - d_gt) / s||²`. The detached scale `s` is the median length
  of the full GT skeleton's valid edges, including unmatched edges, with a lower
  bound of `10⁻⁶ m`. This term supervises edge length and direction together.
- **Curvature consistency.** For each consecutive GT triplet `(i, j, k)` with
  three matches, compare the turning cosine of `p_j - p_i` and `p_k - p_j`
  with the corresponding GT cosine. The loss is the mean absolute difference.
  Each cosine is `dot(d1, d2) / (||d1|| ||d2|| + ε)` with `ε = 10⁻¹² m²`. The
  centre must have exactly one child in the full GT hierarchy, so turns are
  compared along a single branch and retain the annotated curvature. Collapsed
  predicted edges participate with a turning cosine of zero.

Both losses exclude invalid GT edges and GT edges of length `10⁻⁶ m` or less.
Empty matched sets contribute differentiable zeros. In `metrics.json`,
`edge_vector` and `curvature` are the raw losses and `weighted_edge_vector` and
`weighted_curvature` are their contributions to the total. `matched_edge_count`
and `matched_triplet_count` count eligible GT edges and triplets with all nodes
matched. The corresponding `matched_edge_coverage` and `matched_triplet_coverage`
divide those counts by all eligible edges and triplets in the full GT skeleton,
returning zero when the denominator is empty. The trainer averages these values
over the plants in each epoch.

### Necessity-Guided Anatomical Seed Generation (NASG)

`observed_only` is the default. In either axial mode, the model first generates
a provisional observed pool using the same Stage 1 predictions and FPS order.
An independent generator builds `K` axial queries with
`u_i = i / (K - 1)` and `q_i = learned_i + W_global(global_feature) + PE(u_i)`.
The extent head combines the projected global feature, mean spatial memory,
and observed XYZ spans. It predicts the stem base relative to the lowest
observed point, a positive stem extent `h`, and a coarse horizontal centre.
The axial heights are `z_i = base_z + u_i h`. The queries cross-attend to the
same spatial memory used by the flow, with an optional negative squared height
bias, then self-attend. A displacement MLP adds query-specific XY offsets to
the coarse centre. This allows curved and leaning stems with ordered heights.

For axial position `a_i` and provisional observed position `s_j`, the soft
coverage is `max_j[P(main_stem)_j P(skeleton)_j exp(-||a_i-s_j||² / (2 sigma²))]`.
The necessity MLP takes the query features, this coverage, nearest observed
seed distance, soft local density of centreline-shifted points, local
stem confidence weighted by that density kernel, and the projected global
feature. Low stem confidence reduces coverage even when other organs are nearby.

`fixed_axial` selects an evenly spaced subset of the bank. `adaptive_axial`
selects queries per plant when their score meets `necessity_threshold`.
The learned score is the sigmoid of the necessity logit. The deterministic
ablation uses `1 - coverage` from the same generator. The remaining slots use
the provisional FPS order, giving confident stem and junction representatives
priority over redundant or lower-confidence candidates. Selected axial seeds
have learned features, existence logits, structural descriptors, and an additive
main-stem organ logit prior. Both seed types get a learned type embedding and
enter the same Hungarian match, flow and graph decoder. Necessity selects
initial candidates. Existence controls survival after the flow.

For supervision, follow the main-stem labels from the annotated root through
parent links. Intersect the connected GT polyline with planes at the bank's
relative heights. Coincident consecutive nodes are coalesced. Horizontal
segments and non-monotonic portions with multiple intersections mask the
affected heights. Incomplete or forked chains, spans below the annotated base,
and degenerate extents mask bank supervision. The known prefix can still
contribute to coverage diagnostics.

Coverage labels use a one-to-one match from sufficiently confident provisional
observed seeds to GT stem nodes within the configured radius. The matching
maximises the number of valid pairs and then minimises distance. Uncovered,
unambiguous GT positions are matched one-to-one to queries by GT-relative
height. This labels necessary queries independently of their predicted positions
and activation. Training uses the configured inference-time activation rule.

The auxiliary objective adds
`lambda_axis L_axis + lambda_extent L_extent + lambda_need L_need + lambda_count L_count`.
`L_axis` uses Smooth L1 between the initial XYZ bank and interpolated targets,
and `L_extent` uses Smooth L1 between predicted and annotated vertical extent.
Both use `xyz_scale_m`. `L_need` is BCE with logits and an optional positive
class weight. `L_count = |sum(p_need) - sum(need_target)| / K`. These losses
use all eligible queries, including inactive ones. The flow, edge-vector and
curvature losses retain their existing weights.

### Inference

At inference, Euler or Heun integrates from 0 to 1 (20 Heun steps by default).
Existence selects nodes, with a configurable minimum count of one if none cross
the threshold. Final role probabilities choose the root. NetworkX's directed
maximum spanning arborescence implements Chu–Liu/Edmonds with incoming root edges
removed. This gives exactly one parent per non-root node, connectivity and
acyclicity. An optional edge-distance mask is relaxed explicitly, with a record
in `PlantGraph.postprocessing`, if it would prevent a connected tree.

## Modules and interfaces

| Module | Responsibility |
| --- | --- |
| `models/stage2.py`, `stage2.py` | Lazy backend factory and selected CLI dispatcher |
| `data/aggfm.py` | View adapter, annotation exposure, point-only input and split signatures |
| `models/flow_matching/seeds.py` | Anatomical candidates sampled from the input scan |
| `models/flow_matching/axial.py` | Axial queries, soft coverage, and activation |
| `models/flow_matching/axial_supervision.py` | GT stem interpolation, coverage matching, and auxiliary losses |
| `models/flow_matching/matching.py` | Partial Hungarian OT and GT structural descriptors |
| `models/flow_matching/transformer.py` | Query attention, local graph messages, parent/role heads |
| `models/flow_matching/model.py` | Swappable seeds, pooled memory and vector field |
| `models/flow_matching/flow.py` | Interpolation, supervised endpoints, Euler/Heun ODE sampling |
| `models/flow_matching/topology.py` | Directed tree decoding and `PlantGraph` export |
| `models/flow_matching/losses.py` | Masked objectives and parent supervision |
| `models/flow_matching/runtime.py` | Complete Stage 1 extraction, checkpoint contracts and prediction |
| `train/train_aggfm.py` | Selected-data training and validation-only selection |
| `evaluation/aggfm.py`, `evaluate_aggfm.py` | Matched metrics and evaluation CLI |
| `infer_aggfm.py`, `visualize_aggfm.py` | Target-free prediction and held-out flow panels |

`create_stage2_model(name, cfg)` creates either backend lazily. The selected CLI
is `python -m tomato_recon.stage2 {train,evaluate,infer,visualize} --model aggfm`.

## Dataset and view selection

The data adapter reuses `PointCloudViewDataset`. Every selected partial view uses
the same original full target. `organ_type`, `topology_role` and `visibility` are
read from valid node rows, with parent indices remapped accordingly. Original
cache annotations and normalization transforms are not rewritten.

Dataset choices are `tomatowur`, `tomatopgt`, `pheno4d`, `combined`. Views can be
any nonempty ordered subset of `full`, `top_down`, `side`. Duplicate/unknown views
are rejected. Actual manifest splits are used with no fixed counts; repeated
scans of a source plant crossing splits are rejected. If top-down is selected,
its validation sampled-skeleton Chamfer chooses `best.ckpt`. Otherwise
`trainer.validation_view` selects a training view (default: the first selected
view). Test results never choose checkpoints.

Pheno4D's RGB-unavailable flag is preserved, and unavailable RGB is zeroed before
Stage 1. Checkpoint loading verifies Stage 1 architecture metadata and strictly
loads every prediction head. Each selected source's preprocessing hashes must be
covered by the Stage 1 checkpoint; a combined Stage 1 checkpoint can condition
individual-source AG-GFM runs. Stage 1 padding capacity and AG-GFM slot capacity
are independent. The default encoder is pretrained KPConvX. The encoder registry
also provides backbones for controlled experiments and CPU fixtures.

## Docker training commands

Prepare the data and train a Stage 1 encoder first. The default encoder
checkpoint is the output of `make stage1-train`. Set `STAGE2_ENCODER_CHECKPOINT`
to select a compatible checkpoint from a different training run.

```bash
make stage2-train STAGE2_MODEL=aggfm

make stage2-train STAGE2_MODEL=aggfm \
  STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES="top_down"

make stage2-train STAGE2_MODEL=aggfm \
  STAGE2_DATASET=tomatopgt STAGE2_PCL_TYPES="full side"

make stage2-train STAGE2_MODEL=aggfm \
  STAGE2_DATASET=combined STAGE2_PCL_TYPES="full top_down side"

make stage2-train STAGE2_MODEL=aggfm \
  STAGE2_DATASET=pheno4d STAGE2_PCL_TYPES="side"

# The explicit target selects AG-GFM without another model variable.
make stage2-train-aggfm STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES="full"
```

`STAGE2_EPOCHS=200`, `STAGE2_MAX_POINTS=8192`, `STAGE2_MAX_NODES=256`,
`STAGE2_BATCH_SIZE=16`, `STAGE2_LEARNING_RATE=0.0001`,
`STAGE2_FLOW_STEPS=20`, `STAGE2_FREEZE_STAGE1=true`, and `STAGE2_STAGE1_LR=0.00001`
are configurable. Batches accumulate gradients across variable-size plants,
then perform one optimizer update; no padded candidate attention is required.
The trainer uses float32 with gradient clipping and a validation-driven LR
scheduler. `STAGE2_PROCESSED_ROOT` overrides the processed data directory.

Validation runs the flow model on the selected device. Pairwise distances and
neighbor indices are shared across transformer blocks within each forward pass.
Intermediate ODE steps compute velocity without the final parent, role and organ
heads. The final pass computes every head for reconstruction. Exact tree decoding
and Hungarian assignment run on the CPU, with arrays transferred in bulk to avoid
scalar CUDA synchronization inside Python loops.

All architecture, matching, loss and ODE settings live in
`configs/flow_matching/aggfm.yaml`, independent of DiffTS. Use
`STAGE2_AGGFM_CONFIG=path/to/custom.yaml`, or append dotlist settings:

```bash
make stage2-train-aggfm STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES="side" \
  STAGE2_MAX_NODES=96 \
  STAGE2_AGGFM_OVERRIDES="model.aggfm.blocks=6 model.aggfm.matching.structure=0.5"

make stage2-train-aggfm STAGE2_FREEZE_STAGE1=false \
  STAGE2_AGGFM_OUTPUT=outputs/aggfm/combined/full_top_down_side_finetuned
```

The total candidate cap follows `data.max_nodes` (`STAGE2_MAX_NODES` in Make),
which defaults to 256. `model.aggfm.observed_seeds` caps the provisional FPS
pool and defaults to the total cap. An explicit value must be in
`1..data.max_nodes`. Hybrid modes retain at most the smaller of this observed
cap and `data.max_nodes - active_axial_count`. Minimum spacing can reduce the
observed count further.

The NASG defaults under `model.aggfm.seeds` are a 64-query bank, fixed count
equal to the bank size, learned activation, necessity threshold `0.5`, Gaussian
width `coverage_sigma_m=0.015`, target radius `coverage_match_radius_m=0.02`,
confidence threshold `coverage_confidence_threshold=0.5`, and
`stem_prior_strength=1.0`, `height_attention_bias=1.0`, and
`necessity_positive_weight=1.0`. Set `height_attention_bias=0` to disable the
bias. Axial modes require `2 <= max_axial_queries <= data.max_nodes` and
`0 <= fixed_axial_count <= max_axial_queries`. When lowering the node cap below
64, set a compatible bank size. Under `model.aggfm.loss`, the defaults for
`axis`, `extent`, `necessity` and `necessity_count` are `0.1`, `0.1`,
`0.1` and `0.0`, respectively.

Use the same Stage 1 checkpoint and dataset/view settings for all modes.
Each command below selects a separate training directory. Hybrid modes can
start from Stage 1 alone or warm-start from a compatible observed-only Stage 2
checkpoint.

```bash
make stage2-train STAGE2_MODEL=aggfm STAGE2_AGGFM_OUTPUT=outputs/aggfm/observed_only \
  STAGE2_AGGFM_OVERRIDES="model.aggfm.seeds.mode=observed_only"

make stage2-train STAGE2_MODEL=aggfm STAGE2_AGGFM_OUTPUT=outputs/aggfm/fixed_axial \
  STAGE2_AGGFM_OVERRIDES="model.aggfm.seeds.mode=fixed_axial"

make stage2-train STAGE2_MODEL=aggfm STAGE2_AGGFM_OUTPUT=outputs/aggfm/adaptive_coverage \
  STAGE2_AGGFM_OVERRIDES="model.aggfm.seeds.mode=adaptive_axial model.aggfm.seeds.activation=coverage"

make stage2-train STAGE2_MODEL=aggfm STAGE2_AGGFM_OUTPUT=outputs/aggfm/adaptive_learned \
  STAGE2_AGGFM_OVERRIDES="model.aggfm.seeds.mode=adaptive_axial model.aggfm.seeds.activation=learned"
```

The nonnegative weights `model.aggfm.loss.edge_vector` and
`model.aggfm.loss.curvature` default to `0.0` and can be enabled independently.
For example, to train with both terms:

```bash
make stage2-train STAGE2_MODEL=aggfm \
  STAGE2_AGGFM_OUTPUT=outputs/aggfm/combined/full_top_down_side_geometry \
  STAGE2_AGGFM_OVERRIDES="model.aggfm.loss.edge_vector=0.1 model.aggfm.loss.curvature=0.1"
```

For a direct Docker entry point:

```bash
docker compose -f docker/docker-compose.yml run --rm train \
  python -u -m tomato_recon.train.train_aggfm \
  data.dataset=tomatowur 'data.pcl_types=[top_down]' \
  model.encoder.checkpoint=outputs/encoder/combined/kpconvx/best.ckpt
```

## Checkpoints and resume

Default checkpoint directories are `outputs/aggfm/<dataset>/<ordered_views>/`.
`STAGE2_AGGFM_OUTPUT` overrides the training directory. An existing directory with
checkpoints requires explicit resume, preventing accidental overwrites.

```bash
make stage2-train STAGE2_MODEL=aggfm \
  STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES="top_down" \
  STAGE2_RESUME=outputs/aggfm/tomatowur/top_down/last.ckpt
```

Set `STAGE2_RESUME` to a checkpoint path. Direct training entry points accept
`--resume PATH`. Resume restores epoch, best validation
score, early-stop counter, optimizer, LR scheduler and Python/NumPy/PyTorch/CUDA
RNG states. Checkpoints embed the AG-GFM and complete Stage 1 weights and store
the resolved config, Stage 1 source path and SHA-256, selected dataset and views,
preprocessing compatibility, plant and split signature, and random seed. The
checkpoint API accepts optional gradient scaler state.

Resume rejects model, loss/matching configuration, dataset/view, preprocessing,
split membership, seed, freeze/batch/LR and validation sampling incompatibility.
Epoch limits and output paths may change. Resume and inference use the embedded
Stage 1 weights. Missing geometry weights in older observed-only checkpoints
are read as `0.0`. Set `model.aggfm.observed_seeds` explicitly if the checkpoint
used a different budget from the current default, such as 128 with a node cap of
256. Legacy latent-seed checkpoints are rejected by the checkpoint schema check.

Use `--warm-start PATH` to fine-tune a compatible checkpoint with new loss weights
or learning rates. This loads AG-GFM and embedded Stage 1 weights and starts at
epoch zero with a fresh optimizer, scheduler, RNG and validation tracking. It
checks the model architecture, matching configuration, seed budget, dataset,
ordered views, preprocessing and split membership. Choose a separate output
directory without existing checkpoints. `--warm-start` and `--resume` are mutually
exclusive.

The same warm-start option accepts an observed-only checkpoint when switching
to either axial mode. It checks shared configuration and weights strictly,
allows a different provisional observed cap, and lists every newly initialised
axial and seed-type parameter. Resume requires the same mode, effective
objective and architecture. Older observed-only checkpoints use the original
architecture and objective.

```bash
make stage2-train STAGE2_MODEL=aggfm \
  STAGE2_LEARNING_RATE=0.00002 \
  STAGE2_AGGFM_OUTPUT=outputs/aggfm/combined/full_top_down_side_geometry_finetuned \
  STAGE2_AGGFM_OVERRIDES="--warm-start path/to/observed-only/best.ckpt model.aggfm.loss.edge_vector=0.1 model.aggfm.loss.curvature=0.1"
```

## Evaluation, inference and visualisation

`STAGE2_CHECKPOINT` defaults to the selected output directory's `best.ckpt`.
Supply the same dataset/views used for training to resolve that path, or set an
explicit checkpoint. A combined checkpoint can evaluate any of its source
datasets. `STAGE2_SELECTED_VIEWS` optionally changes evaluation/visualisation
views without changing the training-directory lookup. `STAGE2_SPLIT` is `val`
or `test`. Output paths are individually configurable.

```bash
# Evaluate an individual-source model.
make stage2-evaluate STAGE2_MODEL=aggfm \
  STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES="top_down" STAGE2_SPLIT=test

# Evaluate a combined model on a selected source/view.
make stage2-evaluate STAGE2_MODEL=aggfm STAGE2_DATASET=pheno4d \
  STAGE2_CHECKPOINT=outputs/aggfm/combined/full_top_down_side/best.ckpt \
  STAGE2_SELECTED_VIEWS="side" STAGE2_SPLIT=test \
  STAGE2_EVAL_OUTPUT=outputs/aggfm/combined/full_top_down_side/pheno4d_side_test.json

# Target-free input; set the real processed plant path.
make stage2-infer STAGE2_MODEL=aggfm \
  STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES="top_down" \
  STAGE2_INPUT=data/dataset/plant_000001/top_down.npz STAGE2_INFER_VIEW=top_down \
  STAGE2_INFER_OUTPUT=outputs/aggfm/tomatowur/top_down/inference/plant_000001

make stage2-visualize STAGE2_MODEL=aggfm \
  STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES="top_down" STAGE2_SPLIT=val \
  STAGE2_SELECTED_VIS_COUNT=3 STAGE2_SELECTED_VIS_FRAMES=5 STAGE2_FLOW_STEPS=20
```

Equivalent direct inference in Docker is:

```bash
docker compose -f docker/docker-compose.yml run --rm train \
  python -m tomato_recon.infer_aggfm \
  --checkpoint outputs/aggfm/tomatowur/top_down/best.ckpt \
  --input data/dataset/plant_000001/top_down.npz --view top_down \
  --steps 20 --seed 42 --output outputs/aggfm/tomatowur/top_down/inference/plant_000001
```

Standalone inference reads `plant_id`, `xyz`, `rgb`, `normals`, `point_valid`,
and `metadata_json` from a processed NPZ. Partial views require view-algorithm
metadata. Input points are in metres with Z up. Checkpoints trained in the
legacy `cached` frame expect root-centred inputs. Scan-median and measured-base
checkpoints translate their inputs according to their saved frame setting.
Exported XYZ uses the input frame, and the graph source metadata stores the
inverse normalization transform.

**Preprocessing audit.** The current full-scan preprocessing subtracts the
annotated GT skeleton root from scan points and skeleton nodes. Side and
top-down views inherit that frame. Therefore, benchmark inference on a cached
scan has the GT root translation implicitly in its coordinates even when it
reads only point arrays. A raw deployment scan requires an independently
available root estimate or a model trained with a deployment-available frame.
NASG uses the same input frame and receives Stage 1 outputs and point-derived
extents. Its generator has no explicit GT arrays, GT extent, GT root or view input.

Evaluation reports node Chamfer, sampled-skeleton Chamfer (eight samples per edge
plus endpoints), absolute node-count error, junction precision/recall/F1,
parent accuracy, edge precision/recall, root accuracy/distance, tree validity,
and synchronized inference runtime including Stage 1 conditioning. Hungarian
Euclidean matching with a 2 cm acceptance threshold aligns node IDs before
topology metrics; unmatched GT edges count as misses. Results include per-source
and per-view aggregates. Original visibility annotations support separately
named annotated-group target recall/distances, without claiming they describe
visibility under a newly selected partial view.

Evaluation also reports per-plant counts for the provisional pool, retained
observed seeds and active axial seeds. It measures one-to-one stem coverage
before and after observed budget reduction, mean soft coverage, initial axial
error, and the learned necessity probabilities and classification scores where
targets are available. Initial stem coverage uses confident observed and active
axial candidates. Final stem coverage uses decoded main-stem nodes. GT main-stem
node recall compares every decoded node to all GT nodes annotated as main stem.
Matching coverage and survival are reported per seed type where it contributes
slots, along with the original matched edge and triplet coverage. Numeric
metrics are averaged overall and by dataset/view.
Slot-based runs select checkpoints by skeleton Chamfer by default. Setting
`trainer.selection_metric=attachment` uses plant-averaged attachment F1 and
validates all training views unless `trainer.validation_view` selects one.

Pillow panels use orange for observed seeds, blue for active axial seeds, and
faint grey for inactive queries in the initialisation panel. Intermediate
colours reflect existence. The trajectory NPZ stores seed provenance in slot
order, final surviving slot IDs, and the axial bank XYZ, activation mask and
necessity probabilities for hybrid runs. Graph JSON preserves each node's
`source_slot` and `seed_provenance`. Images, graphs, and trajectories are grouped into
separate folders within each split, then by view, with the plant ID as the
filename. `STAGE2_SELECTED_VIS_COUNT=0` renders every plant in the selected split
and every selected view. Progress is printed immediately for checkpoint loading,
each plant/view, every flow step, saved files, and sample completion with elapsed
time and ETA; no extra verbosity flag is needed.

```text
outputs/aggfm/<dataset>/<view_combination>/
  resolved_config.yaml
  best.ckpt
  last.ckpt
  metrics.json                  # losses and individual matching costs
  validation.json
  evaluation_test.json          # STAGE2_EVAL_OUTPUT
  inference/<plant>/            # choose STAGE2_INFER_OUTPUT per plant
    skeleton.json
    skeleton.ply
    graph.json                  # PlantGraph
  visualizations/<split>/
    images/<view>/<plant>.png
    graphs/<view>/<plant>.json
    trajectories/<view>/<plant>.npz
```

## Limitations

- This is continuous existence transport with conditional parent prediction,
  not a discrete graph-flow solver. `flow.py` and `topology.py` can be replaced
  independently for later discrete solvers.
- Transport uses hard partial Hungarian assignments, not entropic OT. Source
  structural descriptors approximate hierarchy before a graph exists. The
  endpoint estimate used for auxiliary losses is one vector-field evaluation,
  while evaluation integrates the full ODE. These are numerical/modeling
  approximations rather than GT-assisted inference.
- Training uses the full skeleton annotations from the cache. Matching metrics
  report uncovered targets when candidates are insufficient or rejected.
- The new terms supervise relative geometry only where Hungarian matches cover
  the required nodes. They are translation invariant, so absolute placement is
  supervised by the base objective. A turning cosine captures the magnitude of
  a bend but cannot distinguish its plane or handedness. Validation and
  evaluation use sampled-skeleton Chamfer on reconstructed graphs.
- The axial prior represents one main stem as a function of height. It cannot
  represent distinct stem positions at the same height. Severe occlusion and
  Stage 1 confidence errors can affect extent estimates and coverage.
  Hard activation can drop useful candidates when necessity is miscalibrated.
- Exported observed seeds carry `observed` visibility and axial seeds carry
  `inferred_unknown`. Cached GT visibility describes the full scan.
- AG-GFM exports Stage 2 skeletons and graphs. Integration with Stages 3–5 is
  pending.
- Evaluation uses seeded point subsampling and dropout-free model evaluation.
  CUDA training reproducibility remains subject to PyTorch attention/kernel
  determinism limitations; the common deterministic setting uses `warn_only`.

## Tests

The synthetic nine-node branching fixture covers complete Stage 1 head loading,
seed differentiation, dummy assignments, structural-cost effects, flow/existence
targets, parent masking, directed optimal trees, all dataset/view combinations,
split isolation, checkpoint/RNG resume, target-free inference, geometry/topology
metrics and Makefile dispatch. Geometry unit tests cover vector and curvature
consistency, partial matches, junctions, collapse and endpoint gradients.
NASG unit tests cover activation and budgets, zero stem evidence, connected and
ambiguous GT interpolation, necessity labels, full-bank auxiliary gradients,
checkpoint migration, and deterministic target-free provenance.
Integration tests run one CPU training
batch, resume, evaluate, infer and render with temporary fixture data. The CUDA
test performs a KPConvX forward pass, backward pass, optimizer update and final
AG-GFM inference.

```bash
docker compose -f docker/docker-compose.yml run --rm \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 train \
  python -m pytest tests/unit/test_aggfm.py tests/unit/test_aggfm_geometry.py tests/unit/test_aggfm_nasg.py -q

docker compose -f docker/docker-compose.yml run --rm train \
  python -m pytest tests/integration/test_aggfm.py -k cuda -q

docker compose -f docker/docker-compose.yml run --rm train python -m pytest -q
```

The Docker `dev` target declares pytest and Ruff. If an older local image lacks
the repository's declared dependencies, rebuild it with
`docker compose -f docker/docker-compose.yml build train` before using the full
suite or lint tools. No dataset download or full training is part of these tests.
