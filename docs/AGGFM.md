# Anatomically Guided Graph Flow Matching (AG-GFM)

AG-GFM is a Stage 2 backend for skeleton reconstruction. Select it with
`STAGE2_MODEL=aggfm` and configure the dataset and point-cloud views separately.
The commands below use the Docker training service.

`make help` lists the workflow commands. Use `stage2-train`, `stage2-evaluate`,
`stage2-infer`, and `stage2-visualize` with `STAGE2_MODEL=aggfm`.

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

The seed budget follows `data.max_nodes` (`STAGE2_MAX_NODES` in Make), which
defaults to 256. Set `model.aggfm.observed_seeds` to a
positive value up to the node cap to choose a different seed budget.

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
metadata. Input points must be root-centred in metres with Z up. Exported XYZ
uses this same frame, and the graph source metadata stores the inverse
normalization transform.

Evaluation reports node Chamfer, sampled-skeleton Chamfer (eight samples per edge
plus endpoints), absolute node-count error, junction precision/recall/F1,
parent accuracy, edge precision/recall, root accuracy/distance, tree validity,
and synchronized inference runtime including Stage 1 conditioning. Hungarian
Euclidean matching with a 2 cm acceptance threshold aligns node IDs before
topology metrics; unmatched GT edges count as misses. Results include per-source
and per-view aggregates. Original visibility annotations support separately
named annotated-group target recall/distances, without claiming they describe
visibility under a newly selected partial view.

Pillow panels display the input cloud, scan-derived seeds, selected
intermediate flow states coloured by existence, final active nodes/tree, and GT.
GT is loaded only by evaluation/visualisation. The full trajectory is also saved
as NPZ for later analysis. Images, graphs, and trajectories are grouped into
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
- Exported nodes inherit `observed` visibility from their scan-derived seeds.
  Cached evaluation labels describe visibility in the full scan.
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
Integration tests run one CPU training
batch, resume, evaluate, infer and render with temporary fixture data. The CUDA
test performs a KPConvX forward pass, backward pass, optimizer update and final
AG-GFM inference.

```bash
docker compose -f docker/docker-compose.yml run --rm \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 train \
  python -m pytest tests/unit/test_aggfm.py tests/unit/test_aggfm_geometry.py tests/integration/test_aggfm.py -q

docker compose -f docker/docker-compose.yml run --rm train \
  python -m pytest tests/integration/test_aggfm.py -k cuda -q

docker compose -f docker/docker-compose.yml run --rm train python -m pytest -q
```

The Docker `dev` target declares pytest and Ruff. If an older local image lacks
the repository's declared dependencies, rebuild it with
`docker compose -f docker/docker-compose.yml build train` before using the full
suite or lint tools. No dataset download or full training is part of these tests.
