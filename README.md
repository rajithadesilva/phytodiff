# PhytoDiff

PhytoDiff is a research project for reconstructing structured, parametric tomato
plant models from 3D point clouds. The goal is to recover plant structure from
incomplete observations, represent it as a biological graph, and generate organ
geometry that can be aligned with the observed scan.

The project follows a five-stage pipeline. The current workflows train and
evaluate the Stage 1 encoder and the standalone Stage 2 skeleton reconstruction models.

## Pipeline overview

| Stage | Purpose | Current status |
| --- | --- | --- |
| **1. Point cloud encoding** | Extract point and global features, semantic labels, skeleton probabilities, centreline offsets, and junction probabilities. | Implemented; active development and evaluation. |
| **2. Skeleton generation** | Reconstruct skeleton nodes and parent relationships from complete or partial observations. | EA-SLF training, evaluation, inference, and visualisation are implemented. |
| **3. Biological graph construction** | Assign anatomical types and roles, score connections, and enforce biological graph constraints. | Supporting modules exist; integration pending. |
| **4. Parametric organ decoding** | Group graph structure into organs and predict stem, leaf, and optional fruit parameters. | Supporting modules exist; integration pending. |
| **5. Geometry generation and alignment** | Generate organ surfaces and align the reconstructed plant with the input scan through geometric and structural objectives. | Supporting modules exist; integration pending. |

## Data and observation views

PhytoDiff uses a shared preprocessing and loading interface for three tomato
point-cloud datasets:

| Dataset | Selection value | Configuration | RGB |
| --- | --- | --- | --- |
| TomatoWUR v3 | `tomatowur` | [tomatowur_v3.yaml](configs/data/tomatowur_v3.yaml) | Available |
| TomatoPGT v1 | `tomatopgt` | [tomatopgt_v1.yaml](configs/data/tomatopgt_v1.yaml) | Available |
| Pheno4D Tomato | `pheno4d` | [pheno4d_tomato.yaml](configs/data/pheno4d_tomato.yaml) | Unavailable; represented explicitly |

Use `combined` to select the union of the source datasets. Raw datasets remain
outside the Docker image and are read in place. Their default locations are
`data/TomatoWUR`, `data/TomatoPGT_v1.0`, and `data/Pheno4D`.

Each processed plant provides a full cloud and two derived partial views:

- `full`: the complete processed input cloud.
- `top_down`: a fixed view looking along −Z.
- `side`: a fixed view from +Y looking along −Y.

Selected views share the same full skeleton target. Coordinates use metres and
Z up, with the inverse source transform retained in metadata. Pheno4D's source
units and missing RGB are handled by its adapter.

Source-plant identities and train/validation/test splits are preserved, including
across repeated scans and derived views. Validation selects checkpoints; test
results are reserved for held-out evaluation. The processed manifest records
source membership and split sizes.

## Getting started with Docker

The repository uses Docker Compose for preprocessing, training, evaluation, and
visualisation. Run commands from the repository root. GPU training requires a
compatible NVIDIA driver and NVIDIA Container Toolkit; raw data and outputs are
mounted into the containers rather than copied into the image.

Run `make` or `make help` to see the command catalogue for data preparation,
Stages 1 and 2, and tests.

### Build and check the environment

```bash
docker compose -f docker/docker-compose.yml build train preprocess

docker compose -f docker/docker-compose.yml run --rm train \
  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The CUDA check should report `True` on the training host. See
[docker/docker-compose.yml](docker/docker-compose.yml) for services and mounts.

### Prepare and inspect the data

Place the source datasets at their configured paths, then run the adapters for
the sources you intend to use:

```bash
make data-prepare-tomatowur
make data-prepare-tomatopgt
make data-prepare-pheno4d
make data-visualize DATASET_VIS_COUNT=3
```

The adapters write a shared `data/dataset/manifest.json` and globally numbered
plant directories containing full clouds, derived views, and targets. Unchanged
completed instances are skipped on reruns. To generate partial views from
existing full caches:

```bash
make data-generate-top-down
make data-generate-side
```

These Makefile targets run in the Compose `preprocess` service. See
[data contracts](docs/DATA.md) and the source configurations for annotation and
conversion details.

## Stage 1: point cloud encoding

Stage 1 learns a representation of the observed plant and predicts semantic
classes, skeleton probabilities, offsets towards centrelines, and junction
probabilities. Its features and predictions provide conditioning for subsequent
skeleton reconstruction.

Supported backbones are **KPConvX** (`kpconvx`, the default), **PointNeXt**
(`pointnext`), and **Sonata PTv3** (`sonata_ptv3`). Run
`make stage1-prepare-models` before using Sonata to prepare its pinned pretrained
checkpoint.

The standard training command uses KPConvX, the combined dataset, and all three
views:

```bash
make stage1-train
```

Checkpoints are written to `outputs/encoder/combined/kpconvx/`. Set
`STAGE1_EPOCHS` and `STAGE1_TRAIN_OUTPUT` to configure this run. A direct Docker
command provides dataset, view, and encoder selection; for example:

```bash
docker compose -f docker/docker-compose.yml run --rm train \
  python -m tomato_recon.train.train_encoder --config-name encoder \
  model.encoder.name=kpconvx data.dataset=tomatowur \
  'data.pcl_types=[top_down]' \
  output.dir=outputs/encoder/tomatowur/kpconvx/top_down
```

Stage 1 accepts any nonempty combination of `full`, `top_down`, and `side`.
Use distinct output directories for different configurations. To inspect the
standard checkpoint's held-out predictions:

```bash
make stage1-visualize-test
```

The Stage 1 experiment workflows compare backbones, view combinations, and
cross-dataset generalisation:

```bash
make stage1-compare-backbones
make stage1-compare-views
make stage1-compare-datasets
```

Ablation 2 uses the validation-selected architecture from Ablation 1. See
[training and evaluation](docs/TRAINING.md) for experiment configuration,
checkpoint resume, metrics, and visualisation options.

## Stage 2: structural skeleton reconstruction

EA-SLF learns a latent representation from complete training skeletons. A
deterministic predictor maps Stage 1 point and global features into that latent
space. The conditional flow starts from a sampled latent state and refines it
before decoding a rooted skeleton. Learned uncertainty can guide the size of the
refinement. Whether this improves occluded branch recovery is an experimental
question.

```bash
make stage2-train-ae STAGE2_DATASET=tomatowur
make stage2-train-predictor STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down \
  STAGE2_ENCODER_CHECKPOINT=outputs/encoder/combined/kpconvx/best.ckpt
make stage2-train-uncertainty STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down
make stage2-train-flow STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down
make stage2-evaluate STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down
make stage2-visualize STAGE2_DATASET=tomatowur STAGE2_PCL_TYPES=top_down
make check-smoke-stage2
```

The default workflow uses each phase's validation-selected checkpoint. See the
[Stage 2 training guide](docs/TRAINING.md#7-train-stage-2) for explicit checkpoint
paths, ablations, evaluation, and target-free inference.

## Configuration and reproducibility

Configuration starts with [configs/config.yaml](configs/config.yaml), then merges
stage-specific YAML and command-line overrides. The main configuration locations
are:

| Area | Location |
| --- | --- |
| Dataset preparation and source selection | `configs/data/` |
| Stage 1 encoders | `configs/encoder/` |
| Stage 2 skeleton reconstruction | `configs/stage2/default.yaml` |
| Biological graph model | `configs/graph/` |
| Parametric organs | `configs/parametric/` |
| Joint geometry/alignment experiments | `configs/experiment/` |

Training records resolved configurations, checkpoint provenance, dataset
compatibility, and validation metrics. Resume uses `--resume PATH` at the Python
entry point; Makefile variables differ by workflow and are documented in the
training guides. Keep preprocessing and checkpoint compatibility intact, use
separate experiment directories, and select models using validation data.

The current Python package and CLI retain the names `tomato_recon` and
`tomato-recon`. These are implementation entry points within the PhytoDiff project.

## Repository layout

```text
configs/                 Dataset, model, and experiment configurations
src/tomato_recon/
  data/                  Source adapters, preprocessing, views, and shared schemas
  models/encoders/       Stage 1 backbones and prediction heads
  models/stage2/         Structural latents, conditional flow, and skeleton decoding
  models/graph/          Biological graph components
  models/parametric/     Parametric organ components
  geometry/              Curves, tubes, leaves, and other geometry utilities
  train/                 Stage-specific training entry points
  evaluation/            Geometry, skeleton, graph, and trait metrics
  export/                Graph, PLY, and USD export utilities
scripts/                 Data preparation, experiments, evaluation, and previews
tests/                   Unit/integration tests and synthetic fixtures
docs/                    Pipeline overview and technical documentation
data/                    External raw datasets and processed caches
outputs/                 Checkpoints, reports, and visualisations
```

## Tests

Run the test suite in the Docker development image:

```bash
make check-tests
```

Tests cover dataset and view contracts, Stage 1 predictions and checkpoint
compatibility, the Stage 2 training and inference workflow, and the graph,
geometry, and export components.

## Documentation

- [Training and execution](docs/TRAINING.md)
- [Dataset preparation and contracts](docs/DATA.md)
- [Model and checkpoint contracts](docs/MODEL_CONTRACTS.md)
- [USD export](docs/USD_EXPORT.md)

## License and attribution

See [LICENSE](LICENSE) for the project license and the [KPConvX](third_party/kpconvx/UPSTREAM.md)
and [Sonata](third_party/sonata/UPSTREAM.md) notices for upstream code attribution.
Dataset access and reuse remain subject to each source dataset's terms.
