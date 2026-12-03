# PhytoDiff workflow commands. Run `make help` for the command catalogue.
.DEFAULT_GOAL := help

# -----------------------------------------------------------------------------
# Docker commands
# -----------------------------------------------------------------------------
DOCKER_COMPOSE ?= docker compose -f docker/docker-compose.yml
TRAIN_RUN = $(DOCKER_COMPOSE) run --rm train
PREPROCESS_RUN = $(DOCKER_COMPOSE) run --rm \
	-e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 preprocess

# -----------------------------------------------------------------------------
# Data preparation and visualisation
# -----------------------------------------------------------------------------
DATASET_ROOT ?= data/dataset
TOP_DOWN_OCCLUSION_RADIUS_M ?= 0.003
TOP_DOWN_DEPTH_TOLERANCE_M ?= 0.001
SIDE_OCCLUSION_RADIUS_M ?= 0.003
SIDE_DEPTH_TOLERANCE_M ?= 0.001
DATASET_VIS_OUTPUT ?= outputs/dataset_preview
DATASET_VIS_COUNT ?= 0
DATASET_VIS_AZIMUTH_DEG ?= 35
DATASET_VIS_ELEVATION_DEG ?= 15

# -----------------------------------------------------------------------------
# Stage 1: encoder training and visualisation
# -----------------------------------------------------------------------------
STAGE1_PROCESSED_ROOT ?= data/dataset
STAGE1_TRAIN_OUTPUT ?= outputs/encoder/combined/kpconvx
STAGE1_CHECKPOINT ?= $(STAGE1_TRAIN_OUTPUT)/best.ckpt
STAGE1_TRAIN_RESUME ?=
STAGE1_EPOCHS ?= 50
STAGE1_ABLATION_BATCH_SIZE ?= 1
# Ordered, space-separated views for Stage 1 visualisation.
STAGE1_PCL_TYPES ?= full top_down side
STAGE1_VIS_OUTPUT ?= $(STAGE1_TRAIN_OUTPUT)/test_visualizations$(if $(filter 1,$(words $(STAGE1_PCL_TYPES))),$(if $(filter full,$(STAGE1_PCL_TYPES)),,_$(firstword $(STAGE1_PCL_TYPES))),)

# Stage 1 comparison experiments. Variable names remain compatible with old runs.
STAGE1_ABLATION1_OUTPUT ?= outputs/stage1_ablation_1
STAGE1_ABLATION1_DATASET ?= combined
STAGE1_ABLATION1_PCL_TYPES ?= full top_down side
STAGE1_ABLATION1_RESUME ?=
STAGE1_ABLATION2_OUTPUT ?= outputs/stage1_ablation_2
STAGE1_ABLATION2_ABLATION1_OUTPUT ?= $(STAGE1_ABLATION1_OUTPUT)
STAGE1_ABLATION2_RESUME ?=
STAGE1_ABLATION3_OUTPUT ?= outputs/stage1_ablation_3
STAGE1_ABLATION3_RESUME ?=

.PHONY: help docker-build install-local
.PHONY: data-prepare-tomatowur data-prepare-tomatopgt data-prepare-pheno4d
.PHONY: data-generate-top-down data-generate-side data-visualize
.PHONY: stage1-prepare-models stage1-train stage1-visualize-test
.PHONY: stage1-compare-backbones stage1-compare-views stage1-compare-datasets
.PHONY: check-tests
.PHONY: check-tests-local data-prepare-tomatowur-local

help: ## Show available workflows and common options (default).
	@awk 'BEGIN { printf "PhytoDiff workflow commands\nUsage: make <command> [VARIABLE=value ...]\n" } /^## / { printf "\n%s\n", substr($$0, 4) } /^[a-zA-Z0-9_-]+:.*## / { split($$0, entry, ":.*## "); printf "  %-36s %s\n", entry[1], entry[2] } END { printf "\nExample:\n  make stage1-train\n\nSee README.md and docs/TRAINING.md for workflow details.\n" }' $(MAKEFILE_LIST)

## Environment

docker-build: ## Build the Docker training/development image.
	$(DOCKER_COMPOSE) build train

## Data preparation and inspection (Docker)

data-prepare-tomatowur: ## Prepare TomatoWUR caches and derived views.
	$(PREPROCESS_RUN) python scripts/prepare_tomatowur.py --config configs/data/tomatowur_v3.yaml

data-prepare-tomatopgt: ## Prepare TomatoPGT caches and derived views.
	$(PREPROCESS_RUN) python scripts/prepare_tomatopgt.py --config configs/data/tomatopgt_v1.yaml

data-prepare-pheno4d: ## Prepare Pheno4D tomato caches and derived views.
	$(PREPROCESS_RUN) python scripts/prepare_pheno4d.py --config configs/data/pheno4d_tomato.yaml

data-generate-top-down: ## Generate/refresh top-down views from full caches.
	$(PREPROCESS_RUN) python -u scripts/generate_top_down.py "$(DATASET_ROOT)" \
		--occlusion-radius-m "$(TOP_DOWN_OCCLUSION_RADIUS_M)" \
		--depth-tolerance-m "$(TOP_DOWN_DEPTH_TOLERANCE_M)"

data-generate-side: ## Generate/refresh side views from full caches.
	$(PREPROCESS_RUN) python -u scripts/generate_side.py "$(DATASET_ROOT)" \
		--occlusion-radius-m "$(SIDE_OCCLUSION_RADIUS_M)" \
		--depth-tolerance-m "$(SIDE_DEPTH_TOLERANCE_M)"

data-visualize: ## Preview processed point clouds, views and targets.
	$(PREPROCESS_RUN) python -u scripts/visualize_dataset.py "$(DATASET_ROOT)" \
		--count "$(DATASET_VIS_COUNT)" --output "$(DATASET_VIS_OUTPUT)" \
		--azimuth-deg "$(DATASET_VIS_AZIMUTH_DEG)" \
		--elevation-deg "$(DATASET_VIS_ELEVATION_DEG)"

## Stage 1: point cloud encoding (Docker)

stage1-prepare-models: ## Prepare pinned pretrained assets for the encoders.
	$(TRAIN_RUN) python -u scripts/prepare_stage1_models.py

stage1-train: ## Train KPConvX on the combined dataset with all views.
	$(TRAIN_RUN) python -u -m tomato_recon.train.train_encoder --config-name encoder \
		data.dataset=combined data.pcl_types=[full,top_down,side] \
		output.dir=$(STAGE1_TRAIN_OUTPUT) trainer.max_epochs=$(STAGE1_EPOCHS) \
		trainer.batch_size=$(STAGE1_ABLATION_BATCH_SIZE) $(STAGE1_TRAIN_RESUME)

stage1-visualize-test: ## Visualise the Stage 1 checkpoint on held-out plants.
	$(TRAIN_RUN) python scripts/visualize_encoder_predictions.py \
		--checkpoint $(STAGE1_CHECKPOINT) \
		--processed-root $(STAGE1_PROCESSED_ROOT) \
		--split test --dataset combined --count 0 \
		--pcl-types $(STAGE1_PCL_TYPES) \
		--output $(STAGE1_VIS_OUTPUT)

stage1-compare-backbones: ## Compare encoder architectures (Ablation 1).
	$(TRAIN_RUN) python -u scripts/run_stage1_ablation_1.py \
		--processed-root $(STAGE1_PROCESSED_ROOT) \
		--output $(STAGE1_ABLATION1_OUTPUT) \
		--dataset $(STAGE1_ABLATION1_DATASET) \
		--pcl-types $(STAGE1_ABLATION1_PCL_TYPES) \
		--max-epochs $(STAGE1_EPOCHS) \
		--batch-size $(STAGE1_ABLATION_BATCH_SIZE) $(STAGE1_ABLATION1_RESUME)

stage1-compare-views: ## Compare view combinations using the winning backbone (Ablation 2).
	$(TRAIN_RUN) python -u scripts/run_stage1_ablation_2.py \
		--processed-root $(STAGE1_PROCESSED_ROOT) \
		--ablation-1-output $(STAGE1_ABLATION2_ABLATION1_OUTPUT) \
		--output $(STAGE1_ABLATION2_OUTPUT) \
		--max-epochs $(STAGE1_EPOCHS) \
		--batch-size $(STAGE1_ABLATION_BATCH_SIZE) $(STAGE1_ABLATION2_RESUME)

stage1-compare-datasets: ## Compare training/evaluation datasets (Ablation 3).
	$(TRAIN_RUN) python -u scripts/run_stage1_ablation_3.py \
		--processed-root $(STAGE1_PROCESSED_ROOT) \
		--output $(STAGE1_ABLATION3_OUTPUT) \
		--max-epochs $(STAGE1_EPOCHS) \
		--batch-size $(STAGE1_ABLATION_BATCH_SIZE) $(STAGE1_ABLATION3_RESUME)

## Stage 2: evidence-adaptive structural latent flow (Docker)

STAGE2_MODEL ?= easlf
STAGE2_DATASET ?= combined
STAGE2_PCL_TYPES ?= full
STAGE2_PROCESSED_ROOT ?= $(DATASET_ROOT)
STAGE2_ENCODER_CHECKPOINT ?=
STAGE2_AE_CHECKPOINT ?=
STAGE2_PREDICTOR_CHECKPOINT ?=
STAGE2_CHECKPOINT ?=
STAGE2_FREEZE_STAGE1 ?= true
STAGE2_EPOCHS ?= 50
STAGE2_BATCH_SIZE ?= 1
STAGE2_LEARNING_RATE ?= 0.001
STAGE2_MAX_POINTS ?= 20000
STAGE2_MAX_NODES ?= 256
STAGE2_LATENT_TOKENS ?= 32
STAGE2_LATENT_DIM ?= 128
STAGE2_FLOW_STEPS ?= 20
STAGE2_FLOW_VARIANT ?= evidence_adaptive
STAGE2_RESUME ?=
STAGE2_OVERRIDES ?=
STAGE2_OUTPUT_ROOT ?= outputs/stage2
STAGE2_SPLIT ?= test
STAGE2_VIS_COUNT ?= 5

stage2_empty :=
stage2_space := $(stage2_empty) $(stage2_empty)
stage2_comma := ,
STAGE2_ARGS = "data.dataset=$(STAGE2_DATASET)" \
	"data.pcl_types=[$(subst $(stage2_space),$(stage2_comma),$(strip $(STAGE2_PCL_TYPES)))]" \
	"data.processed_root=$(STAGE2_PROCESSED_ROOT)" "paths.output_root=$(STAGE2_OUTPUT_ROOT)" \
	"stage2.model=$(STAGE2_MODEL)" "stage2.freeze_stage1=$(STAGE2_FREEZE_STAGE1)" \
	"data.max_points=$(STAGE2_MAX_POINTS)" "data.max_nodes=$(STAGE2_MAX_NODES)" \
	"stage2.autoencoder.latent_tokens=$(STAGE2_LATENT_TOKENS)" \
	"stage2.autoencoder.latent_dim=$(STAGE2_LATENT_DIM)" \
	"stage2.flow.variant=$(STAGE2_FLOW_VARIANT)" "stage2.flow.steps=$(STAGE2_FLOW_STEPS)" \
	"trainer.max_epochs=$(STAGE2_EPOCHS)" "trainer.batch_size=$(STAGE2_BATCH_SIZE)" \
	"trainer.learning_rate=$(STAGE2_LEARNING_RATE)" "stage2.evaluation.split=$(STAGE2_SPLIT)" \
	"stage2.evaluation.vis_count=$(STAGE2_VIS_COUNT)" \
	$(if $(STAGE2_ENCODER_CHECKPOINT),"stage2.encoder_checkpoint=$(STAGE2_ENCODER_CHECKPOINT)") \
	$(if $(STAGE2_AE_CHECKPOINT),"stage2.ae_checkpoint=$(STAGE2_AE_CHECKPOINT)") \
	$(if $(STAGE2_PREDICTOR_CHECKPOINT),"stage2.predictor_checkpoint=$(STAGE2_PREDICTOR_CHECKPOINT)") \
	$(if $(STAGE2_CHECKPOINT),"stage2.checkpoint=$(STAGE2_CHECKPOINT)")
STAGE2_TRAIN_RESUME = $(if $(STAGE2_RESUME),--resume "$(STAGE2_RESUME)")

.PHONY: stage2-train-ae stage2-train-predictor stage2-train-uncertainty stage2-train-flow
.PHONY: stage2-train stage2-evaluate stage2-infer stage2-visualize check-smoke-stage2

stage2-train-ae: ## Train the complete-skeleton structural autoencoder.
	$(TRAIN_RUN) python -u -m tomato_recon.stage2 train-ae $(STAGE2_ARGS) $(STAGE2_TRAIN_RESUME) $(STAGE2_OVERRIDES)

stage2-train-predictor: ## Train the deterministic observation-to-latent predictor.
	$(TRAIN_RUN) python -u -m tomato_recon.stage2 train-predictor $(STAGE2_ARGS) $(STAGE2_TRAIN_RESUME) $(STAGE2_OVERRIDES)

stage2-train-uncertainty: ## Calibrate the conditional latent source variance.
	$(TRAIN_RUN) python -u -m tomato_recon.stage2 train-uncertainty $(STAGE2_ARGS) $(STAGE2_TRAIN_RESUME) $(STAGE2_OVERRIDES)

stage2-train-flow: ## Train the selected latent-flow variant.
	$(TRAIN_RUN) python -u -m tomato_recon.stage2 train-flow $(STAGE2_ARGS) $(STAGE2_TRAIN_RESUME) $(STAGE2_OVERRIDES)

stage2-train: ## Train the phase selected by STAGE2_MODEL.
	$(TRAIN_RUN) python -u -m tomato_recon.stage2 train $(STAGE2_ARGS) $(STAGE2_TRAIN_RESUME) $(STAGE2_OVERRIDES)

stage2-evaluate: ## Evaluate a Stage 2 checkpoint by dataset and view.
	$(TRAIN_RUN) python -u -m tomato_recon.stage2 evaluate $(STAGE2_ARGS) $(STAGE2_OVERRIDES)

stage2-infer: ## Export Stage 2 predictions from processed views or an observation NPZ.
	$(TRAIN_RUN) python -u -m tomato_recon.stage2 infer $(STAGE2_ARGS) $(STAGE2_OVERRIDES)

stage2-visualize: ## Render held-out Stage 2 reconstructions and flow trajectories.
	$(TRAIN_RUN) python -u -m tomato_recon.stage2 visualize $(STAGE2_ARGS) $(STAGE2_OVERRIDES)

check-smoke-stage2: ## Run lightweight synthetic Stage 2 tests in Docker.
	$(TRAIN_RUN) python -m pytest -q tests/unit/test_stage2.py tests/integration/test_stage2.py

## Tests (Docker)

check-tests: ## Run the complete unit/integration suite in Docker.
	$(TRAIN_RUN) python -m pytest

## Optional local environment helpers

install-local: ## Install the development package in the host Python environment.
	python -m pip install -e ".[dev]"

check-tests-local: ## Run tests in an already configured host environment.
	python -m pytest

# The original `preprocess` command ran on the host; retain that behavior.
data-prepare-tomatowur-local:
	python scripts/prepare_tomatowur.py --config configs/data/tomatowur_v3.yaml

# -----------------------------------------------------------------------------
# Backwards-compatible command names. Keep old scripts and saved commands valid.
# Host helpers (install/test/preprocess) retain their original environment.
# -----------------------------------------------------------------------------
.PHONY: install test preprocess generate-top-down generate-side visualize-dataset
.PHONY: prepare-stage1-models train-stage1 visualize-stage1-test
.PHONY: stage1-ablation-1 stage1-ablation-2 stage1-ablation-3

install: install-local
test: check-tests-local
preprocess: data-prepare-tomatowur-local
generate-top-down: data-generate-top-down
generate-side: data-generate-side
visualize-dataset: data-visualize
prepare-stage1-models: stage1-prepare-models
train-stage1: stage1-train
visualize-stage1-test: stage1-visualize-test
stage1-ablation-1: stage1-compare-backbones
stage1-ablation-2: stage1-compare-views
stage1-ablation-3: stage1-compare-datasets
