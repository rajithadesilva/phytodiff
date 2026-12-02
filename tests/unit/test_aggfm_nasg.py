from dataclasses import replace

import pytest
import torch
from omegaconf import OmegaConf

from tests.fixtures.aggfm import tiny_config
from tomato_recon.data.aggfm import AGGFMInput
from tomato_recon.data.schemas import EncoderOutput, PlantGraph
from tomato_recon.evaluation.aggfm import aggregate, seed_metrics
from tomato_recon.models.flow_matching.axial import soft_coverage
from tomato_recon.models.flow_matching.axial_supervision import (
    axial_losses,
    axial_targets,
    interpolate_axis,
    main_stem_chain,
    observed_coverage,
    observed_stem_coverage,
)
from tomato_recon.models.flow_matching.losses import training_loss
from tomato_recon.models.flow_matching.runtime import (
    create_model,
    create_stage1,
    load_checkpoint,
    load_runtime,
    predict,
    save_checkpoint,
)
from tomato_recon.models.flow_matching.seeds import SeedType, retain_observed
from tomato_recon.models.flow_matching.topology import decode


def config(mode, **settings):
    options = {"mode": mode, "max_axial_queries": 4, **settings}
    overrides = [f"model.aggfm.seeds.{key}={value}" for key, value in options.items()]
    return tiny_config(*overrides)


def stem_points(height=0.3, count=4):
    xyz = torch.zeros(count, 3)
    xyz[:, 2] = torch.linspace(0, height, count)
    return xyz


def data_for_stem(xyz):
    count = len(xyz)
    return AGGFMInput(
        "plant", "tomatowur", "full", xyz.clone(), torch.zeros_like(xyz), torch.zeros_like(xyz), False, {},
        xyz, torch.arange(count) - 1, torch.zeros(count, dtype=torch.long),
        torch.tensor([0] + [1] * (count - 2) + [3]),
    )


def encoder_output(xyz, *, visible=True):
    count = len(xyz)
    semantic = torch.full((1, count, 5), -120.0)
    semantic[:, :, 2 if visible else 1] = 10
    return EncoderOutput(
        xyz[None], torch.arange(count * 16).float().reshape(1, count, 16) / (count * 16),
        [], torch.linspace(-1, 1, 24)[None], semantic, xyz.new_full((1, count, 1), 10.0),
        xyz.new_zeros((1, count, 3)), xyz.new_full((1, count, 1), -10.0),
    )


@torch.no_grad()
def straight_initialization(model):
    for head in (model.axial.extent_head, model.axial.displacement):
        head[-1].weight.zero_()
        head[-1].bias.zero_()


def test_default_observed_only_matches_legacy_model_and_loss():
    torch.manual_seed(4)
    cfg = tiny_config()
    legacy = OmegaConf.to_container(cfg.model.aggfm, resolve=True)
    del legacy["seeds"]
    for key in ("axis", "extent", "necessity", "necessity_count"):
        del legacy["loss"][key]
    legacy_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    legacy_cfg.model.aggfm = legacy
    model, legacy_model = create_model(cfg), create_model(legacy_cfg)
    legacy_model.load_state_dict(model.state_dict(), strict=True)
    xyz = stem_points(count=20)
    data = data_for_stem(stem_points())
    observed, memory = model.condition(encoder_output(xyz))
    baseline, legacy_memory = legacy_model.condition(encoder_output(xyz))
    assert observed.axial is None
    assert observed.provenance.unique().tolist() == [SeedType.OBSERVED]
    assert len(observed.state) == cfg.data.max_nodes
    for key in ("state", "features", "organ_logits", "structure"):
        torch.testing.assert_close(getattr(observed, key), getattr(baseline, key), atol=0, rtol=0)
    torch.testing.assert_close(memory, legacy_memory, atol=0, rtol=0)
    current, _ = training_loss(model, observed, memory, data, cfg.model.aggfm, time=0.5)
    old, _ = training_loss(legacy_model, baseline, legacy_memory, data, legacy_cfg.model.aggfm, time=0.5)
    torch.testing.assert_close(current, old, atol=0, rtol=0)


@pytest.mark.parametrize("fixed_count", [0, 1, 3, 4])
def test_fixed_budget_and_insufficient_distinct_observed_points(fixed_count):
    cfg = config("fixed_axial", fixed_axial_count=fixed_count, necessity_threshold=1.0)
    model = create_model(cfg)
    seeds, _ = model.condition(encoder_output(stem_points(count=30), visible=False))
    assert len(seeds.provisional.state) == 16
    assert len(seeds.state) == 16
    assert int(seeds.axial.active.sum()) == fixed_count
    assert seeds.provenance.tolist() == [SeedType.OBSERVED] * (16 - fixed_count) + [SeedType.AXIAL_LATENT] * fixed_count
    if fixed_count > 1:
        assert seeds.axial.active[0] and seeds.axial.active[-1]
    if fixed_count == 3:
        assert seeds.axial.active.tolist() == [True, False, True, True]
    short, _ = model.condition(encoder_output(torch.zeros(12, 3), visible=False))
    assert len(short.provisional.state) == 1
    assert len(short.state) == 1 + fixed_count
    assert short.axial.xyz.isfinite().all()
    assert short.axial.xyz[:, 2].diff().gt(0).all()


@pytest.mark.parametrize("activation", ["coverage", "learned"])
def test_adaptive_budget_varies_per_plant_with_visible_stem(activation):
    cfg = config("adaptive_axial", activation=activation)
    model = create_model(cfg)
    straight_initialization(model)
    with torch.no_grad():
        first, _, last = model.axial.necessity_head
        first.weight.zero_()
        first.bias.zero_()
        last.weight.zero_()
        last.bias.fill_(2.0)
        first.weight[0, cfg.model.aggfm.hidden_dim] = 2.0  # soft coverage
        last.weight[0, 0] = -4.0
    xyz = stem_points()
    visible, _ = model.condition(encoder_output(xyz))
    missing, _ = model.condition(encoder_output(xyz, visible=False))
    assert not visible.axial.active.any()
    assert missing.axial.active.all()
    assert visible.axial.coverage.min() > 0.99
    assert missing.axial.coverage.max() == 0
    assert len(visible.state) == 4 and len(missing.state) == 8
    partial_input = encoder_output(xyz)
    partial_input.semantic_logits[0, 2:] = encoder_output(xyz, visible=False).semantic_logits[0, 2:]
    partial, _ = model.condition(partial_input)
    assert partial.axial.active.tolist() == [False, False, True, True]


def test_adaptive_all_axial_budget_and_explicit_observed_cap():
    cfg = tiny_config("model.aggfm.seeds.mode=adaptive_axial", "model.aggfm.seeds.max_axial_queries=16",
                      "model.aggfm.seeds.necessity_threshold=0.0", "model.aggfm.observed_seeds=5")
    seeds, _ = create_model(cfg).condition(encoder_output(stem_points(count=20)))
    assert len(seeds.provisional.state) == 5
    assert seeds.provenance.tolist() == [SeedType.AXIAL_LATENT] * 16
    assert len(seeds.stem_confidence) == 0
    cfg.model.aggfm.seeds.necessity_threshold = 1.0
    seeds, _ = create_model(cfg).condition(encoder_output(stem_points(count=20)))
    assert len(seeds.state) == 5


def test_observed_reduction_protects_supported_stem_and_junctions():
    model = create_model(tiny_config())
    seeds, _ = model.condition(encoder_output(stem_points(count=20), visible=False))
    seeds.stem_confidence[-3:-1] = 0.9
    seeds.junction_confidence[-1] = 0.9
    kept = retain_observed(seeds, 4, radius=0.001, confidence=0.5)
    assert kept.tolist() == [0, 13, 14, 15]


def test_generator_supports_variable_height_lean_and_curvature():
    cfg = config("fixed_axial")
    model = create_model(cfg)
    straight_initialization(model)
    with torch.no_grad():
        axial = model.axial
        for module in (axial.global_projection, axial.height_embedding, axial.cross_attention, axial.self_attention):
            for param in module.parameters():
                param.zero_()
        axial.queries.weight.zero_()
        axial.queries.weight[:, :2] = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [-1., 0.]])
        axial.displacement[0].weight.zero_()
        axial.displacement[0].bias.zero_()
        axial.displacement[0].weight[:2, :2] = torch.eye(2)
        axial.displacement[-1].weight[:, :2] = torch.eye(2)
    short, _ = model.condition(encoder_output(stem_points(height=0.2)))
    tall, _ = model.condition(encoder_output(stem_points(height=0.8)))
    assert tall.axial.extent > 3.9 * short.axial.extent
    differences = tall.axial.xyz.diff(dim=0)
    assert differences[:, 2].gt(0).all()
    torch.testing.assert_close(differences[:, 2], tall.axial.extent.expand(3) / 3)
    assert (differences[:, :2].norm(dim=-1) > 0).all()
    assert torch.linalg.cross(differences[0], differences[1]).norm() > 0.01


def test_coverage_is_differentiable_and_handles_empty_or_non_stem_evidence():
    xyz = torch.tensor([[0.01, 0., 0.]], requires_grad=True)
    observed = torch.tensor([[0., 0., 0.], [0.01, 0., 0.]])
    weights = torch.tensor([0.8, 0.0], requires_grad=True)
    coverage, nearest = soft_coverage(xyz, observed, weights, 0.01)
    torch.testing.assert_close(coverage, 0.8 * torch.exp(torch.tensor([-0.5])))
    torch.testing.assert_close(nearest, torch.zeros(1))
    coverage.sum().backward()
    assert xyz.grad[0, 0] < 0 and weights.grad[0] > 0
    empty, fallback = soft_coverage(xyz, observed[:0], weights[:0], 0.01)
    torch.testing.assert_close(empty, torch.zeros(1))
    torch.testing.assert_close(fallback, torch.tensor([0.04]))


def test_necessity_targets_use_one_to_one_spatial_and_height_matches():
    cfg = config("adaptive_axial").model.aggfm.seeds
    xyz = stem_points(height=0.06)
    stem = main_stem_chain(data_for_stem(xyz))
    height = torch.linspace(0, 1, 4)
    observed_xyz = torch.tensor([[0., 0., -0.005], [0., 0., 0.010],
                                 [0., 0., 0.040], [0., 0., 0.160]])
    conf = torch.tensor([0.9, 0.9, 0.1, 0.9])
    covered = observed_coverage(observed_xyz, conf, stem.xyz, cfg)
    assert covered.tolist() == [True, True, False, False]
    assert axial_targets(stem, covered, height).necessity.tolist() == [0., 0., 1., 1.]
    assert not axial_targets(stem, torch.ones(4, dtype=torch.bool), height).necessity.any()
    single = observed_coverage(observed_xyz[:1], conf[:1], stem.xyz, cfg)
    assert int(single.sum()) == 1


def test_connected_stem_interpolation_and_annotation_masks():
    xyz = torch.tensor([[0., 0., 0.], [0.1, 0., 0.12], [0.2, 0., 0.06],
                        [0.3, 0., 0.18], [0.4, 0., 0.24]])
    data = data_for_stem(xyz)
    # Permute array order while retaining the annotated parent hierarchy.
    order = torch.tensor([4, 2, 1, 3, 0])
    parent = data.target_parent[order]
    permuted = replace(data, target_xyz=xyz[order], target_parent=torch.where(parent < 0, -1, order.argsort()[parent]),
                       topology_role=data.topology_role[order])
    stem = main_stem_chain(permuted)
    torch.testing.assert_close(stem.xyz, xyz)
    targets, valid = interpolate_axis(stem, torch.tensor([0., 0.375, 0.875, 1.]))
    assert valid.tolist() == [True, False, True, True]
    torch.testing.assert_close(targets[2], torch.tensor([0.35, 0., 0.21]))

    flat_xyz = xyz.clone()
    flat_xyz[:, 2] = torch.tensor([0., 0.12, 0.12, 0.18, 0.24])
    flat = main_stem_chain(data_for_stem(flat_xyz))
    assert not interpolate_axis(flat, torch.tensor([0.5]))[1].item()
    flat_xyz[2] = flat_xyz[1]
    duplicate = main_stem_chain(data_for_stem(flat_xyz))
    assert len(duplicate.xyz) == 4
    assert interpolate_axis(duplicate, torch.tensor([0.5]))[1].item()

    partial = replace(data, organ_type=torch.tensor([0, 0, 4, 0, 0]))
    forked = replace(data, target_parent=torch.tensor([-1, 0, 0, 2, 3]))
    missing = replace(data, organ_type=None)
    degenerate = replace(data, target_xyz=torch.zeros_like(xyz))
    truncated = replace(data_for_stem(xyz[:2]), topology_role=torch.tensor([0, 1]))
    for annotated, count in ((partial, 2), (forked, 1), (missing, 0), (degenerate, 1), (truncated, 2)):
        extracted = main_stem_chain(annotated)
        assert len(extracted.xyz) == count and extracted.extent is None
        assert not axial_targets(extracted, torch.zeros(count, dtype=torch.bool), torch.linspace(0, 1, 4)).valid.any()


def test_auxiliary_gradients_remain_finite_with_no_active_axial_seeds():
    torch.manual_seed(12)
    cfg = config("adaptive_axial", necessity_threshold=1.0)
    cfg.model.aggfm.loss.necessity_count = 0.25
    cfg.model.aggfm.seeds.necessity_positive_weight = 2.0
    model = create_model(cfg)
    data = data_for_stem(stem_points())
    seeds, memory = model.condition(encoder_output(stem_points(count=18), visible=False))
    assert not seeds.axial.active.any()
    losses, _ = training_loss(model, seeds, memory, data, cfg.model.aggfm, time=0.4)
    settings = cfg.model.aggfm.loss
    expected = sum(settings[k] * losses[k] for k in (
        "flow", "exist", "parent", "role", "geom", "edge_vector", "curvature",
        "axis", "extent", "necessity", "necessity_count",
    ))
    torch.testing.assert_close(losses["loss"], expected)
    for term, module in (("axis", model.axial.displacement), ("extent", model.axial.extent_head),
                         ("necessity", model.axial.necessity_head), ("necessity_count", model.axial.necessity_head)):
        grad, = torch.autograd.grad(losses[term], module[-1].weight, retain_graph=True)
        assert grad.isfinite().all() and grad.abs().sum() > 0
    losses["loss"].backward()
    for module in (model.axial.queries, model.axial.global_projection, model.axial.height_embedding,
                   model.axial.cross_attention, model.axial.self_attention):
        parameters = list(module.parameters())
        assert all(p.grad is not None and p.grad.isfinite().all() for p in parameters)
        assert sum(p.grad.abs().sum() for p in parameters) > 0
    masked, _ = axial_losses(seeds, replace(data, organ_type=None), cfg.model.aggfm)
    assert all(value.item() == 0 and value.requires_grad for value in masked.values())


def test_active_axial_seeds_use_shared_supervision_and_diagnostics():
    cfg = config("fixed_axial")
    model = create_model(cfg)
    straight_initialization(model)
    data = data_for_stem(stem_points())
    with torch.no_grad():
        model.axial.organ_head.weight.zero_()
        model.axial.organ_head.bias[0] = 10.
    seeds, memory = model.condition(encoder_output(data.target_xyz, visible=False))
    losses, match = training_loss(model, seeds, memory, data, cfg.model.aggfm, time=0.5)
    assert match["matched"] == 4
    losses["loss"].backward()
    for head in (model.axial.organ_head, model.axial.structure_head, model.axial.existence_head,
                 model.seed_type_embedding):
        assert head.weight.grad.isfinite().all() and head.weight.grad.abs().sum() > 0
    state = seeds.state.detach().clone()
    state[:, 3] = 10.
    heads = model(state, torch.tensor(1.), seeds, memory)
    prediction = decode(state, heads, data.plant_id, cfg.inference, seed_provenance=seeds.provenance)
    metrics = seed_metrics(seeds, prediction, data, cfg.model.aggfm)
    assert metrics["matched_axial_latent_count"] == 4
    assert metrics["survival_rate_axial_latent"] == 1
    assert metrics["initial_main_stem_coverage"] == 1
    assert metrics["gt_main_stem_node_recall"] == 1
    assert metrics["matched_edge_coverage"] == metrics["matched_triplet_coverage"] == 1
    assert len(metrics["necessity_probabilities"]) == 4
    aggregated = aggregate([metrics, {"retained_observed_seeds": 8, "survival_rate_axial_latent": None}])
    assert aggregated["retained_observed_seeds"] == 6
    assert aggregated["survival_rate_axial_latent"] == 1


def test_coverage_diagnostics_compare_provisional_and_reduced_observed_pools():
    cfg = tiny_config("model.aggfm.seeds.mode=fixed_axial", "model.aggfm.seeds.max_axial_queries=16")
    data = data_for_stem(stem_points())
    seeds, _ = create_model(cfg).condition(encoder_output(data.xyz))
    _, coverage = observed_stem_coverage(seeds, main_stem_chain(data), cfg.model.aggfm.seeds)
    assert coverage["observed_stem_coverage_before"] == 1
    assert coverage["observed_stem_coverage_after"] == 0


def test_deterministic_target_free_inference_and_graph_provenance():
    torch.manual_seed(9)
    cfg = config("adaptive_axial", necessity_threshold=0.0)
    cfg.inference.min_nodes = 16
    model = create_model(cfg)
    encoder, _ = create_stage1(cfg, "cpu", source=False)
    data = data_for_stem(stem_points(count=14))
    frames = []
    p, seeds = predict(model, encoder, data.points_only(), cfg, on_step=lambda _, t, state: frames.append(state))
    poisoned = replace(data, target_xyz=data.target_xyz * float("nan"), target_parent=data.target_parent + 999,
                       organ_type=data.organ_type + 999, topology_role=data.topology_role + 999, view="top_down")
    q, repeated = predict(model, encoder, poisoned, cfg)
    torch.testing.assert_close(seeds.state, frames[0], atol=0, rtol=0)
    torch.testing.assert_close(p.node_xyz, frames[-1][p.source_slots, :3], atol=0, rtol=0)
    torch.testing.assert_close(seeds.axial.xyz, repeated.axial.xyz, atol=0, rtol=0)
    torch.testing.assert_close(seeds.axial.active, repeated.axial.active)
    torch.testing.assert_close(p.node_xyz, q.node_xyz, atol=0, rtol=0)
    torch.testing.assert_close(p.parent_index, q.parent_index)
    graph = PlantGraph.from_dict(p.graph.to_dict())
    assert {node.seed_provenance for node in graph.nodes} == {"observed", "axial_latent"}
    for node in graph.nodes:
        kind = SeedType(int(seeds.provenance[node.source_slot]))
        assert node.seed_provenance == kind.name.lower()
        assert node.visibility == ("observed" if kind == SeedType.OBSERVED else "inferred_unknown")


def test_legacy_warm_start_reports_new_weights_and_hybrid_resume_is_strict(tmp_path, caplog):
    cfg = tiny_config()
    observed = create_model(cfg)
    encoder, _ = create_stage1(cfg, "cpu", source=False)
    legacy = tmp_path / "legacy.ckpt"
    save_checkpoint(legacy, observed, encoder, None, cfg, 0, {}, "a" * 64, {})
    payload = torch.load(legacy, weights_only=False)
    saved = payload["config"]["model"]["aggfm"]
    del saved["seeds"]
    for key in ("axis", "extent", "necessity", "necessity_count"):
        del saved["loss"][key]
    torch.save(payload, legacy)
    loaded, *_ = load_runtime(legacy, device=torch.device("cpu"))
    torch.testing.assert_close(loaded.state_dict(), observed.state_dict())

    hybrid_cfg = config("adaptive_axial")
    hybrid = create_model(hybrid_cfg)
    initial = {key: value.clone() for key, value in hybrid.state_dict().items()
               if key not in payload["model_state"]}
    load_checkpoint(legacy, hybrid, encoder, hybrid_cfg, warm_start=True)
    for key, value in hybrid.state_dict().items():
        if key in initial:
            assert key in caplog.text
            torch.testing.assert_close(value, initial[key])
        else:
            torch.testing.assert_close(value, observed.state_dict()[key])
    bad = {**payload, "model_state": {**payload["model_state"], "field.velocity.weight": torch.zeros(2)}}
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_checkpoint(legacy, hybrid, encoder, hybrid_cfg, warm_start=True, payload=bad)
    with pytest.raises(ValueError, match="configuration mismatch"):
        load_checkpoint(legacy, hybrid, encoder, hybrid_cfg, resume=True)

    checkpoint = tmp_path / "hybrid.ckpt"
    save_checkpoint(checkpoint, hybrid, encoder, None, hybrid_cfg, 0, {}, "a" * 64, {})
    load_checkpoint(checkpoint, hybrid, encoder, hybrid_cfg, resume=True)
    hybrid_cfg.model.aggfm.loss.necessity = 0.7
    with pytest.raises(ValueError, match="configuration mismatch"):
        load_checkpoint(checkpoint, hybrid, encoder, hybrid_cfg, resume=True)


@pytest.mark.parametrize("settings", [
    {"mode": "wrong"}, {"activation": "wrong"}, {"max_axial_queries": 1}, {"max_axial_queries": 17},
    {"max_axial_queries": 4.5}, {"fixed_axial_count": -1}, {"fixed_axial_count": 5},
    {"necessity_threshold": 1.1}, {"coverage_sigma_m": 0.0}, {"coverage_sigma_m": ".inf"},
    {"coverage_match_radius_m": -0.02},
    {"coverage_confidence_threshold": -0.1}, {"stem_prior_strength": -1.0},
    {"height_attention_bias": -1.0}, {"necessity_positive_weight": 0.0},
])
def test_rejects_invalid_axial_settings(settings):
    settings = {"mode": "adaptive_axial", **settings}
    with pytest.raises(ValueError, match="AG-GFM"):
        config(**settings)


@pytest.mark.parametrize("weight", ["axis=-0.1", "extent=.nan", "necessity=-0.1", "necessity_count=.inf"])
def test_rejects_invalid_axial_loss_weights(weight):
    with pytest.raises(ValueError, match="loss weights"):
        tiny_config(f"model.aggfm.loss.{weight}")
