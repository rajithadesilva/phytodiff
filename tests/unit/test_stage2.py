from __future__ import annotations

from itertools import product

import networkx as nx
import numpy as np
import pytest
import torch

from tomato_recon.data.collate import collate_plant_samples
from tomato_recon.data.processed import make_tiny_sample
from tomato_recon.models.encoders.base import PointEncoder
from tomato_recon.models.encoders.registry import create_backbone
from tomato_recon.models.stage2.autoencoder import GraphPrediction, Skeleton
from tomato_recon.models.stage2.graph_decode import decode_tree, maximum_tree
from tomato_recon.models.stage2.latent_flow import (
    FLOW_VARIANTS, UncertaintyHead, gaussian_nll, integrate, interpolate,
)
from tomato_recon.models.stage2.losses import graph_losses, match_nodes, observation_consistency
from tomato_recon.models.stage2.observation import LatentPredictor, Observation, Stage1Features
from tomato_recon.models.stage2.system import Stage2System


AE = {
    "max_nodes": 16,
    "ae": {"latent_tokens": 3, "latent_dim": 8, "hidden_dim": 16, "heads": 2, "layers": 1,
           "global_token": True, "topology": True, "anatomy_input": True,
           "junction": True, "anatomy_output": True},
}
PREDICTOR = {"hidden_dim": 16, "heads": 2, "layers": 1,
             "point_features": False, "global_features": False}
WEIGHTS = {key: 1.0 for key in (
    "chamfer", "coordinate", "existence", "cardinality", "parent", "root",
    "edge_vector", "junction", "organ", "role",
)}
UNCERTAINTY = {"hidden_dim": 8, "sigma_min": 0.03, "sigma_max": 1.2, "initial_sigma": 0.3}


def skeleton_batch():
    batch = collate_plant_samples([make_tiny_sample(), make_tiny_sample(seed=11)])
    # The second plant has a single root and a different number of valid nodes.
    batch.node_valid[1, 1:] = False
    return Skeleton.from_batch(batch)


def test_autoencoder_backward_cardinality_padding_and_permutation():
    torch.manual_seed(2)
    model = Stage2System(AE, "ae")
    graph = skeleton_batch()
    latent = model.encode_target(graph)
    assert latent.shape == (2, 4, 8)
    perm = torch.randperm(16)
    inv = perm.argsort()
    parents = graph.parent[:, perm]
    shuffled_parent = torch.where(parents >= 0, inv[parents], parents)
    shuffled = Skeleton(
        graph.xyz[:, perm], graph.valid[:, perm], shuffled_parent,
        graph.organ[:, perm], graph.role[:, perm],
    )
    shuffled.xyz[~shuffled.valid] = float("nan")
    shuffled.parent[~shuffled.valid] = 999
    shuffled.organ[~shuffled.valid] = -99
    shuffled.role[~shuffled.valid] = -99
    torch.testing.assert_close(model.encode_target(shuffled), latent)
    prediction = model.decode_latent(latent)
    losses = graph_losses(prediction, graph, WEIGHTS)
    shuffled_losses = graph_losses(prediction, shuffled, WEIGHTS)
    for key in losses:
        torch.testing.assert_close(losses[key], shuffled_losses[key])
    losses["graph"].backward()
    assert model.teacher.queries.grad.norm() > 0
    assert model.decoder.node_queries.grad.norm() > 0
    assert graph_losses(prediction, graph, dict.fromkeys(WEIGHTS, 0))["graph"] == 0


def test_hungarian_parent_remapping_uses_slots_and_geometric_matching():
    slots = torch.tensor([3, 0, 4, 2, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    permutation = slots.argsort()
    graph = skeleton_batch()
    xyz = graph.xyz[:, permutation].clone()
    xyz[:, 9:] = 100
    parent = torch.full((2, 16, 16), -15.0)
    parent.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    for child in graph.valid[0].nonzero().flatten():
        p = graph.parent[0, child]
        if p >= 0:
            parent[0, slots[child], slots[p]] = 15.0
    root = torch.full((2, 16), -15.0)
    root[:, slots[0]] = 15.0
    existence = torch.where(graph.valid[:, permutation], 15.0, -15.0)
    losses = graph_losses(GraphPrediction(xyz, existence, root, parent), graph, WEIGHTS)
    for key in ("chamfer", "coordinate", "parent", "root", "edge_vector"):
        assert losses[key] < 1e-5
    # A full assignment then a cutoff would incorrectly return only one match.
    rows, columns = match_nodes(torch.tensor([[0.04, 0.79], [0.76, 1.01]]), 1)
    assert list(zip(rows.tolist(), columns.tolist())) == [(0, 1), (1, 0)]


@pytest.mark.parametrize("backbone_name", ["pointnext", "kpconvx"])
def test_stage1_features_and_point_mask(backbone_name):
    torch.manual_seed(8)
    options = {"layer_blocks": [1, 1], "neighbor_limits": [4, 4], "init_channels": 8,
               "attention_groups": 2} if backbone_name == "kpconvx" else {}
    backbone = create_backbone(backbone_name, output_dim=12, global_dim=9, **options)
    features = Stage1Features(PointEncoder(backbone, num_semantic_classes=4))
    features.train()
    assert not features.encoder.training
    assert not any(p.requires_grad for p in features.parameters())
    sample = make_tiny_sample(num_points=24)
    observation = Observation.from_batch(collate_plant_samples([sample]))
    predictor = LatentPredictor(
        torch.rand(3, 8), hidden_dim=16, heads=2, layers=1, point_dim=backbone.output_dim,
        global_dim=backbone.global_dim, semantic_dim=4, semantic=True, offset=True,
    ).eval()
    output = features(observation)
    assert output.point_features.shape[-1] == 12 and output.global_feature.shape[-1] == 9
    assert not output.point_features.requires_grad
    dirty = torch.full((1, 4, 3), float("nan"))
    padded = Observation(
        *(torch.cat((value, dirty), dim=1) for value in
          (observation.xyz, observation.rgb, observation.normals)),
        torch.cat((observation.valid, torch.zeros((1, 4), dtype=torch.bool)), dim=1),
    )
    prediction, _ = predictor(observation, output)
    padded_prediction, context = predictor(padded, features(padded))
    assert not context.valid[:, -5:-1].any()
    torch.testing.assert_close(prediction, padded_prediction, rtol=1e-4, atol=1e-6)


def test_frozen_decoder_backprop_and_target_free_predictor():
    model = Stage2System({**AE, "predictor": PREDICTOR}, "predictor")
    model.configure_training(freeze_stage1=True, joint_source=False)
    model.train()
    graph = skeleton_batch()
    observation = Observation.from_batch(collate_plant_samples([make_tiny_sample(), make_tiny_sample()]))
    assert not model.teacher.training and not model.decoder.training
    mean, _, _ = model.condition(observation)
    graph_losses(model.decode_latent(mean), graph, WEIGHTS)["graph"].backward()
    assert all(p.grad is None and not p.requires_grad for p in model.teacher.parameters())
    assert all(p.grad is None and not p.requires_grad for p in model.decoder.parameters())
    assert model.predictor.queries.grad.norm() > 0
    model.teacher = None
    model.eval()
    first = model.reconstruct(observation).hypotheses[0].prediction.xyz
    second = model.reconstruct(observation, seed=97).hypotheses[0].prediction.xyz
    torch.testing.assert_close(first, second)


@pytest.mark.parametrize("per_channel", [False, True])
def test_positive_bounded_sigma_and_finite_nll(per_channel):
    head = UncertaintyHead(8, **UNCERTAINTY, per_channel=per_channel)
    mean = torch.randn(2, 3, 8) * 10
    sigma = head(mean)
    assert sigma.shape == (2, 3, 8 if per_channel else 1)
    assert (sigma >= 0.03).all() and (sigma <= 1.2).all()
    nll = gaussian_nll(torch.zeros_like(mean), mean, sigma)
    assert torch.isfinite(nll)
    nll.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in head.parameters())


def test_flow_interpolation_and_integrators():
    initial = torch.zeros(3, 2, 4)
    endpoint = torch.ones_like(initial)
    t = torch.tensor([0.0, 0.3, 1.0])
    state, velocity = interpolate(initial, endpoint, t)
    torch.testing.assert_close(state, t[:, None, None].expand_as(initial))
    torch.testing.assert_close(velocity, endpoint)
    for solver, expected in (("euler", 0.475), ("heun", 0.5)):
        outcome, trace = integrate(lambda state, t: t[:, None, None].expand_as(state),
                                   initial, steps=20, solver=solver, trace_steps=(0, 4, 20))
        torch.testing.assert_close(outcome, torch.full_like(outcome, expected))
        assert list(trace) == [0, 4, 20]
        torch.testing.assert_close(trace[0], initial)


@pytest.mark.parametrize("variant", FLOW_VARIANTS)
def test_sources_and_reproducible_flow_without_teacher(variant):
    model = Stage2System({
        **AE, "predictor": PREDICTOR, "variant": variant, "fixed_sigma": 0.42,
        "uncertainty": UNCERTAINTY, "flow": {"hidden_dim": 16, "heads": 2, "layers": 1},
    }, "flow", teacher=False).eval()
    observation = Observation.from_batch(collate_plant_samples([make_tiny_sample()]))
    mean, _, _ = model.condition(observation)
    source_mean, sigma = model.source_parameters(mean)
    if variant == "gaussian":
        assert (source_mean == 0).all() and (sigma == 1).all()
    else:
        torch.testing.assert_close(source_mean, mean)
    if variant == "fixed_variance":
        torch.testing.assert_close(sigma, torch.full_like(sigma, 0.42))
    first = model.reconstruct(observation, steps=2, seed=5, hypotheses=2, trace_steps=(0, 1))
    second = model.reconstruct(observation, steps=2, seed=5)
    primary = first.hypotheses[0].prediction.xyz
    torch.testing.assert_close(primary, second.hypotheses[0].prediction.xyz)
    assert not torch.equal(primary, first.hypotheses[1].prediction.xyz)


def test_decoder_repairs_cycles_and_reports_fallback():
    xyz = torch.randn(1, 4, 3)
    scores = torch.tensor([[[-torch.inf, 2, 1, 2], [0, -torch.inf, 4, 1],
                            [1, 6, -torch.inf, 0], [3, 1, 0, -torch.inf]]])
    prediction = GraphPrediction(xyz, torch.ones(1, 4), torch.tensor([[4, 0, 0, 0]]), scores)
    result = decode_tree(prediction, 0, plant_id="synthetic")
    result.graph.validate()
    assert result.root == 0
    assert result.raw_parent.tolist() == [-1, 2, 1, 0]
    assert result.parent.tolist() == [-1, 3, 1, 0]
    assert result.graph.postprocessing[0]["parent_changes"] == 1
    prediction.existence = torch.full((1, 4), -100.0)
    singleton = decode_tree(prediction, 0, plant_id="synthetic")
    assert singleton.fallback_node
    assert singleton.parent.tolist() == [-1]
    assert singleton.graph.to_dict()["edges"] == []


def test_arborescence_score_equals_exhaustive_optimum():
    rng = np.random.default_rng(7)
    for root in range(5):
        scores = rng.normal(size=(5, 5))
        np.fill_diagonal(scores, -np.inf)
        children = [child for child in range(5) if child != root]
        optimum = -np.inf
        for parents in product(*(set(range(5)) - {child} for child in children)):
            graph = nx.DiGraph(zip(parents, children))
            if nx.is_directed_acyclic_graph(graph):
                optimum = max(optimum, scores[children, list(parents)].sum())
        max_tree = maximum_tree(scores, root)
        assert max_tree[root] == -1
        np.testing.assert_allclose(scores[children, max_tree[children]].sum(), optimum)


def test_observation_consistency_is_one_sided_and_uses_segments():
    xyz = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 100., 0.]]], requires_grad=True)
    parent = torch.tensor([[[-torch.inf, 0, 0], [1, -torch.inf, -1], [1, 0, -torch.inf]]])
    graph = GraphPrediction(xyz, torch.ones((1, 3)), torch.tensor([[2., 0., 0.]]), parent)
    weights = torch.tensor([[1., 0., 1.]])
    valid = torch.tensor([[True, True, False]])
    candidates = torch.tensor([[[0.5, 0, 0], [100., 100., 100.], [100., 100., 100.]]])
    options = dict(probability_min=0.5, max_candidates=3, huber_m=0.01, existence_threshold=0.5)
    assert observation_consistency(graph, candidates, weights, valid, **options) == 0
    candidates[:, 0, 2] = 0.1
    loss = observation_consistency(graph, candidates, weights, valid, **options)
    assert loss > 0
    loss.backward()
    assert xyz.grad[0, :2].norm() > 0
    assert xyz.grad[0, 2].norm() == 0
