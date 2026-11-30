from types import SimpleNamespace
import unittest

import torch

from tomato_recon.models.flow_matching.losses import matched_geometry_losses
from tomato_recon.models.flow_matching.matching import Match


class MatchedGeometryTests(unittest.TestCase):
    def compare(self, predicted, target, parent, match=None):
        if match is None:
            indices = torch.arange(len(target))
            match = Match(indices, indices, {})
        data = SimpleNamespace(target_xyz=target, target_parent=torch.tensor(parent, dtype=torch.long))
        return matched_geometry_losses(predicted, data, match)

    def test_exact_natural_curvature_and_translation(self):
        target = torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 1., 0.]])
        vector, curvature, diagnostics = self.compare(target, target, [-1, 0, 1])
        self.assertEqual(diagnostics["matched_triplet_count"], 1)
        torch.testing.assert_close(vector, torch.tensor(0.))
        torch.testing.assert_close(curvature, torch.tensor(0.))

        predicted = torch.tensor([[0., 0., 0.], [2., 0., 0.], [3., 0., 0.]])
        vector, curvature, _ = self.compare(predicted, target, [-1, 0, 1])
        shifted_vector, shifted_curvature, _ = self.compare(
            predicted + torch.tensor([8., -3., 2.]), target, [-1, 0, 1],
        )
        self.assertGreater(float(curvature), 0.)
        torch.testing.assert_close(vector, shifted_vector)
        torch.testing.assert_close(curvature, shifted_curvature)

    def test_edge_vector_penalises_orientation_and_length(self):
        target = torch.tensor([[0., 0., 0.], [1., 0., 0.]])
        for endpoint, expected in (([0., 1., 0.], 2.), ([3., 0., 0.], 4.)):
            with self.subTest(endpoint=endpoint):
                predicted = torch.tensor([[0., 0., 0.], endpoint])
                vector, _, _ = self.compare(predicted, target, [-1, 0])
                torch.testing.assert_close(vector, torch.tensor(expected))

    def test_zigzag_increases_both_losses_and_has_finite_gradients(self):
        target = torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]])
        predicted = target.clone()
        predicted[:, 1] = torch.tensor([0., 0.4, -0.4, 0.4])
        predicted.requires_grad_()
        vector, curvature, _ = self.compare(predicted, target, [-1, 0, 1, 2])
        for loss in (vector, curvature):
            self.assertGreater(float(loss.detach()), 0.)
            grad, = torch.autograd.grad(loss, predicted, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0.)

    def test_junction_uses_full_topology_even_with_unmatched_sibling(self):
        target = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.],
                               [2., 0., 0.], [1., 2., 0.]])
        target_ids = torch.tensor([0, 1, 2, 4])
        predicted = target[target_ids]
        predicted[0] = torch.tensor([1., -1., 0.])
        _, curvature, diagnostics = self.compare(
            predicted, target, [-1, 0, 1, 1, 2], Match(torch.arange(4), target_ids, {}),
        )
        torch.testing.assert_close(curvature, torch.tensor(0.))
        self.assertEqual(diagnostics["matched_triplet_count"], 1)
        self.assertEqual(float(diagnostics["matched_triplet_coverage"]), 1.)

    def test_partial_matches_use_full_target_scale_and_coverage(self):
        target = torch.tensor([[0., 0., 0.], [1., 0., 0.], [4., 0., 0.], [9., 0., 0.]])
        predicted = torch.tensor([[10., 0., 0.], [2., 0., 0.], [0., 0., 0.]])
        match = Match(torch.tensor([2, 1]), torch.tensor([0, 1]), {})
        vector, curvature, diagnostics = self.compare(predicted, target, [-1, 0, 1, 2], match)
        torch.testing.assert_close(vector, torch.tensor(1 / 9))
        torch.testing.assert_close(curvature, torch.tensor(0.))
        self.assertEqual(diagnostics["matched_edge_count"], 1)
        self.assertAlmostEqual(float(diagnostics["matched_edge_coverage"]), 1 / 3)
        self.assertEqual(diagnostics["matched_triplet_count"], 0)

        vector, _, _ = self.compare(predicted, target[:3], [-1, 0, 1], match)
        torch.testing.assert_close(vector, torch.tensor(1 / 4))

        match = Match(torch.tensor([2, 1, 0]), torch.tensor([0, 1, 2]), {})
        _, _, diagnostics = self.compare(predicted, target, [-1, 0, 1, 2], match)
        self.assertEqual(diagnostics["matched_edge_count"], 2)
        self.assertEqual(diagnostics["matched_triplet_count"], 1)
        self.assertEqual(float(diagnostics["matched_triplet_coverage"]), 0.5)

    def test_empty_and_degenerate_graphs_give_differentiable_zero(self):
        for parent in ([], [-1, 0, 1], [-1, 1, 9]):
            with self.subTest(parent=parent):
                target = torch.zeros(len(parent), 3)
                predicted = torch.ones_like(target, requires_grad=True)
                vector, curvature, diagnostics = self.compare(predicted, target, parent)
                for loss in (vector, curvature):
                    torch.testing.assert_close(loss, torch.tensor(0.))
                    grad, = torch.autograd.grad(loss, predicted, retain_graph=True)
                    torch.testing.assert_close(grad, torch.zeros_like(predicted))
                self.assertTrue(all(float(value) == 0. for value in diagnostics.values()))

    def test_degenerate_target_edge_excludes_the_triplet(self):
        target = torch.tensor([[0., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
        _, curvature, diagnostics = self.compare(target, target, [-1, 0, 1])
        self.assertEqual(diagnostics["matched_edge_count"], 1)
        self.assertEqual(diagnostics["matched_triplet_count"], 0)
        torch.testing.assert_close(curvature, torch.tensor(0.))

    def test_collapsed_prediction_remains_supervised(self):
        target = torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        predicted = target.clone()
        predicted[1] = predicted[0]
        predicted.requires_grad_()
        vector, curvature, diagnostics = self.compare(predicted, target, [-1, 0, 1])
        self.assertEqual(diagnostics["matched_triplet_count"], 1)
        self.assertGreater(float(vector.detach()), 0.)
        self.assertGreater(float(curvature.detach()), 0.)
        (vector + curvature).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
