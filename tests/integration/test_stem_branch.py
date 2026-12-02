from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch

from tests.fixtures.aggfm import save_stage1, tiny_config, write_dataset
from tomato_recon.data.aggfm import from_sample, load_input, prepare_input, stage2_frame
from tomato_recon.data.processed import make_tiny_sample, processed_dataset_compatibility
from tomato_recon.data.schemas import PlantGraph, SemanticClass
from tomato_recon.evaluate_aggfm import evaluate
from tomato_recon.infer_aggfm import run
from tomato_recon.models.encoders.base import PointEncoder
from tomato_recon.models.encoders.registry import create_backbone_from_config
from tomato_recon.models.flow_matching.branch_tracing import assemble_graph, trace_branches
from tomato_recon.models.flow_matching.curves import Curve, at_fraction, match_curves
from tomato_recon.models.flow_matching.runtime import create_model, load_runtime, predict, restore_prediction
from tomato_recon.train.train_aggfm import main as train
from tomato_recon.visualize_aggfm import visualize


class StemBranchTests(unittest.TestCase):
    def test_supported_nested_branches_and_unresolved_fragment(self):
        cfg = tiny_config().model.aggfm.stem_branch
        stem = np.array([[0, 0, 0], [0, 0, 0.2]])
        side = np.column_stack((np.linspace(0.006, 0.08, 10), np.zeros(10), np.full(10, 0.10)))
        leaf = np.column_stack((np.full(9, 0.071), np.linspace(0.008, 0.07, 9), np.full(9, 0.10)))
        points = np.vstack((stem, side, leaf, leaf + 1))
        semantic = np.eye(5)[[SemanticClass.MAIN_STEM] * 2 + [SemanticClass.SIDE_STEM] * 10
                             + [SemanticClass.LEAF] * 18]
        evidence = (points, semantic, np.ones(len(points)), np.ones(len(points)))
        curves, unresolved = trace_branches(stem, evidence, cfg)
        self.assertEqual([c.parent for c in curves], [None, 0, 1])
        self.assertEqual([item["reason"] for item in unresolved], ["no_supported_attachment"])
        data = from_sample(make_tiny_sample(16, 64)).points_only()
        prediction = assemble_graph(curves, unresolved, evidence, data, cfg)
        prediction.graph.validate()
        graph_attachments = [edge for edge in prediction.graph.edges if edge.edge_type == "attachment"]
        self.assertEqual(len(graph_attachments), 2)
        self.assertEqual(prediction.graph.nodes[graph_attachments[1].parent].organ_type, "side_stem")

        resampled = [replace(c, xyz=at_fraction(c.xyz, np.linspace(0, 1, 13))) for c in curves]
        self.assertEqual(len(match_curves(curves, resampled, 0.01)), 3)
        wrong_parent = [*resampled[:2], replace(resampled[2], parent=0, attachment=0.5)]
        self.assertEqual(len(match_curves(curves, wrong_parent, 0.01)), 2)

        model = create_model(tiny_config("model.aggfm.variant=stem_branch", "model.aggfm.stem_branch.refine=true"))
        with torch.no_grad():
            model.refiner.velocity[-1].bias[:] = torch.tensor([0.1, -0.1, 0.05])
        output = SimpleNamespace(point_xyz=data.xyz[None], global_feature=torch.zeros(1, 24))
        with patch.object(model, "trace", return_value=(curves, unresolved, evidence)), torch.no_grad():
            refined = model.predict(output, data, steps=5, solver="heun")
        direct_attachments = prediction.graph.postprocessing[0]["attachments"]
        refined_attachments = refined.graph.postprocessing[0]["attachments"]
        for before, after in zip(direct_attachments, refined_attachments, strict=True):
            self.assertEqual(before["parent_curve"], after["parent_curve"])
            self.assertEqual(before["parent_arc_fraction"], after["parent_arc_fraction"])
            self.assertAlmostEqual(before["gap_m"], after["gap_m"], places=6)

    def test_frame_translation_moves_targets_and_measured_base_is_explicit(self):
        data = from_sample(make_tiny_sample(16, 64))
        shift = torch.tensor([1.0, -2.0, 0.5])
        translated = replace(data, xyz=data.xyz + shift, target_xyz=data.target_xyz + shift)
        cfg = tiny_config("data.stage2_frame=scan_median")
        for field in ("xyz", "target_xyz"):
            torch.testing.assert_close(getattr(prepare_input(data, cfg), field),
                                       getattr(prepare_input(translated, cfg), field), atol=1e-6, rtol=0)
        with self.assertRaisesRegex(ValueError, "requires stage2_measured_base_xyz"):
            stage2_frame(data, "measured_base")
        base = stage2_frame(translated, "measured_base", base_xyz=shift.tolist())
        torch.testing.assert_close(base.target_xyz, data.target_xyz)

    def test_train_refine_resume_evaluate_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            write_dataset(data_root)
            cfg = tiny_config("model.aggfm.variant=stem_branch", "data.stage2_frame=scan_median",
                              "trainer.selection_metric=attachment", "trainer.fast_dev_run=true",
                              "trainer.devices=0", "inference.flow_steps=5")
            cfg.data.processed_root = str(data_root)
            cfg.output.dir = str(root / "direct")
            cfg.model.encoder.checkpoint = str(root / "stage1.ckpt")
            encoder = PointEncoder(create_backbone_from_config(cfg.model.encoder))
            compatibility = processed_dataset_compatibility(data_root, "combined")
            save_stage1(cfg.model.encoder.checkpoint, encoder, cfg, compatibility)
            path = root / "config.yaml"
            OmegaConf.save(cfg, path)
            args = ["--config", str(path)]
            train(args)
            direct = root / "direct/best.ckpt"
            refinement = args + ["model.aggfm.stem_branch.refine=true", f"output.dir={root / 'refined'}"]
            train(refinement + ["--warm-start", str(direct)])
            best_refined = root / "refined/best.ckpt"
            last_refined = root / "refined/last.ckpt"
            train(refinement + ["--resume", str(last_refined)])
            self.assertEqual(torch.load(last_refined, weights_only=False)["epoch"], 1)

            input_path = data_root / "plant_000003/side.npz"
            model, encoder, cfg, _, device = load_runtime(best_refined)
            data = prepare_input(load_input(input_path, "side"), cfg).to(device)
            baseline, _ = predict(model, encoder, data, cfg, steps=0)
            refined, _ = predict(model, encoder, data, cfg, steps=5)
            self.assertEqual(refined.graph.source["refinement_steps"], 5)
            for a, b in zip(baseline.graph.postprocessing[0]["attachments"],
                            refined.graph.postprocessing[0]["attachments"], strict=True):
                self.assertEqual(a["parent_curve"], b["parent_curve"])
                self.assertEqual(a["parent_arc_fraction"], b["parent_arc_fraction"])
            translated = replace(data, frame_origin=data.frame_origin + data.xyz.new_tensor([1., 2., 3.]))
            torch.testing.assert_close(restore_prediction(refined, translated).node_xyz,
                                       restore_prediction(refined, data).node_xyz + data.xyz.new_tensor([1., 2., 3.]))

            report = evaluate(best_refined, root / "evaluation.json", split="val")
            self.assertEqual(report["biological_plant_count"], 3)
            self.assertEqual(report["sample_count"], 9)
            self.assertIn("attachment_f1_20mm", report["plant_averaged"])
            self.assertIn("stem_coverage_10mm", report["plant_averaged"])
            result = run(best_refined, input_path, root / "export", view="side")
            self.assertEqual(result["variant"], "stem_branch")
            torch.testing.assert_close(torch.tensor(result["node_xyz"]),
                                       restore_prediction(refined, data).node_xyz.cpu())
            graph = PlantGraph.from_dict(json.loads((root / "export/graph.json").read_text()))
            self.assertEqual(graph.source["input_frame"], "scan_median")
            self.assertTrue((root / "export/skeleton.ply").is_file())
            visualize(best_refined, root / "viz", split="val", views=["side"], count=1)
            with np.load(root / "viz/val/trajectories/side/plant_000002.npz") as trajectory:
                self.assertEqual(trajectory["curve_xyz"].shape[0], 6)
