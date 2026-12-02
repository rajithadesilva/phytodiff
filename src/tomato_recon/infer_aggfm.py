"""Standalone AG-GFM inference; no target arrays or files are read."""

import argparse
import json
from pathlib import Path

from tomato_recon.data.aggfm import load_input, prepare_input
from tomato_recon.export.ply import write_point_ply
from tomato_recon.models.flow_matching.runtime import check_preprocessing, load_runtime, predict, restore_prediction
from tomato_recon.models.flow_matching.seeds import SeedType, seed_type_names


def run(checkpoint, input_path, output, *, view="full", steps=None, seed=None, dataset=None, base_xyz=None):
    model, encoder, cfg, payload, device = load_runtime(checkpoint)
    data = load_input(input_path, view)
    if dataset is not None and dataset != "combined" and data.dataset != dataset:
        raise ValueError("input dataset does not match the selected inference dataset")
    check_preprocessing({"datasets": {data.dataset: [data.metadata.get("preprocessing_hash")]}},
                         payload["dataset_compatibility"])
    data = prepare_input(data, cfg, seed, base_xyz=base_xyz).to(device)
    prediction, seeds = predict(model, encoder, data, cfg, steps=steps)
    prediction = restore_prediction(prediction, data)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_point_ply(output / "skeleton.ply", prediction.node_xyz, edges=prediction.edges)
    result = {"schema": "aggfm-stage2-prediction", "stage2_model": "aggfm",
              "plant_id": data.plant_id, "dataset": data.dataset, "view": data.view,
              "variant": cfg.model.aggfm.get("variant", "slots"),
              "checkpoint": str(checkpoint), "input": str(input_path),
              "predicted_count": prediction.predicted_count,
              "node_xyz": prediction.node_xyz.cpu().tolist(),
              "parent_index": prediction.parent_index.cpu().tolist(),
              "parent_flow": prediction.parent_flow.cpu().tolist(), "edges": prediction.edges.cpu().tolist(),
              "graph": prediction.graph.to_dict()}
    if seeds is not None:
        origin = data.frame_origin if data.frame_origin is not None else 0
        observed = seeds.state[seeds.provenance == SeedType.OBSERVED, :3] + origin
        result.update(source_slots=prediction.source_slots.cpu().tolist(),
                      observed_seeds=observed.cpu().tolist(), seed_provenance=seed_type_names(seeds.provenance))
        if seeds.axial is not None:
            result.update(axial_query_xyz=(seeds.axial.xyz + origin).cpu().tolist(),
                          axial_query_active=seeds.axial.active.cpu().tolist(),
                          necessity_probabilities=seeds.axial.necessity_logits.sigmoid().cpu().tolist())
    (output / "skeleton.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "graph.json").write_text(json.dumps(result["graph"], indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--view", choices=("full", "top_down", "side"), default="full")
    parser.add_argument("--dataset", choices=("combined", "tomatowur", "tomatopgt", "pheno4d"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, help="Override the point-cloud subsampling seed.")
    parser.add_argument("--base-xyz", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Measured base in input coordinates for a measured_base checkpoint.")
    args = parser.parse_args(argv)
    run(args.checkpoint, args.input, args.output, view=args.view, steps=args.steps, seed=args.seed,
        dataset=args.dataset, base_xyz=args.base_xyz)


if __name__ == "__main__":
    main()
