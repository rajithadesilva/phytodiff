"""Render seeds, flow states and trees against validation/test targets with Pillow."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tomato_recon.data.aggfm import dataset_compatibility, from_sample, prepare_input
from tomato_recon.data.processed import PointCloudViewDataset
from tomato_recon.models.flow_matching.runtime import (
    check_evaluation_compatibility, load_runtime, predict, restore_prediction,
)
from tomato_recon.models.flow_matching.seeds import SeedType, seed_type_names

OBSERVED_COLOR = (220, 110, 35)
AXIAL_COLOR = (35, 102, 219)
INACTIVE_COLOR = (216, 219, 221)


def render(path, data, seeds, prediction, states, frames):
    """Fixed-scale X-Z panels with flow states coloured by existence probability."""
    panel_size, margin, header = 500, 25, 50
    selected = sorted(set(np.linspace(0, len(states) - 1, frames, dtype=int).tolist()))
    cloud = data.xyz.cpu().numpy()
    cloud = cloud[np.linspace(0, len(cloud)-1, min(2000, len(cloud)), dtype=int)]
    gt, pred = data.target_xyz.cpu().numpy(), prediction.node_xyz.cpu().numpy()
    initial = seeds.state[:, :3].cpu().numpy() if seeds is not None else states[0][1].flatten(0, 1).numpy()
    bank = seeds.axial if seeds is not None else None
    inactive = bank.xyz[~bank.active].cpu().numpy() if bank is not None else initial[:0]
    extent = np.concatenate((cloud, gt, pred, initial, inactive))[:, [0, 2]]
    minimum, maximum = extent.min(0), extent.max(0)
    scale = (panel_size - 2 * margin) / max(float((maximum - minimum).max()), 0.04)
    centre = (minimum + maximum) / 2

    def project(xyz):
        xy = (xyz[:, [0, 2]] - centre) * scale + panel_size / 2
        xy[:, 1] = panel_size - xy[:, 1]
        return xy

    panels = []
    if seeds is None:
        for index in selected:
            t, state = states[index]
            n_curves, n_points, _ = state.shape
            edges = [(c * n_points + j - 1, c * n_points + j)
                     for c in range(n_curves) for j in range(1, n_points)]
            colors = [AXIAL_COLOR] * n_points + [OBSERVED_COLOR] * ((n_curves - 1) * n_points)
            panels.append((f"Stem and branches t={t:.2f}", state.flatten(0, 1).numpy(), edges, colors))
        colors = [AXIAL_COLOR if node.organ_type == "main_stem" else OBSERVED_COLOR
                  for node in prediction.graph.nodes]
    else:
        axial = (seeds.provenance == SeedType.AXIAL_LATENT).cpu().tolist()
        initial_colors = [AXIAL_COLOR if latent else OBSERVED_COLOR for latent in axial]
        title = "Initial seeds (axial in blue, inactive in grey)" if bank is not None else "Scan-derived seeds"
        panels.append((title, np.concatenate((inactive, initial)), [],
                       [INACTIVE_COLOR] * len(inactive) + initial_colors))
        for index in selected:
            t, state = states[index]
            probability = state[:, 3].sigmoid().numpy()
            colors = [(int(155 - 120 * p), int(185 - 83 * p), 219) if latent
                      else (int(220 * p), int(70 + 130 * p), int(220 * (1-p)))
                      for p, latent in zip(probability, axial)]
            panels.append((f"Flow t={t:.2f} | colour shows existence", state[:, :3].numpy(), [], colors))
        colors = [initial_colors[slot] for slot in prediction.source_slots.cpu().tolist()]
    panels.append((f"Predicted graph ({len(pred)} nodes)", pred, prediction.edges.cpu().tolist(), colors))
    target_edges = [(parent, child) for child, parent in enumerate(data.target_parent.cpu().tolist()) if parent >= 0]
    panels.append(("Full GT skeleton (evaluation only)", gt, target_edges, [(185, 42, 34)] * len(gt)))
    columns = min(4, len(panels))
    rows = (len(panels) + columns - 1) // columns
    image = Image.new("RGB", (columns * panel_size, rows * (panel_size + header) + header), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    draw.text((margin, 15), f"AG-GFM | {data.plant_id} | {data.dataset} | {data.view} | X-Z (metres)",
              fill=(25, 32, 37), font=font)
    for index, (title, xyz, edges, colors) in enumerate(panels):
        panel = Image.new("RGB", (panel_size, panel_size + header), "white")
        painter = ImageDraw.Draw(panel)
        painter.text((12, 12), title, fill=(25, 32, 37), font=font)
        for x, y in project(cloud):
            painter.point((x, y + header), fill=(205, 210, 212))
        pixels = project(xyz)
        for parent, child in edges:
            a, b = pixels[parent], pixels[child]
            painter.line((a[0], a[1]+header, b[0], b[1]+header), fill=colors[child], width=2)
        for (x, y), color in zip(pixels, colors):
            painter.ellipse((x-3, y+header-3, x+3, y+header+3), fill=color)
        painter.rectangle((0, 0, panel_size-1, panel_size+header-1), outline=(180, 185, 190))
        image.paste(panel, ((index % columns) * panel_size, header + (index // columns) * (panel_size + header)))
    image.save(path)


def visualize(checkpoint, output, *, split="test", dataset=None, views=None, processed_root=None,
              steps=None, frames=5, count=1):
    if count < 0 or frames < 2:
        raise ValueError("count must be nonnegative and frames at least two")
    started = time.perf_counter()
    label = "[aggfm/visualize]"
    print(f"{label} Loading checkpoint {checkpoint}", flush=True)
    model, encoder, cfg, payload, device = load_runtime(checkpoint)
    root, selection = processed_root or cfg.data.processed_root, dataset or cfg.data.dataset
    flow_steps = int(cfg.inference.flow_steps if steps is None else steps)
    curves = cfg.model.aggfm.get("variant", "slots") == "stem_branch"
    if flow_steps < (0 if curves else 1):
        raise ValueError("expected positive flow steps (or zero to disable stem_branch refinement)")
    if curves and not cfg.model.aggfm.stem_branch.refine:
        flow_steps = 0
    print(f"{label} Checking dataset {selection} | split={split} | device={device}", flush=True)
    check_evaluation_compatibility(dataset_compatibility(root, str(selection)), payload["dataset_compatibility"])
    samples = PointCloudViewDataset(root, split=split, dataset=selection, pcl_types=tuple(views or cfg.data.pcl_types))
    if not len(samples):
        raise ValueError("selected visualization split/views contain no samples")
    selected_count = len(samples.full_dataset) if count == 0 else min(count, len(samples.full_dataset))
    total = selected_count * len(samples.pcl_types)
    output = Path(output) / split
    print(f"{label} Starting {selected_count} plants x {len(samples.pcl_types)} views = {total} samples | "
          f"views={','.join(samples.pcl_types)} | steps={flow_steps} | frames={frames} | output={output}",
          flush=True)
    samples_started = time.perf_counter()
    for index in range(total):
        sample_started = time.perf_counter()
        print(f"{label} Sample {index + 1}/{total} | Loading input", flush=True)
        data = prepare_input(from_sample(samples[index]), cfg).to(device)
        sample_label = f"{label} Sample {index + 1}/{total} | {data.plant_id} | {data.dataset}/{data.view}"
        print(f"{sample_label} | Conditioning on {len(data.xyz)} points", flush=True)
        states = []

        def record_step(step, flow_time, state):
            states.append((flow_time, state.cpu()))
            print(f"{sample_label} | Flow step {step}/{flow_steps} | t={flow_time:.2f}", flush=True)

        prediction, seeds = predict(model, encoder, data.points_only(), cfg, steps=flow_steps,
                                     on_step=record_step)
        image_path = output / "images" / data.view / f"{data.plant_id}.png"
        graph_path = output / "graphs" / data.view / f"{data.plant_id}.json"
        trajectory_path = output / "trajectories" / data.view / f"{data.plant_id}.npz"
        for path in (image_path, graph_path, trajectory_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        print(f"{sample_label} | Rendering {len(prediction.node_xyz)} active nodes", flush=True)
        render(image_path, data, seeds, prediction, states, frames)
        print(f"{sample_label} | Saved image {image_path}", flush=True)
        positions = np.stack([z.numpy() for _, z in states])
        origin = data.frame_origin.cpu().numpy() if data.frame_origin is not None else 0
        positions[..., :3] += origin
        if seeds is None:
            trajectory = {"curve_xyz": positions}
        else:
            trajectory = dict(states=positions, active_slots=prediction.source_slots.cpu().numpy(),
                              seed_provenance=seed_type_names(seeds.provenance))
            bank = seeds.axial
            if bank is not None:
                trajectory.update(axial_query_xyz=bank.xyz.cpu().numpy() + origin,
                                  axial_query_active=bank.active.cpu().numpy(),
                                  necessity_probabilities=bank.necessity_logits.sigmoid().cpu().numpy())
        np.savez_compressed(trajectory_path, times=[t for t, _ in states], **trajectory)
        print(f"{sample_label} | Saved trajectory {trajectory_path}", flush=True)
        graph = restore_prediction(prediction, data).graph
        graph_path.write_text(json.dumps(graph.to_dict(), indent=2) + "\n")
        print(f"{sample_label} | Saved graph {graph_path}", flush=True)
        now = time.perf_counter()
        completed = index + 1
        eta = (now - samples_started) / completed * (total - completed)
        print(f"{sample_label} | Complete {completed}/{total} ({completed / total:.1%}) | "
              f"sample={now - sample_started:.1f}s | elapsed {timedelta(seconds=int(now - started))} | "
              f"ETA {timedelta(seconds=int(eta))}", flush=True)
    print(f"{label} Complete | {total} images, {total} graphs, {total} trajectories | "
          f"elapsed {timedelta(seconds=int(time.perf_counter() - started))} | output={output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--dataset", choices=("combined", "tomatowur", "tomatopgt", "pheno4d"))
    parser.add_argument("--pcl-types", nargs="+", choices=("full", "top_down", "side"))
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args(argv)
    visualize(args.checkpoint, args.output, split=args.split, dataset=args.dataset, views=args.pcl_types,
               processed_root=args.processed_root, steps=args.steps, frames=args.frames, count=args.count)


if __name__ == "__main__":
    main()
