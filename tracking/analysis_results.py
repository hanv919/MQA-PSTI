"""Evaluate saved xywh trajectories with the metrics specified for each benchmark."""
import argparse
from pathlib import Path

import _init_paths
import numpy as np
import torch
from lib.test.evaluation import get_dataset, trackerlist
from lib.test.analysis.extract_results import calc_err_center, calc_iou_overlap


def vtuav_scores(sequences, results_dir):
    scores = []
    thresholds = torch.linspace(0., 1., 21, dtype=torch.float64)
    for seq in sequences:
        result = np.loadtxt(results_dir / f"{seq.name}.txt", ndmin=2)
        if result.shape != (len(seq.frames), 4) or not np.isfinite(result).all():
            raise ValueError(f"{seq.name}: expected one finite xywh prediction per frame")
        pred = torch.from_numpy(result[seq.annotation_indices])
        best_iou = torch.zeros(len(pred), dtype=pred.dtype)
        best_error = torch.full_like(best_iou, float("inf"))
        annotated = torch.zeros(len(pred), dtype=torch.bool)
        for boxes in (seq.ground_truth_rect, seq.infrared_ground_truth):
            gt = torch.as_tensor(boxes, dtype=pred.dtype)
            valid = torch.isfinite(gt).all(1) & (gt[:, 2:] > 0).all(1)
            best_iou[valid] = torch.maximum(best_iou[valid], calc_iou_overlap(pred[valid], gt[valid]))
            best_error[valid] = torch.minimum(best_error[valid], calc_err_center(pred[valid], gt[valid]))
            annotated |= valid
        if not annotated.any():
            raise ValueError(f"{seq.name}: no valid annotated frames")
        mpr = (best_error[annotated] <= 20).double().mean()
        msr = (best_iou[annotated, None] > thresholds).double().mean()
        scores.append((mpr.item(), msr.item()))
    return dict(zip(("MPR", "MSR"), np.mean(scores, axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker_name", default="mqa_psti")
    parser.add_argument("--tracker_param", default="vitb_256_lasher_sot")
    parser.add_argument("--dataset_name", default="lasher_test")
    parser.add_argument("--runid", type=int, default=15)
    args = parser.parse_args()
    trackers = trackerlist(args.tracker_name, args.tracker_param, args.dataset_name, args.runid)
    directory = Path(trackers[0].results_dir)
    if args.dataset_name == "vtuav":
        scores = vtuav_scores(get_dataset("vtuav"), directory)
    elif args.dataset_name in {"rgbt234", "lasher_test"}:
        from rgbt import LasHeR, RGBT234
        benchmark = LasHeR() if args.dataset_name == "lasher_test" else RGBT234()
        benchmark(args.tracker_name, str(directory), bbox_type="ltwh")
        metrics = ("PR", "NPR", "SR") if args.dataset_name == "lasher_test" else ("MPR", "MSR")
        scores = {name: getattr(benchmark, name)(args.tracker_name)[0] for name in metrics}
    else:
        from lib.test.analysis.plot_results import print_results
        print_results(trackers, get_dataset(args.dataset_name), args.dataset_name, merge_results=True,
                      plot_types=("success", "norm_prec", "prec"))
        return
    print(args.dataset_name, "  ".join(f"{key} {100 * value:.2f}%" for key, value in scores.items()))


if __name__ == "__main__":
    main()
