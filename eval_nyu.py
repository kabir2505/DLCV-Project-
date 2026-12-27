# Depth-order evaluation on the NYU Depth V2 labeled set.
# For every pair of segments in an image we check if the method puts them in the same near/far
# order as NYU's depth maps (Kinect depth with the holes filled in, in metres).
#
#   python eval_nyu.py            -> runs the models (resumes if stopped) and prints the results
#   python eval_nyu.py --summary  -> only prints the results from the saved pairs file
# Delete outputs/nyu/ before running again with different settings.
import os
import sys
import csv
import json
import numpy as np
import h5py
import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from common import DATA_DIR, OUT_DIR
from layers import load_models, segment, predict_disparity, segment_depth, split_into_planes

NYU_PATH = os.path.join(DATA_DIR, "nyu_depth_v2_labeled.mat")
RESULT_DIR = os.path.join(OUT_DIR, "nyu")
PAIRS_CSV = os.path.join(RESULT_DIR, "pairs.csv")
DONE_FILE = os.path.join(RESULT_DIR, "done_images.txt")   # images whose pairs are fully written
N_IMAGES = 300
SEED = 0
CROP = (45, 471, 41, 601)   # rows 45:471, cols 41:601 removes the white border (crop of Eigen et al.)
MIN_SEG_AREA = 0.005        # ground-truth segments smaller than 0.5% of the image are ignored
TIE = 0.05                  # pairs whose true depths differ by less than 5% are skipped
SMALL_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"

# every method gives each segment a "closeness" score (bigger = closer)
METHODS = ["small_median", "small_mean", "small_p90", "base_median", "base_mean", "base_p90", "lower_in_image"]
HEADER = ["image", "kind", "adjacent", "gt_i", "gt_j"] + [m + "_i" for m in METHODS] + [m + "_j" for m in METHODS]


def load_nyu_image(f, i):
    r0, r1, c0, c1 = CROP
    img = f["images"][i].transpose(2, 1, 0)[r0:r1, c0:c1]      # stored as (3, 640, 480) in the .mat file
    depth = f["depths"][i].T[r0:r1, c0:c1]
    labels = f["labels"][i].T[r0:r1, c0:c1].astype(np.int64)
    instances = f["instances"][i].T[r0:r1, c0:c1].astype(np.int64)
    return np.ascontiguousarray(img), depth, labels, instances


def gt_segments(labels, instances):
    # one ground-truth segment per (class, instance) pair, label 0 = unlabeled
    ids = labels * 1000 + instances
    masks = []
    for v in np.unique(ids[labels > 0]):
        m = ids == v
        if m.mean() >= MIN_SEG_AREA:
            masks.append(m)
    return masks


def closeness_scores(mask, disp_small, disp_base):
    rows = np.nonzero(mask)[0]
    return {"small_median": segment_depth(disp_small, mask, "median"),
            "small_mean": segment_depth(disp_small, mask, "mean"),
            "small_p90": segment_depth(disp_small, mask, "p90"),
            "base_median": segment_depth(disp_base, mask, "median"),
            "base_mean": segment_depth(disp_base, mask, "mean"),
            "base_p90": segment_depth(disp_base, mask, "p90"),
            # classic cue: objects whose bottom is lower in the image are usually closer
            "lower_in_image": float(np.percentile(rows, 95))}


def make_pairs(image_id, kind, masks, depth, disp_small, disp_base):
    gt = [float(np.median(depth[m])) for m in masks]
    scores = [closeness_scores(m, disp_small, disp_base) for m in masks]
    grown = [cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for m in masks]
    rows = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            if abs(gt[i] - gt[j]) < TIE * min(gt[i], gt[j]):
                continue
            adjacent = int((grown[i] & masks[j]).any())
            rows.append([image_id, kind, adjacent, round(gt[i], 4), round(gt[j], 4)]
                        + [round(scores[i][m], 4) for m in METHODS] + [round(scores[j][m], 4) for m in METHODS])
    return rows


def read_done():
    if not os.path.exists(DONE_FILE):
        return set()
    with open(DONE_FILE) as fh:
        return {int(line) for line in fh if line.strip()}


def run():
    os.makedirs(RESULT_DIR, exist_ok=True)
    seg_proc, seg_model, base_proc, base_model = load_models()
    small_proc = AutoImageProcessor.from_pretrained(SMALL_MODEL)
    small_model = AutoModelForDepthEstimation.from_pretrained(SMALL_MODEL).eval()

    f = h5py.File(NYU_PATH, "r")
    chosen = sorted(np.random.RandomState(SEED).choice(f["images"].shape[0], N_IMAGES, replace=False))
    with open(os.path.join(RESULT_DIR, "chosen_images.json"), "w") as fh:
        json.dump([int(i) for i in chosen], fh)

    done = read_done()
    if not os.path.exists(PAIRS_CSV):
        with open(PAIRS_CSV, "w", newline="") as fh:
            csv.writer(fh).writerow(HEADER)
    else:
        # if the last run was stopped in the middle of an image, throw away its rows
        with open(PAIRS_CSV, newline="") as fh:
            old = list(csv.reader(fh))
        keep = [old[0]] + [r for r in old[1:] if int(r[0]) in done]
        if len(keep) < len(old):
            with open(PAIRS_CSV, "w", newline="") as fh:
                csv.writer(fh).writerows(keep)

    for n, i in enumerate(chosen):
        if i in done:
            continue
        img, depth, labels, instances = load_nyu_image(f, i)
        disp_small = predict_disparity(img, small_proc, small_model)
        disp_base = predict_disparity(img, base_proc, base_model)

        rows = make_pairs(i, "gt_masks", gt_segments(labels, instances), depth, disp_small, disp_base)

        # the full pipeline: our own predicted segments (and background planes) instead of the true masks
        seg, segments, _ = segment(img, seg_proc, seg_model)
        for s in segments:
            s["mask"] = seg == s["id"]
        rows += make_pairs(i, "pred_segments", [s["mask"] for s in segments], depth, disp_small, disp_base)
        planes = split_into_planes(segments, disp_base)
        rows += make_pairs(i, "pred_planes", [s["mask"] for s in planes], depth, disp_small, disp_base)

        with open(PAIRS_CSV, "a", newline="") as fh:
            csv.writer(fh).writerows(rows)
        with open(DONE_FILE, "a") as fh:
            fh.write(f"{i}\n")
        print(f"[{n + 1}/{len(chosen)}] image {i}: {len(rows)} pairs", flush=True)


def accuracy(rows, method):
    # fraction of pairs in the right order, a tie in the scores counts as half right
    if len(rows) == 0:
        return float("nan")
    gi, gj = rows["gt_i"], rows["gt_j"]
    ci, cj = rows[method + "_i"], rows[method + "_j"]
    right = ((ci > cj) & (gi < gj)) | ((ci < cj) & (gi > gj))
    tie = ci == cj
    return float((right + 0.5 * tie).mean())


def bootstrap_ci(rows, method, n_boot=1000, seed=0):
    # 95% interval by resampling whole images, since pairs from one image are not independent
    images = np.unique(rows["image"])
    if len(images) == 0:
        return float("nan"), float("nan")
    by_image = {im: rows[rows["image"] == im] for im in images}
    rng = np.random.RandomState(seed)
    accs = []
    for _ in range(n_boot):
        sample = np.concatenate([by_image[im] for im in rng.choice(images, len(images))])
        accs.append(accuracy(sample, method))
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def summary():
    data = np.genfromtxt(PAIRS_CSV, delimiter=",", names=True, dtype=None, encoding=None)
    data = data[np.isin(data["image"], list(read_done()))]
    results = []
    for kind in ["gt_masks", "pred_segments", "pred_planes"]:
        for subset in ["all", "adjacent"]:
            rows = data[data["kind"] == kind]
            if subset == "adjacent":
                rows = rows[rows["adjacent"] == 1]
            for m in METHODS:
                lo, hi = bootstrap_ci(rows, m)
                results.append({"kind": kind, "pairs": subset, "method": m, "n_pairs": int(len(rows)),
                                "n_images": int(len(np.unique(rows["image"]))),
                                "accuracy": round(accuracy(rows, m), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
                r = results[-1]
                print(f"{kind:14s} {subset:9s} {m:15s} acc={r['accuracy']:.3f} "
                      f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  pairs={r['n_pairs']} images={r['n_images']}")
    with open(os.path.join(RESULT_DIR, "nyu_results.json"), "w") as fh:
        json.dump(results, fh, indent=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    if "--summary" not in sys.argv:
        run()
    summary()
