# Turns each test image into a stack of RGBA layers ordered from near to far.
#   1. panoptic segmentation (Mask2Former)  -> segments with class labels
#   2. class label -> semantic group (people, animals, vehicles, furniture, objects, background)
#   3. monocular depth (Depth Anything V2)   -> one depth value per segment
#   4. sort segments near -> far and save every segment as an RGBA png
#   5. inpaint the background behind the objects and render a small parallax animation
import os
import sys
import json
import time
import numpy as np
import cv2
import torch
from PIL import Image
from scipy import ndimage
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation, AutoModelForDepthEstimation
from common import (SEG_MODEL, DEPTH_MODEL, IMAGE_DIR, OUT_DIR, GROUP_COLORS, get_group,
                    load_image, save_rgba, list_images)

MIN_AREA = 0.002      # segments below 0.2% of the image are dropped (their pixels are filled in later)
NUM_THING_CLASSES = 80  # in the COCO panoptic label list, ids 0-79 are things and 80-132 are stuff
NUM_PLANES = 4        # background regions are cut into at most this many depth planes
MIN_PLANE_AREA = 0.01 # a plane must cover at least 1% of the image


def load_models(seg_name=SEG_MODEL, depth_name=DEPTH_MODEL):
    seg_proc = AutoImageProcessor.from_pretrained(seg_name)
    seg_model = Mask2FormerForUniversalSegmentation.from_pretrained(seg_name).eval()
    depth_proc = AutoImageProcessor.from_pretrained(depth_name)
    depth_model = AutoModelForDepthEstimation.from_pretrained(depth_name).eval()
    return seg_proc, seg_model, depth_proc, depth_model


@torch.no_grad()
def segment(img, proc, model):
    # returns a map with one segment id per pixel, a list of segments, and the fraction of
    # pixels that had to be filled in
    # do_resize=False keeps the image's own size and aspect ratio (the default squashes it to 384x384)
    inputs = proc(images=img, return_tensors="pt", do_resize=False)
    outputs = model(**inputs)
    # the library's own stuff fusing can give two segments the same id, so we merge stuff ourselves
    result = proc.post_process_panoptic_segmentation(outputs, target_sizes=[img.shape[:2]],
                                                     label_ids_to_fuse=set())[0]
    seg = result["segmentation"].numpy().astype(int)

    segments = []
    first_stuff = {}     # stuff label -> id of the first segment with that label
    for s in result["segments_info"]:
        label = model.config.id2label[s["label_id"]]
        is_thing = s["label_id"] < NUM_THING_CLASSES
        if not is_thing and label in first_stuff:
            seg[seg == s["id"]] = first_stuff[label]
            continue
        if not is_thing:
            first_stuff[label] = s["id"]
        segments.append({"id": s["id"], "label": label, "is_thing": is_thing,
                         "group": get_group(label, is_thing), "score": round(float(s["score"]), 3)})
    segments = [s for s in segments if (seg == s["id"]).mean() >= MIN_AREA]

    if not segments:   # nothing found: the whole image becomes one background layer
        return np.zeros(seg.shape, int), [{"id": 0, "label": "unknown", "is_thing": False,
                                           "group": "background", "score": 0.0}], 1.0

    # leftover pixels (unlabeled or from dropped segments) go to the nearest stuff segment, so that
    # object masks don't grow into areas the model wasn't sure about
    kept = np.isin(seg, [s["id"] for s in segments])
    unlabeled_fraction = float(1 - kept.mean())
    if not kept.all():
        stuff = np.isin(seg, [s["id"] for s in segments if not s["is_thing"]])
        source = stuff if stuff.any() else kept
        _, (iy, ix) = ndimage.distance_transform_edt(~source, return_indices=True)
        seg = np.where(kept, seg, seg[iy, ix])
    return seg, segments, unlabeled_fraction


@torch.no_grad()
def predict_disparity(img, proc, model):
    # Depth Anything gives relative inverse depth (disparity), so bigger = closer
    inputs = proc(images=img, return_tensors="pt")
    outputs = model(**inputs)
    disp = proc.post_process_depth_estimation(outputs, target_sizes=[img.shape[:2]])[0]["predicted_depth"]
    return disp.numpy()


def segment_depth(disp, mask, stat="median"):
    values = disp[mask]
    if stat == "median":
        return float(np.median(values))
    if stat == "mean":
        return float(values.mean())
    if stat == "p90":
        return float(np.percentile(values, 90))
    raise ValueError(stat)


def split_into_planes(segments, disp, num_planes=NUM_PLANES):
    # Ground, walls etc. can go from near to far, so one depth value is not enough for them.
    # Cut the image's disparity range into equal bins and split each background segment along them.
    edges = np.linspace(disp.min(), disp.max(), num_planes + 1)
    band = np.digitize(disp, edges[1:-1])          # 0 .. num_planes-1
    result = []
    for s in segments:
        if s["group"] != "background":
            result.append(s)
            continue
        pieces = {b: s["mask"] & (band == b) for b in range(num_planes)}
        big = [b for b in pieces if pieces[b].mean() >= MIN_PLANE_AREA]
        if len(big) <= 1:
            result.append(s)
            continue
        # small pieces are added to the big piece with the closest bin
        for b in pieces:
            if b not in big and pieces[b].any():
                closest = min(big, key=lambda k: abs(k - b))
                pieces[closest] = pieces[closest] | pieces[b]
        for b in big:
            result.append(dict(s, mask=pieces[b], plane=b))
    return result


def composite(rgbs, alphas):
    # "over" compositing, layers given from far to near
    out = np.zeros(rgbs[0].shape, np.float64)
    for rgb, a in zip(rgbs, alphas):
        a = a[..., None].astype(np.float64)
        out = a * rgb + (1 - a) * out
    return out


def fill_background(img, object_mask):
    # remove all objects from the image with OpenCV inpainting (Telea's method)
    hole = cv2.dilate(object_mask.astype(np.uint8), np.ones((7, 7), np.uint8))  # 3 px margin around objects
    filled = cv2.inpaint(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), hole, 5, cv2.INPAINT_TELEA)
    return cv2.cvtColor(filled, cv2.COLOR_BGR2RGB), hole > 0


def shift(image, dx):
    # move an image sideways by dx whole pixels, the uncovered part becomes 0
    out = np.zeros_like(image)
    w = image.shape[1]
    if dx >= 0:
        out[:, dx:] = image[:, :w - dx]
    else:
        out[:, :w + dx] = image[:, -dx:]
    return out


def render_parallax(img, layer_masks, layer_disp, background, dx):
    # Move each layer sideways, near layers more than far ones (layers given far -> near).
    # Shifts are rounded to whole pixels so no colours from outside a mask get mixed in.
    # If background is None the uncovered holes stay black.
    d = np.array(layer_disp)
    weight = (d - d.min()) / (d.max() - d.min() + 1e-8)
    if background is None:
        frame = np.zeros(img.shape, np.float64)
    else:
        frame = background.astype(np.float64)       # the filled background stays still
    for mask, w in zip(layer_masks, weight):
        step = int(round(dx * w))
        moved_rgb = shift(img, step).astype(np.float64)
        moved_mask = shift(mask, step)[..., None]
        frame = np.where(moved_mask, moved_rgb, frame)
    return frame.clip(0, 255).astype(np.uint8)


def color_by_group(index_map, layers):
    vis = np.zeros(index_map.shape + (3,), np.uint8)
    for s in layers:
        vis[s["mask"]] = GROUP_COLORS[s["group"]]
    # draw thin dark borders between layers so instances of the same group stay visible
    edges = (index_map != np.roll(index_map, 1, 0)) | (index_map != np.roll(index_map, 1, 1))
    vis[edges] = (30, 30, 30)
    return vis


def process_image(name, models, out_root=OUT_DIR, use_planes=True, max_shift=16, n_frames=16):
    seg_proc, seg_model, depth_proc, depth_model = models
    img = load_image(os.path.join(IMAGE_DIR, name))
    out_dir = os.path.join(out_root, os.path.splitext(name)[0])
    layer_dir = os.path.join(out_dir, "layers")
    os.makedirs(layer_dir, exist_ok=True)

    t0 = time.time()
    seg, segments, unlabeled_fraction = segment(img, seg_proc, seg_model)
    t1 = time.time()
    disp = predict_disparity(img, depth_proc, depth_model)
    t2 = time.time()

    for s in segments:
        s["mask"] = seg == s["id"]
    num_segments = len(segments)
    if use_planes:
        segments = split_into_planes(segments, disp)
    for s in segments:
        s["area"] = round(float(s["mask"].mean()), 4)
        s["disparity"] = segment_depth(disp, s["mask"], "median")
    layers = sorted(segments, key=lambda s: -s["disparity"])    # near (large disparity) -> far

    # save one RGBA png per layer, layer 00 is the nearest
    index_map = np.zeros(seg.shape, np.uint8)
    info = []
    for k, s in enumerate(layers):
        clean = s["label"].replace("-merged", "").replace("-other", "").replace("-stuff", "").replace(" ", "_")
        if "plane" in s:
            clean += f"_plane{s['plane']}"
        fname = f"{k:02d}_{s['group']}_{clean}.png"
        save_rgba(os.path.join(layer_dir, fname), img, s["mask"])
        index_map[s["mask"]] = k
        info.append({"layer": k, "file": fname, "label": s["label"], "group": s["group"],
                     "plane": s.get("plane", -1), "score": s["score"], "area": s["area"],
                     "disparity": round(s["disparity"], 4)})

    # check that every pixel is in exactly one layer and that the saved pngs stack back into the input
    far_to_near = layers[::-1]
    coverage = np.sum([s["mask"] for s in layers], axis=0)
    partition_ok = bool((coverage == 1).all())
    saved = [np.array(Image.open(os.path.join(layer_dir, l["file"]))).astype(np.float64) for l in info[::-1]]
    recon = composite([p[..., :3] for p in saved], [p[..., 3] / 255 for p in saved])
    recon_error = float(np.abs(recon - img).max())

    # background with all non-background layers removed, used for parallax
    objects = np.zeros(seg.shape, bool)
    for s in layers:
        if s["group"] != "background":
            objects |= s["mask"]
    filled, hole = fill_background(img, objects)
    save_rgba(os.path.join(out_dir, "background_filled.png"), filled, np.ones(seg.shape, bool))

    masks = [s["mask"] for s in far_to_near]
    disps = [s["disparity"] for s in far_to_near]
    frames = [render_parallax(img, masks, disps, filled, max_shift * np.sin(2 * np.pi * t / n_frames))
              for t in range(n_frames)]
    frames_pil = [Image.fromarray(f) for f in frames]
    frames_pil[0].save(os.path.join(out_dir, "parallax.gif"), save_all=True,
                       append_images=frames_pil[1:], duration=80, loop=0)
    # extreme frames with and without hole filling, for the report
    Image.fromarray(render_parallax(img, masks, disps, filled, max_shift)).save(
        os.path.join(out_dir, "parallax_right_filled.png"))
    Image.fromarray(render_parallax(img, masks, disps, None, max_shift)).save(
        os.path.join(out_dir, "parallax_right_holes.png"))

    # visualisations and raw data used by the other scripts
    Image.fromarray(img).save(os.path.join(out_dir, "input.png"))
    Image.fromarray(color_by_group(index_map, layers)).save(os.path.join(out_dir, "groups.png"))
    d = (disp - disp.min()) / (disp.max() - disp.min() + 1e-8)
    Image.fromarray((cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1])).save(
        os.path.join(out_dir, "depth.png"))
    Image.fromarray(index_map).save(os.path.join(out_dir, "layer_index.png"))
    np.save(os.path.join(out_dir, "disparity.npy"), disp.astype(np.float32))
    Image.fromarray((hole * 255).astype(np.uint8)).save(os.path.join(out_dir, "inpaint_mask.png"))

    summary = {"image": name, "num_segments": num_segments, "num_layers": len(layers),
               "unlabeled_fraction": round(unlabeled_fraction, 4),
               "partition_ok": partition_ok, "recon_max_error": recon_error,
               "inpainted_fraction": round(float(hole.mean()), 4),
               "seg_seconds": round(t1 - t0, 2), "depth_seconds": round(t2 - t1, 2), "layers": info}
    with open(os.path.join(out_dir, "layers.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


if __name__ == "__main__":
    # python layers.py [--no-planes] [image names]
    # --no-planes keeps every background region as one layer (only used for one report figure)
    use_planes = "--no-planes" not in sys.argv
    out_root = OUT_DIR if use_planes else OUT_DIR + "_no_planes"
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list_images()
    torch.manual_seed(0)
    models = load_models()
    rows = []
    for name in names:
        s = process_image(name, models, out_root=out_root, use_planes=use_planes)
        groups = {}
        for l in s["layers"]:
            groups[l["group"]] = groups.get(l["group"], 0) + 1
        print(f"{name:32s} layers={s['num_layers']:2d} recon_err={s['recon_max_error']:.1f} "
              f"seg={s['seg_seconds']:.1f}s depth={s['depth_seconds']:.1f}s  {groups}")
        rows.append(s)
    if len(names) == len(list_images()):     # only overwrite the summary after a full run
        with open(os.path.join(out_root, "layers_summary.json"), "w") as f:
            json.dump([{k: v for k, v in r.items() if k != "layers"} for r in rows], f, indent=1)
