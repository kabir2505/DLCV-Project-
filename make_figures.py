# Makes all figures for the report (saved in report/figures/) and a text file with the numbers
# quoted in the report (outputs/results_summary.txt). Run layers.py, layers.py --no-planes,
# intrinsic_split.py and eval_nyu.py first.
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
from common import OUT_DIR, GROUP_COLORS, GROUP_NAMES, list_images

FIG_DIR = os.path.join("report", "figures")
OVERVIEW = "coco_people_235241"
EXAMPLES = ["coco_people_476514", "coco_animals_149568", "coco_vehicles_144300", "coco_furniture_172877"]
PLANES_EXAMPLE = "coco_people_229601"
PARALLAX = ["coco_animals_458755", "coco_furniture_453001"]
INTRINSIC = ["coco_animals_149568", "coco_furniture_172877", "flat_room"]
INTRINSIC_LAYERS = "coco_animals_149568"
STYLIZED = ["stylized_autumn-run", "stylized_cozy", "stylized_rain-city", "stylized_the-market", "flat_street", "flat_room"]
FAILURES = ["coco_vehicles_400803", "coco_furniture_309678"]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8})


def load(name, file):
    return np.array(Image.open(os.path.join(OUT_DIR, name, file)))


def layer_info(name, root=OUT_DIR):
    with open(os.path.join(root, name, "layers.json")) as f:
        return json.load(f)


def on_checker(rgba, size=16):
    # put an RGBA image on a grey checkerboard so the transparent parts are visible
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    board = np.where(((yy // size) + (xx // size)) % 2 == 0, 225, 180)[..., None].repeat(3, 2)
    a = rgba[..., 3:] / 255.0
    return (a * rgba[..., :3] + (1 - a) * board).astype(np.uint8)


def show(ax, img, title=None):
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)


def group_legend(fig, y=0.0):
    handles = [Patch(color=np.array(GROUP_COLORS[g]) / 255, label=g) for g in GROUP_NAMES]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, y))


def layer_colors(index_map, seed=3):
    colors = np.random.RandomState(seed).randint(40, 230, (256, 3)).astype(np.uint8)
    return colors[index_map]


def exploded_view(name, max_layers=8):
    # draw the layers as a stack of sheets, nearest one in front (bottom left)
    info = layer_info(name)["layers"][:max_layers]
    layers = [load(name, os.path.join("layers", l["file"])) for l in info]
    h, w = layers[0].shape[:2]
    scale = 0.55
    lh, lw = int(h * scale), int(w * scale)
    step_x, step_y = 34, 26
    n = len(layers)
    canvas = np.full((lh + step_y * (n - 1) + 4, lw + step_x * (n - 1) + 4, 3), 255, np.uint8)
    for k in reversed(range(n)):           # paste far layers first
        rgba = np.array(Image.fromarray(layers[k]).resize((lw, lh)))
        x0, y0 = step_x * k, step_y * (n - 1 - k)
        tile = on_checker(rgba, size=8)
        # make the empty part of each sheet lighter so the stack is easy to read
        a = rgba[..., 3:] / 255.0
        tile = (a * tile + (1 - a) * (0.5 * tile + 0.5 * 255)).astype(np.uint8)
        canvas[y0:y0 + lh, x0:x0 + lw] = tile
        canvas[y0:y0 + lh, [x0, x0 + lw - 1]] = 60
        canvas[[y0, y0 + lh - 1], x0:x0 + lw] = 60
    return canvas


def fig_overview():
    name = OVERVIEW
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.6, 1]})
    show(axes[0], load(name, "input.png"), "(a) input")
    show(axes[1], load(name, "groups.png"), "(b) semantic groups")
    show(axes[2], load(name, "depth.png"), "(c) depth (bright = near)")
    show(axes[3], exploded_view(name), "(d) RGBA layers, nearest in front")
    show(axes[4], load(name, "parallax_right_filled.png"), "(e) re-composed with parallax")
    group_legend(fig, -0.02)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, "overview.png"), dpi=200)
    plt.close(fig)


def fig_examples(n_layers=5):
    fig, axes = plt.subplots(len(EXAMPLES), 3 + n_layers, figsize=(11, 1.45 * len(EXAMPLES)))
    for r, name in enumerate(EXAMPLES):
        info = layer_info(name)["layers"]
        show(axes[r, 0], load(name, "input.png"), "input" if r == 0 else None)
        show(axes[r, 1], load(name, "groups.png"), "groups" if r == 0 else None)
        show(axes[r, 2], load(name, "depth.png"), "depth" if r == 0 else None)
        for k in range(n_layers):
            ax = axes[r, 3 + k]
            if k < len(info):
                show(ax, on_checker(load(name, os.path.join("layers", info[k]["file"]))))
                label = info[k]["label"].replace("-merged", "").replace("-other", "")
                if info[k]["plane"] >= 0:
                    label += f" (plane {info[k]['plane']})"
                ax.set_xlabel(f"{k}: {label}", fontsize=7)
            else:
                ax.axis("off")
            if r == 0:
                ax.set_title(f"layer {k}" + (" (nearest)" if k == 0 else ""))
    group_legend(fig, -0.01)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIG_DIR, "examples.png"), dpi=200)
    plt.close(fig)


def fig_planes():
    name = PLANES_EXAMPLE
    no_planes = os.path.join(OUT_DIR + "_no_planes", name)
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.2))
    show(axes[0], load(name, "input.png"), "input")
    idx0 = np.array(Image.open(os.path.join(no_planes, "layer_index.png")))
    idx1 = load(name, "layer_index.png")
    show(axes[1], layer_colors(idx0), f"without planes ({idx0.max() + 1} layers)")
    show(axes[2], layer_colors(idx1), f"with planes ({idx1.max() + 1} layers)")
    show(axes[3], load(name, "depth.png"), "depth")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "planes.png"), dpi=200)
    plt.close(fig)


def fig_parallax():
    fig, axes = plt.subplots(len(PARALLAX), 4, figsize=(9, 1.75 * len(PARALLAX)))
    titles = ["input", "pixels to fill (white)", "parallax, holes not filled", "parallax, holes filled"]
    for r, name in enumerate(PARALLAX):
        ims = [load(name, "input.png"), load(name, "inpaint_mask.png"),
               load(name, "parallax_right_holes.png"), load(name, "parallax_right_filled.png")]
        for c in range(4):
            show(axes[r, c], ims[c], titles[c] if r == 0 else None)
        axes[r, 1].images[0].set_cmap("gray")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "parallax.png"), dpi=200)
    plt.close(fig)


def fig_intrinsic():
    cols = [("input.png", "input"), ("intrinsic/global/albedo.png", "albedo (global)"),
            ("intrinsic/global/shading.png", "shading (global)"),
            ("intrinsic/layered/albedo.png", "albedo (layer-aware)"),
            ("intrinsic/layered/shading.png", "shading (layer-aware)")]
    fig, axes = plt.subplots(len(INTRINSIC), len(cols), figsize=(10, 1.6 * len(INTRINSIC)))
    for r, name in enumerate(INTRINSIC):
        for c, (file, title) in enumerate(cols):
            show(axes[r, c], load(name, file), title if r == 0 else None)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "intrinsic.png"), dpi=200)
    plt.close(fig)


def crop_to_alpha(rgba, pad=8):
    ys, xs = np.nonzero(rgba[..., 3])
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, rgba.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, rgba.shape[1])
    return rgba[y0:y1, x0:x1]


def fig_intrinsic_layers(n_layers=4):
    name = INTRINSIC_LAYERS
    objects = [l for l in layer_info(name)["layers"] if l["group"] != "background"]
    info = sorted(objects, key=lambda l: -l["area"])[:n_layers]     # the largest object layers
    fig, axes = plt.subplots(3, len(info), figsize=(2.0 * len(info), 5.0))
    for c, l in enumerate(info):
        files = [os.path.join("layers", l["file"]), os.path.join("intrinsic", "layered", "albedo_" + l["file"]),
                 os.path.join("intrinsic", "layered", "shading_" + l["file"])]
        for r, file in enumerate(files):
            show(axes[r, c], on_checker(crop_to_alpha(load(name, file)), size=6),
                 f"layer {l['layer']}: {l['label']}" if r == 0 else None)
    axes[0, 0].set_ylabel("RGBA layer")
    axes[1, 0].set_ylabel("albedo")
    axes[2, 0].set_ylabel("shading")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "intrinsic_layers.png"), dpi=200)
    plt.close(fig)


def fig_stylized():
    fig, axes = plt.subplots(3, len(STYLIZED), figsize=(2.0 * len(STYLIZED), 4.4))
    for c, name in enumerate(STYLIZED):
        show(axes[0, c], load(name, "input.png"), name.replace("stylized_", "").replace("_", " "))
        show(axes[1, c], load(name, "groups.png"))
        show(axes[2, c], load(name, "depth.png"))
    axes[0, 0].set_ylabel("input")
    axes[1, 0].set_ylabel("groups")
    axes[2, 0].set_ylabel("depth")
    group_legend(fig, -0.01)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(FIG_DIR, "stylized.png"), dpi=200)
    plt.close(fig)


def fig_failures():
    fig, axes = plt.subplots(len(FAILURES), 3, figsize=(6.6, 1.75 * len(FAILURES)))
    for r, name in enumerate(FAILURES):
        show(axes[r, 0], load(name, "input.png"), "input" if r == 0 else None)
        show(axes[r, 1], load(name, "groups.png"), "groups" if r == 0 else None)
        show(axes[r, 2], load(name, "depth.png"), "depth" if r == 0 else None)
        axes[r, 0].set_ylabel(f"({chr(97 + r)})")
    group_legend(fig, -0.01)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(FIG_DIR, "failures.png"), dpi=200)
    plt.close(fig)


NICE = {"small_median": "Small, median", "small_mean": "Small, mean", "small_p90": "Small, 90th pct.",
        "base_median": "Base, median", "base_mean": "Base, mean", "base_p90": "Base, 90th pct.",
        "lower_in_image": "lower in image"}

# Boxes (x0, y0, x1, y1) that lie inside one drawn part of the flat scenes (see get_data.py), and pairs
# (near part, far part) where we know from the drawing which part covers the other.
FLAT_BOXES = {
    "flat_street": {"sky": (20, 20, 480, 100), "hills": (560, 280, 630, 315), "house": (200, 220, 260, 260),
                    "tree": (415, 205, 455, 245), "grass": (0, 325, 130, 375), "person": (508, 328, 532, 370),
                    "road": (0, 455, 160, 475), "car": (180, 395, 390, 425)},
    "flat_room": {"wall": (10, 200, 70, 320), "floor": (10, 340, 140, 470), "chair": (152, 230, 168, 300),
                  "table": (320, 272, 520, 283), "cat": (395, 405, 435, 435)},
}
FLAT_PAIRS = {
    "flat_street": [("car", "road"), ("person", "grass"), ("tree", "hills"), ("house", "hills"),
                    ("hills", "sky"), ("house", "sky"), ("tree", "sky")],
    "flat_room": [("chair", "wall"), ("table", "wall"), ("cat", "wall"), ("cat", "floor")],
}


def flat_depth_check():
    lines = []
    for name, boxes in FLAT_BOXES.items():
        disp = np.load(os.path.join(OUT_DIR, name, "disparity.npy"))
        med = {part: float(np.median(disp[y0:y1, x0:x1])) for part, (x0, y0, x1, y1) in boxes.items()}
        right = [(near, far) for near, far in FLAT_PAIRS[name] if med[near] > med[far]]
        wrong = [(near, far) for near, far in FLAT_PAIRS[name] if med[near] <= med[far]]
        order = sorted(med, key=lambda p: -med[p])
        lines.append(f"  {name}: {len(right)}/{len(FLAT_PAIRS[name])} known pairs right; wrong: {wrong}; "
                     f"order by median disparity (near->far): {order}")
    return lines


def write_nyu_table(results):
    # writes report/nyu_table.tex, which the report includes with \input
    kinds = [("gt_masks", "all"), ("gt_masks", "adjacent"), ("pred_segments", "all"),
             ("pred_segments", "adjacent"), ("pred_planes", "all"), ("pred_planes", "adjacent")]
    get = {(r["kind"], r["pairs"], r["method"]): r for r in results}
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{GT masks} & \multicolumn{2}{c}{Predicted segments} & \multicolumn{2}{c}{Predicted + planes} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Closeness score & all & adjacent & all & adjacent & all & adjacent \\", r"\midrule"]
    for m in NICE:
        accs = [get[(k, p, m)]["accuracy"] for k, p in kinds]
        best = [max(get[(k, p, mm)]["accuracy"] for mm in NICE) for k, p in kinds]
        cells = [(r"\textbf{%.1f}" if a == b else "%.1f") % (100 * a) for a, b in zip(accs, best)]
        lines.append(f"{NICE[m].replace('%', chr(92) + '%')} & " + " & ".join(cells) + r" \\")
        if m in ("small_p90", "base_p90"):
            lines.append(r"\midrule")
    lines.append(r"\midrule")
    lines.append("pairs & " + " & ".join(f"{get[(k, p, 'base_median')]['n_pairs']:,}".replace(",", "{,}")
                                         for k, p in kinds) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join("report", "nyu_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def fig_nyu(results):
    methods = list(NICE)
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    width = 0.38
    for k, subset in enumerate(["all", "adjacent"]):
        rows = [next(r for r in results if r["kind"] == "gt_masks" and r["pairs"] == subset and r["method"] == m)
                for m in methods]
        acc = np.array([r["accuracy"] for r in rows])
        err = np.array([[r["accuracy"] - r["ci_low"] for r in rows], [r["ci_high"] - r["accuracy"] for r in rows]])
        x = np.arange(len(methods)) + (k - 0.5) * width
        ax.bar(x, acc, width, yerr=err, capsize=2, label=f"{subset} pairs (n={rows[0]['n_pairs']})")
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.text(len(methods) - 0.5, 0.51, "chance", color="gray", ha="right", fontsize=7)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([NICE[m] for m in methods], rotation=20, ha="right")
    ax.set_ylabel("pairwise order accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "nyu_accuracy.png"), dpi=200)
    plt.close(fig)


def write_summary(results):
    lines = []
    rows = [layer_info(os.path.splitext(n)[0]) for n in list_images()]
    photo = [r for r in rows if r["image"].startswith("coco")]
    n_segments = [r["num_segments"] for r in rows]
    lines.append(f"images: {len(rows)} (photos {len(photo)})")
    lines.append(f"all partitions ok: {all(r['partition_ok'] for r in rows)}; "
                 f"max recon error (0-255): {max(r['recon_max_error'] for r in rows)}")
    lines.append(f"layers per image (with planes): mean {np.mean([r['num_layers'] for r in rows]):.1f}, "
                 f"min {min(r['num_layers'] for r in rows)}, max {max(r['num_layers'] for r in rows)}")
    lines.append(f"segments per image before planes: mean {np.mean(n_segments):.1f}; "
                 f"images with at least one split region: {sum(any(l['plane'] >= 0 for l in r['layers']) for r in rows)}")
    lines.append(f"photos only: layers mean {np.mean([r['num_layers'] for r in photo]):.1f}")
    lines.append(f"unlabeled fraction (before filling): mean {np.mean([r['unlabeled_fraction'] for r in rows]):.3f}, "
                 f"max {max(r['unlabeled_fraction'] for r in rows):.3f}")
    lines.append(f"seg seconds mean {np.mean([r['seg_seconds'] for r in rows]):.1f}, "
                 f"depth seconds mean {np.mean([r['depth_seconds'] for r in rows]):.1f}")
    lines.append(f"inpainted fraction: mean {np.mean([r['inpainted_fraction'] for r in rows]):.3f}, "
                 f"max {max(r['inpainted_fraction'] for r in rows):.3f}")
    counts = {g: 0 for g in GROUP_NAMES}
    for r in rows:
        for l in r["layers"]:
            counts[l["group"]] += 1
    lines.append("layers per group (all images): " + ", ".join(f"{g} {c}" for g, c in counts.items()))
    lines.append("depth check on the flat scenes (pairs known from the drawing):")
    lines += flat_depth_check()
    lines.append("per domain: n, mean segments, mean layers, mean unlabeled, mean inpainted, mean seg s, mean depth s")
    for domain, prefix in [("photo", "coco"), ("painting", "stylized"), ("flat", "flat")]:
        d = [r for r in rows if r["image"].startswith(prefix)]
        lines.append(f"  {domain:9s} {len(d):2d} {np.mean([r['num_segments'] for r in d]):5.1f} "
                     f"{np.mean([r['num_layers'] for r in d]):5.1f} {np.mean([r['unlabeled_fraction'] for r in d]):.3f} "
                     f"{np.mean([r['inpainted_fraction'] for r in d]):.3f} {np.mean([r['seg_seconds'] for r in d]):5.1f} "
                     f"{np.mean([r['depth_seconds'] for r in d]):5.1f}")
    lines.append("")
    lines.append("per image: name, layers, groups")
    for r in rows:
        labels = [l["label"] + (f"[p{l['plane']}]" if l["plane"] >= 0 else "") for l in r["layers"]]
        lines.append(f"  {r['image']}: {r['num_layers']} layers: " + ", ".join(labels))

    with open(os.path.join(OUT_DIR, "intrinsic_summary.json")) as f:
        intr = json.load(f)
    lines.append("")
    lines.append("intrinsic: max recon error global %.2e layered %.2e" % (
        max(r["global_recon_error"] for r in intr), max(r["layered_recon_error"] for r in intr)))
    for r in intr:
        if r["image"].startswith("flat"):
            lines.append(f"  {r['image']}: shading variation global {r['global_shading_variation']:.4f}, "
                         f"layered {r['layered_shading_variation']:.4f}")
    lines.append(f"  mean shading variation over photos: global "
                 f"{np.mean([r['global_shading_variation'] for r in intr if r['image'].startswith('coco')]):.4f}, layered "
                 f"{np.mean([r['layered_shading_variation'] for r in intr if r['image'].startswith('coco')]):.4f}")

    lines.append("")
    lines.append("NYU (kind, pairs, method, accuracy [95% CI], n_pairs, n_images)")
    for r in results:
        lines.append(f"  {r['kind']:14s} {r['pairs']:9s} {r['method']:15s} {r['accuracy']:.3f} "
                     f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] {r['n_pairs']} {r['n_images']}")
    with open(os.path.join(OUT_DIR, "results_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    nyu_file = os.path.join(OUT_DIR, "nyu", "nyu_results.json")
    nyu_results = []
    if os.path.exists(nyu_file):
        with open(nyu_file) as f:
            nyu_results = json.load(f)
    else:
        print("no NYU results yet: skipping the NYU figure")
    fig_overview()
    fig_examples()
    fig_planes()
    fig_parallax()
    fig_intrinsic()
    fig_intrinsic_layers()
    fig_stylized()
    fig_failures()
    if nyu_results:
        fig_nyu(nyu_results)
        write_nyu_table(nyu_results)
    write_summary(nyu_results)
