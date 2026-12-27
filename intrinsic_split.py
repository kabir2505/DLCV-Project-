# Albedo / shading split for every layer with a simple Retinex idea: shading changes slowly, albedo
# changes at edges. Shading = blurred log brightness, albedo = image / shading.
# "global" blurs the whole image, "layered" only averages pixels inside the same layer.
# Run layers.py first (this script reads its layer maps from outputs/).
#   python intrinsic_split.py [image names]
import os
import sys
import json
import numpy as np
import cv2
from PIL import Image
from common import OUT_DIR, list_images, save_rgba

SIGMA_FRAC = 0.04   # blur sigma as a fraction of the longer image side (25.6 px for 640 px)
EPS = 1e-4


def to_linear(img):
    return (img / 255.0) ** 2.2     # undo the gamma of the sRGB image (approximately)


def to_srgb(x):
    return (np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def log_luminance(lin):
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    return np.log(lum + EPS)


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def finish(lin, log_shading):
    shading = np.exp(log_shading)
    albedo = lin / shading[..., None]
    # A*S = (2A)*(S/2), so the scale is not fixed. We set the 99th percentile of the albedo to 1.
    scale = np.percentile(albedo, 99)
    if scale <= 0:      # e.g. an all-black image
        scale = 1.0
    return albedo / scale, shading * scale


def retinex_global(lin, sigma):
    return finish(lin, blur(log_luminance(lin), sigma))


def retinex_layered(lin, index_map, sigma):
    log_l = log_luminance(lin)
    log_s = np.zeros_like(log_l)
    for k in np.unique(index_map):
        inside = index_map == k
        m = inside.astype(np.float64)
        # blur(values * mask) / blur(mask) = average over pixels of this layer only
        num = blur(log_l * m, sigma)
        den = blur(m, sigma)
        log_s[inside] = num[inside] / np.maximum(den[inside], 1e-8)
    return finish(lin, log_s)


def shading_variation(shading):
    # mean distance of log shading from its median (the true shading of the flat scenes is constant,
    # so there this is the error)
    log_s = np.log(shading)
    return float(np.abs(log_s - np.median(log_s)).mean())


def process(name):
    out_dir = os.path.join(OUT_DIR, os.path.splitext(name)[0])
    img = np.array(Image.open(os.path.join(out_dir, "input.png")).convert("RGB"))
    index_map = np.array(Image.open(os.path.join(out_dir, "layer_index.png")))
    with open(os.path.join(out_dir, "layers.json")) as f:
        layers = json.load(f)["layers"]

    lin = to_linear(img.astype(np.float64))
    sigma = SIGMA_FRAC * max(img.shape[:2])
    results = {"image": name, "sigma": round(sigma, 1)}
    for method in ["global", "layered"]:
        if method == "global":
            albedo, shading = retinex_global(lin, sigma)
        else:
            albedo, shading = retinex_layered(lin, index_map, sigma)

        # albedo * shading should give back the linear image (before saving to png)
        results[method + "_recon_error"] = float(np.abs(albedo * shading[..., None] - lin).max())
        results[method + "_shading_variation"] = round(shading_variation(shading), 4)

        method_dir = os.path.join(out_dir, "intrinsic", method)
        os.makedirs(method_dir, exist_ok=True)
        # the pngs are for looking at: sRGB, clipped, and the shading is rescaled
        albedo_img = to_srgb(albedo)
        shading_img = to_srgb(shading / np.percentile(shading, 99))
        shading_img = np.dstack([shading_img] * 3)
        Image.fromarray(albedo_img).save(os.path.join(method_dir, "albedo.png"))
        Image.fromarray(shading_img).save(os.path.join(method_dir, "shading.png"))
        # one albedo and one shading RGBA image per layer, with the layer's mask as alpha
        for l in layers:
            mask = index_map == l["layer"]
            save_rgba(os.path.join(method_dir, "albedo_" + l["file"]), albedo_img, mask)
            save_rgba(os.path.join(method_dir, "shading_" + l["file"]), shading_img, mask)
    return results


if __name__ == "__main__":
    names = sys.argv[1:] or list_images()
    all_results = []
    for name in names:
        r = process(name)
        print(f"{name:32s} recon err global={r['global_recon_error']:.1e} layered={r['layered_recon_error']:.1e}  "
              f"shading variation global={r['global_shading_variation']:.3f} "
              f"layered={r['layered_shading_variation']:.3f}")
        all_results.append(r)
    if len(names) == len(list_images()):     # only overwrite the summary after a full run
        with open(os.path.join(OUT_DIR, "intrinsic_summary.json"), "w") as f:
            json.dump(all_results, f, indent=1)
