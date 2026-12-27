# Shared settings and small helper functions used by the other scripts.
import os
import numpy as np
from PIL import Image

# Big files (COCO annotations, NYU .mat) live here. Set the CV_DATA environment
# variable to keep them somewhere else (e.g. outside a synced OneDrive folder).
DATA_DIR = os.environ.get("CV_DATA", "data")
IMAGE_DIR = os.path.join("data", "images")   # the small test images
OUT_DIR = os.environ.get("CV_OUT", "outputs")  # can also be moved with the CV_OUT variable

SEG_MODEL = "facebook/mask2former-swin-large-coco-panoptic"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Base-hf"

# Images are resized so that the longer side is at most this many pixels.
MAX_SIDE = 640

# Semantic groups. Class names are the COCO panoptic names used by Mask2Former.
# Thing classes not listed here go to "objects", stuff classes go to "background".
PEOPLE = ["person"]
ANIMALS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]
VEHICLES = ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"]
FURNITURE = ["chair", "couch", "potted plant", "bed", "dining table", "toilet",
             "cabinet-merged", "table-merged", "shelf", "counter"]
GROUP_NAMES = ["people", "animals", "vehicles", "furniture", "objects", "background"]
GROUP_COLORS = {"people": (230, 60, 60), "animals": (240, 170, 30), "vehicles": (60, 120, 230),
                "furniture": (150, 90, 200), "objects": (60, 190, 120), "background": (150, 150, 150)}


def get_group(label, is_thing):
    if label in PEOPLE:
        return "people"
    if label in ANIMALS:
        return "animals"
    if label in VEHICLES:
        return "vehicles"
    if label in FURNITURE:
        return "furniture"
    return "objects" if is_thing else "background"


def load_image(path, max_side=MAX_SIDE):
    # load as RGB uint8 and shrink if the image is too big
    img = Image.open(path).convert("RGB")
    scale = max_side / max(img.size)
    if scale < 1:
        new_size = (round(img.width * scale), round(img.height * scale))
        img = img.resize(new_size, Image.LANCZOS)
    return np.array(img)


def save_rgba(path, rgb, alpha):
    # alpha can be a bool mask or 0-255. Colours under transparent pixels are set to 0,
    # you can't see them anyway and the files get much smaller.
    alpha = alpha.astype(np.uint8) * 255 if alpha.dtype == bool else alpha.astype(np.uint8)
    rgb = np.where(alpha[..., None] > 0, rgb, 0).astype(np.uint8)
    Image.fromarray(np.dstack([rgb, alpha])).save(path)


def list_images():
    return sorted(f for f in os.listdir(IMAGE_DIR) if f.lower().endswith((".jpg", ".png")))
