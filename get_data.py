# Downloads / creates all the data used in the project.
#   1. 20 COCO val2017 photos (5 per group), picked at random with a fixed seed
#   2. 4 stylized illustrations from Pepper&Carrot by David Revoy (CC BY 4.0)
#   3. 2 simple flat-graphics scenes that we draw ourselves
#   4. the NYU Depth V2 labeled set (2.97 GB) for the depth-order evaluation
import os
import csv
import json
import random
import zipfile
import urllib.request
from collections import defaultdict
from PIL import Image, ImageDraw
from common import DATA_DIR, IMAGE_DIR

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
NYU_URL = "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"
PC_URL = "https://www.peppercarrot.com/0_sources/0ther/artworks/low-res/{}_by-David-Revoy.jpg"
PC_ARTWORKS = ["2022-02-21_The-market", "2020-09-06_Autumn-Run", "2023-11-22_Cozy", "2022-12-06_Rain-City"]

# COCO supercategory used to pick images for each of our groups
COCO_GROUPS = {"people": "person", "animals": "animal", "vehicles": "vehicle", "furniture": "furniture"}


def download(url, path):
    if os.path.exists(path):
        return
    print("downloading", url)
    urllib.request.urlretrieve(url, path + ".part")
    os.rename(path + ".part", path)


def pick_coco_images(n_per_group=5, seed=0):
    # uses the COCO ground-truth annotations to find images that clearly show each group
    zip_path = os.path.join(DATA_DIR, "annotations_trainval2017.zip")
    download(COCO_ANN_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        coco = json.loads(z.read("annotations/instances_val2017.json"))

    supercat = {c["id"]: c["supercategory"] for c in coco["categories"]}
    licence_name = {l["id"]: l["name"] for l in coco["licenses"]}
    images = {im["id"]: im for im in coco["images"]}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        if not a["iscrowd"]:
            anns[a["image_id"]].append(a)

    rng = random.Random(seed)
    rows = []
    taken = set()
    for group, sc in COCO_GROUPS.items():
        candidates = []
        for img_id in sorted(anns):
            im = images[img_id]
            # licences 3 and 6 are "NoDerivs": we are not allowed to publish edited versions
            if im["license"] in (3, 6) or img_id in taken:
                continue
            objs = anns[img_id]
            if not 2 <= len(objs) <= 12:   # not too empty, not too cluttered
                continue
            # the group must cover at least 5% of the image
            big = [a for a in objs if supercat[a["category_id"]] == sc
                   and a["area"] > 0.05 * im["width"] * im["height"]]
            if big:
                candidates.append(img_id)
        rng.shuffle(candidates)
        for img_id in candidates[:n_per_group]:
            im = images[img_id]
            name = f"coco_{group}_{img_id}.jpg"
            download(im["coco_url"], os.path.join(IMAGE_DIR, name))
            taken.add(img_id)
            rows.append([name, "photo", group, im["coco_url"], licence_name[im["license"]], im["flickr_url"]])
        print(f"{group}: {len(candidates)} candidates, picked {n_per_group}")
    return rows


def get_pepper_carrot():
    rows = []
    for art in PC_ARTWORKS:
        name = "stylized_" + art[11:].lower() + ".jpg"
        download(PC_URL.format(art), os.path.join(IMAGE_DIR, name))
        rows.append([name, "stylized", "-", PC_URL.format(art), "CC BY 4.0", "David Revoy, Pepper&Carrot"])
    return rows


def draw_flat_street(path):
    # drawn back to front, so we know the order: car (nearest), person, tree, house, hills, sky
    im = Image.new("RGB", (640, 480), (135, 206, 235))           # sky
    d = ImageDraw.Draw(im)
    d.ellipse([500, 40, 580, 120], fill=(255, 215, 60))            # sun
    d.ellipse([-100, 220, 300, 420], fill=(120, 170, 110))         # hills
    d.ellipse([200, 230, 760, 430], fill=(100, 155, 95))
    d.rectangle([0, 320, 640, 380], fill=(110, 190, 90))           # grass
    d.rectangle([140, 210, 320, 340], fill=(240, 220, 180))        # house
    d.polygon([(125, 215), (230, 140), (335, 215)], fill=(200, 60, 50))
    d.rectangle([210, 270, 250, 340], fill=(120, 80, 50))
    d.rectangle([160, 235, 195, 265], fill=(170, 220, 250))
    d.rectangle([270, 235, 305, 265], fill=(170, 220, 250))
    d.rectangle([425, 250, 445, 350], fill=(110, 70, 40))          # tree
    d.ellipse([380, 170, 490, 280], fill=(50, 130, 60))
    d.rectangle([0, 380, 640, 480], fill=(105, 105, 110))          # road
    for x in range(20, 640, 80):
        d.rectangle([x, 427, x + 40, 433], fill=(250, 250, 250))
    d.ellipse([508, 300, 532, 324], fill=(240, 200, 170))          # person
    d.rectangle([505, 324, 535, 375], fill=(60, 90, 200))
    d.rectangle([508, 375, 518, 410], fill=(40, 40, 60))
    d.rectangle([522, 375, 532, 410], fill=(40, 40, 60))
    d.rectangle([170, 390, 400, 450], fill=(210, 40, 40))          # car
    d.polygon([(215, 390), (240, 350), (330, 350), (360, 390)], fill=(190, 30, 30))
    d.polygon([(245, 388), (260, 360), (310, 360), (335, 388)], fill=(180, 220, 240))
    d.ellipse([195, 430, 245, 480], fill=(30, 30, 30))
    d.ellipse([325, 430, 375, 480], fill=(30, 30, 30))
    im.save(path)


def draw_flat_room(path):
    # cat (nearest), chair, table, window/picture on the wall (farthest)
    im = Image.new("RGB", (640, 480), (235, 225, 200))             # wall
    d = ImageDraw.Draw(im)
    d.rectangle([0, 330, 640, 480], fill=(170, 120, 80))           # floor
    d.rectangle([380, 60, 560, 200], fill=(250, 250, 250))         # window
    d.rectangle([390, 70, 550, 190], fill=(150, 200, 240))
    d.rectangle([80, 90, 200, 180], fill=(90, 60, 40))             # picture
    d.rectangle([90, 100, 190, 170], fill=(240, 180, 90))
    d.rectangle([300, 270, 560, 285], fill=(130, 85, 50))          # table
    d.rectangle([315, 285, 330, 380], fill=(130, 85, 50))
    d.rectangle([530, 285, 545, 380], fill=(130, 85, 50))
    d.rectangle([150, 220, 170, 400], fill=(60, 110, 160))         # chair
    d.rectangle([150, 310, 250, 330], fill=(60, 110, 160))
    d.rectangle([230, 330, 250, 400], fill=(60, 110, 160))
    d.ellipse([360, 380, 470, 460], fill=(240, 150, 60))           # cat
    d.ellipse([440, 350, 500, 410], fill=(240, 150, 60))
    d.polygon([(445, 365), (450, 335), (465, 357)], fill=(240, 150, 60))
    d.polygon([(475, 357), (490, 335), (495, 365)], fill=(240, 150, 60))
    d.ellipse([455, 370, 463, 378], fill=(20, 20, 20))
    d.ellipse([477, 370, 485, 378], fill=(20, 20, 20))
    im.save(path)


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)

    rows = pick_coco_images()
    rows += get_pepper_carrot()
    draw_flat_street(os.path.join(IMAGE_DIR, "flat_street.png"))
    draw_flat_room(os.path.join(IMAGE_DIR, "flat_room.png"))
    rows.append(["flat_street.png", "flat", "-", "drawn by get_data.py", "-", "-"])
    rows.append(["flat_room.png", "flat", "-", "drawn by get_data.py", "-", "-"])

    with open(os.path.join("data", "image_list.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "domain", "coco_group", "url", "licence", "credit"])
        writer.writerows(rows)

    download(NYU_URL, os.path.join(DATA_DIR, "nyu_depth_v2_labeled.mat"))
    print("done:", len(rows), "images")
