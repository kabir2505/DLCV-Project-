# Layered Representations from a Single Image (DLCV project)

Kabir Jamadar (22F3001138)

Turns one RGB image into a stack of RGBA layers that are grouped by meaning (people, animals,
vehicles, furniture, other objects, background), ordered from near to far, and split into
albedo and shading. Only pretrained models are used (no training), and everything runs on a CPU.

## Files

| file | purpose |
|---|---|
| `common.py` | paths, model names, class-to-group mapping, small helpers |
| `get_data.py` | downloads the COCO / Pepper&Carrot test images, draws the two flat scenes, downloads NYU Depth V2 |
| `layers.py` | segmentation + depth + near-to-far RGBA layers, depth planes, inpainted background, parallax |
| `intrinsic_split.py` | albedo / shading for every layer (global and layer-aware Retinex) |
| `eval_nyu.py` | depth-order accuracy on 300 NYU Depth V2 images |
| `make_figures.py` | all report figures and `outputs/results_summary.txt` |

## How to run

```
conda create -n cv_layers -c conda-forge python=3.11 "pytorch=*=cpu*" torchvision matplotlib pyyaml
conda activate cv_layers
pip install -r requirements.txt

python get_data.py                          # ~3.2 GB, set CV_DATA=<folder> to keep the big files elsewhere
                                            # (CV_OUT=<folder> moves outputs/ in the same way)
python layers.py                            # outputs/<image>/...  (about 15-20 s per image on a laptop CPU)
python intrinsic_split.py                   # outputs/<image>/intrinsic/...
python layers.py --no-planes coco_people_229601.jpg   # only for the planes figure
python eval_nyu.py                          # outputs/nyu/... (about 1 h on CPU, resumes if stopped)
python make_figures.py                      # report/figures/, report/nyu_table.tex, outputs/results_summary.txt
```

Activate the environment before running (on Windows, numpy's maths libraries are only found when the
environment is active). Model weights are downloaded from Hugging Face on the first run. The random
image choices use fixed seeds, so the same images and NYU subset are picked every time.

To run on just one image, put it in `data/images/` and give its file name to both scripts:

```
python layers.py my_photo.jpg
python intrinsic_split.py my_photo.jpg
```

## Outputs

For every test image, `outputs/<image>/` contains (these are the deliverables of the assignment):

- `layers/NN_<group>_<label>.png`: the RGBA layers, `00` is the nearest. Background regions that were cut
  into depth planes have `_planeB` in the name (B = disparity bin, 3 = nearest).
- `intrinsic/global/` and `intrinsic/layered/`: `albedo_<layer file>` and `shading_<layer file>` for every layer,
  from the global and the layer-aware Retinex. These pngs are for viewing (sRGB, clipped, shading rescaled),
  so multiplying them does not give back the image exactly.
- `background_filled.png`: the background with all objects removed by inpainting (used for parallax).
- `layers.json`: class, group, area and median disparity of every layer, plus run times and checks.

`outputs/results_summary.txt` has all numbers used in the report, and `outputs/nyu/` has the NYU results
(`pairs.csv` with every evaluated pair, `nyu_results.json` with the accuracies, `done_images.txt` with the
finished images). Delete `outputs/nyu/` before running `eval_nyu.py` again with different settings.
When run locally, `layers.py` also writes a few extra visualisations (depth map, group map, parallax GIF) that
are not included in the submission.

## Image credits

COCO val2017 photos (Flickr, licences listed in `data/image_list.csv`; images with "NoDerivs"
licences were excluded). Stylized images: David Revoy, Pepper&Carrot, CC BY 4.0
(https://www.peppercarrot.com). The two flat scenes are drawn by `get_data.py`.
