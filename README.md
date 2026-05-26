# DENALI: A Dataset Enabling Non-Line-of-Sight Spatial Reasoning with Low-Cost LiDARs

<p align="center">
  <img src="assets/images/teaser.png" alt="Teaser" width="900">
</p>

<p align="center">
  <a href="https://nikhilbehari.github.io/denali/"><b>Project page</b></a>
  &nbsp;·&nbsp;
  <a href="https://forms.gle/4M3RQgeNWxPRSUkd8"><b>Dataset download</b></a>
</p>

> Behari, N., Rivero, D., Apostolides, L., Ghosh, S., Liang, P. P., & Raskar, R.
> *DENALI: A Dataset Enabling Non-Line-of-Sight Spatial Reasoning with Low-Cost
> LiDARs.* CVPR 2026 (Highlight).

DENALI is a dataset and benchmark for non-line-of-sight (NLOS) perception
using low-cost SPAD LiDARs. It captures 30 retroreflective objects across
two sizes, two grid resolutions (3x3 / 8x8), two lighting conditions, and
100 gantry locations, with calibrated AprilTag poses for both the SPAD and
a tracking RGB camera. This repository contains end-to-end code for capture,
training, evaluation, real-time inference, and a Mitsuba 3 digital-twin
renderer; the captured dataset is downloaded separately (see below).

## Capture setup

![Capture setup](assets/images/capture_setup.png)

A low-cost SPAD LiDAR illuminates a relay wall; the third-bounce return
in each pixel histogram (the small bumps after the direct-return peak)
carries enough signal for compact 1D-CNNs to localize, classify, and
size-classify the hidden object.

## Dataset objects

![Dataset objects](assets/images/dataset_objects.png)

The dataset spans 30 retroreflective shapes (10 letters, 10 numbers,
10 shapes) at two sizes (4 in. / 8 in.), with CAD meshes for digital-twin
rendering.

## Layout

```text
denali/
├── README.md
├── assets/         shared geometry and calibration
├── benchmark/      main + generalization benchmarks
├── capture/        SPAD + RealSense capture rig
├── digitaltwin/    Mitsuba 3 digital-twin renderer
├── gui/            live-inference web app
└── denali-data/    raw NLOS captures (download separately)
```

Each top-level package has its own README and dependency file.

## Data

> [!TIP]
> Download `denali-dataset-cvpr2026.tar.gz` from the
> [project page](https://nikhilbehari.github.io/denali/) and extract it
> inside `denali/`.

```bash
cd denali
tar xzf /path/to/denali-dataset-cvpr2026.tar.gz
```

The archive expands to a `denali-data/` folder; every package in this
repo reads from `denali-data/data/` by default:

```text
denali/denali-data/data/
├── A_4inch_3x3_lighton_NLOSdata/
├── A_4inch_3x3_lightoff_NLOSdata/
├── ...   (one folder per object × size × grid × light)
└── widerectangle_8inch_8x8_lighton_NLOSdata/
```

`benchmark/` reads from a pre-extracted dataset at
`benchmark/saved_dataset/`. Build it once from the raw captures:

```bash
cd benchmark
python -m main_table.scripts.build_dataset \
    --data-dir   ../denali-data/data \
    --output-dir saved_dataset
```

## Contents

| Folder                                  | Purpose                                                                                                      |
|-----------------------------------------|--------------------------------------------------------------------------------------------------------------|
| [`benchmark/`](benchmark/README.md)     | Main benchmark table (Sec. 4) and generalization analyses (Sec. 7).                                          |
| [`capture/`](capture/README.md)         | Drives the gantry, the TMF8828 SPAD, and the dual RealSenses to record the raw captures in `denali-data/data/`. |
| [`digitaltwin/`](digitaltwin/README.md) | Renders the calibrated capture scene in Mitsuba 3 alongside the captured RGB and SPAD histogram.             |
| [`gui/`](gui/README.md)                 | Dash + Plotly web app that runs the three inference heads live over any capture in `denali-data/data/`.      |

`assets/` contains shared geometry, calibration data, object meshes, and
figures used in this README.

## Live demo

The Dash app in [`gui/`](gui/) runs the three pretrained inference heads
(object class, object size, and 2D location) live over the captured 3x3
SPAD histograms:

<p align="center">
  <img src="assets/images/gui_walkthrough.gif" alt="GUI walkthrough" width="900">
</p>

## Citation

```bibtex
@inproceedings{behari2026denali,
  title     = {{DENALI}: A Dataset Enabling Non-Line-of-Sight Spatial Reasoning with Low-Cost LiDARs},
  author    = {Behari, Nikhil and Rivero, Diego and Apostolides, Luke and Ghosh, Suman and Liang, Paul Pu and Raskar, Ramesh},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026},
}
```
