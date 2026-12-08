# YOLO-Based Agricultural UAV Image Analysis

An integrated deep-learning framework for **ground control point (GCP) detection, agricultural region identification, bounding-box accuracy assessment, and RGB-based feature extraction** from unmanned aerial vehicle (UAV) imagery.

## Overview

This repository contains the implementation of a comparative analysis framework using eight YOLOv10 and YOLO11 variants for agricultural UAV imagery. The framework integrates object detection, geometric accuracy evaluation, and quantitative RGB-derived feature characterization.

## Key Features

- **Object detection:** Automatic identification of Bean, Corn, GCP, and Harvested regions.
- **Model comparison:** Evaluation of YOLOv10n/s/m/l and YOLO11n/s/m/l.
- **Performance evaluation:** Precision, recall, F1-score, mAP50, mAP50–95, inference latency, and FPS.
- **Geometric evaluation:** Bounding-box area errors, matched IoU, and detection completeness.
- **RGB feature extraction:** RGB channel statistics, Excess Green Index (ExG), Visible Atmospherically Resistant Index (VARI), and estimated green fraction.
- **Texture analysis:** GLCM contrast, homogeneity, energy, grayscale entropy, and local variance.
- **Geometric characterization:** Bounding-box dimensions, area, perimeter, compactness, and centroid.
- **Results visualization:** Detection predictions, confusion matrices, comparative performance plots, and greenness masks.

## Dataset

The study uses 143 stitched UAV images collected over three agricultural growing seasons (2020–2023) at the University of Florida, Tropical Research and Education Center (UF/IFAS TREC), Homestead, Florida, USA.

Four object classes are considered: Bean, Corn, GCP, and Harvested.

## Main Results

- **YOLOv10s:** Highest overall mAP50 (0.94) and mAP50–95 (0.61).
- **YOLOv10n:** Fastest inference (188.15 ms/image; 5.31 FPS).
- **YOLO11l:** Lowest overall bounding-box area MAPE (10.64%).
- **Feature extraction:** Quantitative characterization of visible greenness, image texture, and bounding-box geometry across agricultural object classes.

## Applications

The framework supports automated GCP identification, agricultural object detection, region-level feature extraction, and comparative evaluation of deep-learning models for precision agriculture and UAV-based remote sensing.
