# Robot Vision —  Feature Matching & Epipolar Geometry

A C++ computer vision pipeline built with **OpenCV** to perform keypoint detection, feature descriptor matching, and epipolar geometry estimation (Fundamental and Essential matrices) on stereo and sequential image pairs from the KITTI dataset.

---

## 📋 Overview

This project is split into two modular programs:

1. **Task 1 (`feature_matching.cpp`) — Feature Detection & Matching**:
   * Loads stereo (`left08.png` ↔ `right08.png`) and sequential (`left08.png` ↔ `left10.png`) grayscale image pairs.
   * Detects keypoints and computes descriptors using four algorithms: **SURF**, **SIFT**, **ORB**, and **FAST + BRIEF**.
   * Matches descriptors using a FLANN-based matcher with Lowe's ratio test.
   * Exports keypoints, descriptors, and filtered matches to `.yml` files and saves keypoint/match visualizations as `.png` images.
  <img width="2484" height="375" alt="SIFT-Matches_left08-right08" src="https://github.com/user-attachments/assets/65334b3e-4fd4-4560-b370-d346aa1d61a9" />
SIFT .

<img width="1242" height="375" alt="ORB-keypoints_left08" src="https://github.com/user-attachments/assets/36f958d0-141b-4729-a5e2-9cd4bbadd2e7" />
ORB result.


2. **Task 2 (`epipolar_geometry.cpp`) — Epipolar Geometry Estimation**:
   * Loads precomputed keypoints/descriptors from Task 1 and camera intrinsic parameters from `cameracal.txt`.
   * Estimates the geometric transformation between views using three methods:
     * **8-Point Algorithm** (`FM_8POINT`) — Fundamental Matrix
     * **RANSAC** (`FM_RANSAC`) — Fundamental Matrix
     * **RANSAC with Camera Intrinsics** (`findEssentialMat`) — Essential Matrix
   * Computes and draws corresponding epipolar lines for 20 randomly sampled feature pairs across both views.

---

## 🛠️ Prerequisites

* **C++ Compiler**: `g++` (C++11 or later) or CMake
* **OpenCV 4.x** compiled with **`opencv_contrib`** (required for `xfeatures2d` modules: SURF and BRIEF)
* **Input Data**:
  * `left08.png`, `right08.png`, `left10.png`
  * `cameracal.txt` (camera intrinsic matrices)

---

## ⚙️ Compilation

Compile both programs using `g++` and `pkg-config`:

```bash
# Compile Task 1
g++ -std=c++11 code/assign2_task1.cpp -o assign2_task1 `pkg-config --cflags --libs opencv4`

# Compile Task 2
g++ -std=c++11 code/assign2_task2.cpp -o assign2_task2 `pkg-config --cflags --libs opencv4`
```

*(Note: If you use OpenCV 3, replace `opencv4` with `opencv`.)*

---

## 🚀 Usage

### 1. Run Task 1 (Feature Detection & Matching)

Run Task 1 for each image pair and algorithm (`SURF`, `SIFT`, `ORB`, `FAST+BRIEF`):

```bash
# Stereo pair (left08 <-> right08)
./feature_matching.cpp \
  --img1=data/left08.png \
  --img2=data/right08.png \
  --cal=data/cameracal.txt \
  --algo=SIFT \
  --img_out=output/images/ \
  --file_out=output/data/

# Sequential pair (left08 <-> left10)
./assign2_task1 \
  --img1=data/left08.png \
  --img2=data/left10.png \
  --cal=data/cameracal.txt \
  --algo=SIFT \
  --img_out=output/images/ \
  --file_out=output/data/
```

### 2. Run Task 2 (Epipolar Lines Visualization)

Run Task 2 using the `.yml` feature files generated in Task 1 across each geometry estimation algorithm (`8POINT`, `RANSAC`, `ESSENTIAL`):

```bash
./epipolar_geometry.cpp \
  --img1=data/left08.png \
  --img2=data/right08.png \
  --cal=data/cameracal.txt \
  --data=output/data/left08_right08_SIFT.yml \
  --algo=RANSAC \
  --output=output/epipolar/
```

---

## 📂 Project Structure

```text
├── src/
│   ├── feature_matching.cpp       # Keypoint detection, descriptor extraction & FLANN matching
│   └── epipolar_geometry.cpp       # Fundamental/Essential matrix estimation & epipolar line rendering
├── data/
│   ├── cameracal.txt           # Left and right camera calibration matrices
│   ├── left08.png              # Reference left camera frame
│   ├── right08.png             # Stereo right camera frame
│   └── left10.png              # Sequential left camera frame
├── fileoutput/                 # Created by the code as an folder for the output                     
└── README.md
```

---

## 📊 Generated Outputs

* **Keypoint Visualizations** (`12 images`): Detected keypoints drawn on `left08.png`, `right08.png`, and `left10.png` for all 4 feature detectors.
* **Match Visualizations** (`8 images`): Good feature correspondences drawn across both image pairs for all 4 detectors.
* **Epipolar Line Visualizations** (`24 images`): 20 randomly sampled point correspondences and their corresponding epipolar lines across all 4 detectors, 2 image pairs, and 3 matrix estimation algorithms.

(c)Codecyrax
