# EIF-Det: Multi-Illumination Drill-Bit Surface Defect Detection

Research dataset and implementation accompanying the study:

**An Integrated Inspection System Combining Multi-Facet Mirror Imaging and Efficient Illumination-Aware Feature Fusion for Drill-Bit Surface Defect Detection**

Sy Hieu Dau, Thi Phuc Dang, An Khang Le Nguyen, Xuan Dien Tran, and Trong Nhon Vo

## 1. Overview

This project presents an integrated optical and deep learning framework for surface defect inspection of cylindrical twist drill bits. An eight-facet planar-mirror optical system acquires circumferential views without specimen rotation. Complementary dome bright-field (BF) and dark-field (DF) illumination provides different representations of surface defects on reflective metallic surfaces.

The proposed **EIF-Det (Efficient Illumination-Aware Feature Fusion Detector)** exploits paired BF–DF images of the same view to improve defect detection while reducing computational overhead. The repository provides the research dataset and source code for model development, knowledge distillation, compression, deployment optimization, and evaluation.

### Main contributions

- A multi-facet mirror optical system designed for cylindrical surface inspection under complementary illumination.
- A real-world, paired-illumination drill-bit dataset with five defect classes.
- An illumination-aware dual-stream architecture with shared feature extraction, domain-aware modulation, and adaptive multi-scale feature fusion.
- Multi-teacher and cross-architecture knowledge distillation to exploit complementary teacher representations.
- Sensitivity-guided model compression and **FastConvFusion**, a lightweight convolutional feature fusion module for efficient deployment.

## 2. Dataset

The dataset contains processed multi-view images acquired from 175 cylindrical twist drill-bit specimens under BF and DF illumination. Images from corresponding views and capture positions form paired samples. Annotations are specific to the target illumination condition, reflecting the differences in defect visibility between BF and DF.

| Attribute | Value |
| --- | ---: |
| Physical drill-bit specimens | 175 |
| Images | 5,488 |
| BF–DF image pairs | 2,744 |
| Image resolution | 448 × 448 pixels |
| Images containing defect annotations | 4,354 |
| Images without defect annotations | 1,134 |
| Bounding-box annotations | 6,354 |
| Defect classes | 5 |

### Defect classes

The class IDs follow the five-class YOLO annotation convention used in the implementation.

| Class ID | Class name | Bright-field | Dark-field | Total |
| ---: | --- | ---: | ---: | ---: |
| 0 | Broken | 467 | 464 | 931 |
| 1 | Chipped | 646 | 699 | 1,345 |
| 2 | Scratched | 1,070 | 717 | 1,787 |
| 3 | Severe_Rust | 942 | 708 | 1,650 |
| 4 | Tip_Wear | 371 | 270 | 641 |
| | **Total bounding boxes** | **3,496** | **2,858** | **6,354** |

### Reference dataset split

| Split | Images | BF–DF pairs | Bounding boxes | Percentage |
| --- | ---: | ---: | ---: | ---: |
| Training | 4,400 | 2,200 | 5,188 | 80.17% |
| Validation | 384 | 192 | 408 | 7.00% |
| Test | 704 | 352 | 758 | 12.83% |
| **Total** | **5,488** | **2,744** | **6,354** | **100.00%** |

These counts refer to the reference split before training augmentation and knowledge-distillation label refinement. Earlier experimental configurations used different training/validation partitions within the development set; the 704-image test set was fixed throughout the main comparisons.

### Data format and pairing

The code supports a standard YOLO directory organization, for example:

```text
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each annotation file contains zero or more bounding boxes in normalized YOLO format:

```text
class_id x_center y_center width height
```

Image filenames identify the specimen, illumination mode, capture identifier, and crop/view index. The pairing logic matches `bright` and `dark` images with the same specimen, capture and view identifiers. A filename pattern recognized by the benchmark code is:

```text
<specimen>_<metadata>_bright_<capture>_crop_<view>.jpg
<specimen>_<metadata>_dark_<capture>_crop_<view>.jpg
```

The file extension may also be PNG. Preserve the filenames, paired images and original partition when loading the dataset. Do not copy annotations between illumination modes: a defect may be visible and annotated in only one of the two images. The filename pattern above is illustrative; retain the actual dataset names.

For new experimental splits, keep BF–DF pairs together, group by specimen to avoid leakage across repeated views, and report the split protocol. Do not use test images for training, augmentation, calibration, or model selection.

## 3. Implementation

The implementation uses YOLO-based architectures and Jupyter notebooks for progressive experimentation. The following model identifiers correspond to the research configurations.

| Model | Description |
| --- | --- |
| N3 | Single-image YOLO11l baseline |
| N5.1 | Dual-stream fusion with FiLM, local cross-attention and NWD |
| N7.1 | Active-region preprocessing and dual-stream YOLO11l |
| N8a / N8a.1 | YOLO26l-based illumination-aware fusion and enhanced training |
| N9 | Specialist model for Scratched and Severe_Rust |
| N10 | Multi-teacher knowledge distillation |
| T1 | Intermediate teacher constructed by weight averaging |
| N15b | Cross-architecture knowledge distillation |
| N23 | TensorRT FP16 optimization with local cross-attention |
| **N24 (EIF-Det)** | **FastConvFusion with TensorRT FP16 deployment** |
| N25 / N26 | INT8 and selective mixed-precision quantization |
| N27 | Adaptive cascade inference |
| N30 | ONNX Runtime deployment with alternative post-processing |

N9 is a two-class specialist and should not be compared directly with the five-class models using aggregate mAP. N24 is the selected EIF-Det configuration. The other deployment configurations are experimental alternatives.

### Environment

The training and evaluation notebooks use Python, PyTorch, Ultralytics, NumPy, OpenCV, pandas and PyYAML. Some notebooks target a CUDA-enabled Kaggle environment. TensorRT, NVIDIA ModelOpt and ONNX Runtime GPU are required for the corresponding deployment experiments.

1. Set up a Python/Jupyter environment and install a PyTorch build compatible with your CUDA environment.
2. Follow the installation cells in each notebook. The YOLO11l notebooks use Ultralytics 8.3.x, while the YOLO26l notebooks require the 8.4 series or later as specified in their installation cells. Use the notebook-specific versions rather than indiscriminately upgrading dependencies.
3. Update the dataset, checkpoint and output paths for your local machine or cloud environment.
4. Train the required models or provide the corresponding checkpoints before executing dependent distillation, compression and benchmark notebooks.

TensorRT and GPU inference require compatible NVIDIA hardware, drivers and software. Runtime and throughput may vary across systems.

### Reproduction workflow

1. **Dataset preparation:** load the original splits, parse illumination pairs, and perform the preprocessing specified in the relevant notebook (including Active-ROI and DF-specific contrast enhancement where applicable).
2. **Architecture training:** train the baseline and illumination-aware models (N3, N5.1, N7.1, N8a, N8a.1 and N9).
3. **Knowledge distillation:** train N10, construct the intermediate teacher, and train N15b using the complementary teachers.
4. **Compression and deployment:** apply the sensitivity-guided optimization and train the FastConvFusion modules; export the selected N24 configuration to TensorRT FP16. Run selective quantization and alternative inference experiments as needed.
5. **Benchmarking:** evaluate the models using the fixed test set and the evaluation notebooks.

The four T4 benchmark notebooks correspond to PyTorch, TensorRT FP16, TensorRT INT8/mixed precision, and ONNX Runtime CUDA, respectively. Use the appropriate notebook for each runtime. The notebook configuration cells specify the required checkpoints, input sizes, inference modes and other experiment parameters.

## 4. Experimental results

Representative results on the fixed test set under single-pass inference are shown below. Mixed mAP50 is evaluated on the combined BF and DF test images; the BF and DF scores are evaluated on their respective subsets.

| Model | mAP50 (%) | mAP50–95 (%) | BF mAP50 (%) | DF mAP50 (%) | GPU FPS | E2E FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N3 | 80.79 | 43.04 | 84.96 | 74.78 | 37.5 | 28.8 |
| N8a | 87.44 | 48.33 | 90.73 | 81.89 | 31.1 | 18.8 |
| N15b | 88.61 | 48.45 | 90.86 | 84.40 | 30.0 | 18.7 |
| N23 | 89.21 | 47.99 | 90.59 | 86.13 | 80.5 | 58.1 |
| **EIF-Det (N24)** | **89.12** | **48.15** | **90.49** | **86.07** | **99.7** | **68.6** |

EIF-Det achieves 25.07 million parameters and a GPU inference latency of 10.03 ms. At the same input resolution and single-pass inference mode, its end-to-end image-processing throughput is 3.46 times that of the uncompressed N15b configuration at 896 × 352 pixels. This speedup reflects the combined effect of compression, efficient feature fusion and runtime optimization.

**Benchmark scope:** NVIDIA Tesla T4; PyTorch FP16 for N3, N8a and N15b; TensorRT FP16 for N23 and N24. End-to-end (E2E) image-processing measurements exclude optical acquisition and mechanical sample handling. These values describe image-processing performance, not the verified throughput of a complete industrial inspection line.

## 5. Research use and limitations

This dataset is designed for research on reflective cylindrical surfaces, complementary illumination, defect detection, feature fusion, and efficient industrial vision. The current data were collected from twist drill bits under controlled imaging conditions. Generalization to other cylindrical geometries, defect distributions, cameras, and production-line environments requires further evaluation.

Dataset-specific performance should be interpreted together with the optical acquisition configuration and evaluation protocol.

## 6. Citation

If you use the dataset, implementation or methodology in academic work, please cite the accompanying manuscript. The citation below is a provisional entry until the final publication details are available.

```bibtex
@unpublished{dau_eif_det,
  author = {Dau, Sy Hieu and Dang, Thi Phuc and Nguyen, An Khang Le
            and Tran, Xuan Dien and Vo, Trong Nhon},
  title  = {An Integrated Inspection System Combining Multi-Facet Mirror Imaging
            and Efficient Illumination-Aware Feature Fusion for Drill-Bit Surface
            Defect Detection},
  note   = {Research manuscript}
}
```

## 7. Contact and licensing

For research inquiries, contact the corresponding author, Dr. Sy Hieu Dau, Faculty of Applied Science, Ho Chi Minh City University of Technology (HCMUT), Vietnam National University, Ho Chi Minh City, Vietnam.

The source code and dataset license terms must be specified by the project authors in the repository before redistribution. Refer to the applicable license terms for each component; publicly accessible files are not automatically licensed for unrestricted reuse.
