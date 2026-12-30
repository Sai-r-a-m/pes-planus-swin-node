# Pes Planus Classification using Swin Transformer and NODE

This repository contains the Swin-based part of my undergraduate research on binary pes planus classification from foot images. The proposed architecture combines a pretrained Swin Transformer with a Neural Oblivious Decision Ensemble (NODE). XGBoost, AdaBoost and Random Forest are included as alternative classifiers on the extracted features.

## Method

- Resize the images to 224 × 224 and rescale pixel values.
- Extract features with the frozen Swin-Tiny model from TensorFlow Hub.
- Train the conventional classifiers using the extracted feature vectors.
- Train NODE using 128 trees, depth 4 and validation-accuracy-based early stopping.

Class 0 denotes non-pes planus and class 1 denotes pes planus.

## Historical results

The following metrics are transcribed from the saved notebook outputs of the Swin experiments. They are not newly generated results. The original evaluation used an image-level test set of 85 images.

| Classifier | Class 0 P | Class 0 R | Class 0 F1 | Class 1 P | Class 1 R | Class 1 F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.8750 | 0.9545 | 0.9130 | 0.9459 | 0.8537 | 0.8974 | 90.59% |
| AdaBoost | 0.9167 | 1.0000 | 0.9565 | 1.0000 | 0.9024 | 0.9487 | 95.29% |
| Random Forest | 0.9545 | 0.9545 | 0.9545 | 0.9512 | 0.9512 | 0.9512 | 95.29% |
| NODE | 0.9778 | 1.0000 | 0.9888 | 1.0000 | 0.9756 | 0.9877 | 98.82% |

P = precision, R = recall. The 98.82% result should not be interpreted as performance on new patients. Left and right feet may belong to the same patient, and the historical split did not enforce patient-level separation. Patient-grouped validation is needed to establish generalisation to unseen patients.

This repository focuses on the proposed Swin architecture rather than reproducing the complete comparative study.

## Notebooks

- `pesplanus_outputMain.ipynb`: original dataset preparation, Swin feature extraction and conventional classifier cells.
- `pesCont.ipynb`: original NODE training and evaluation cell.

Run the first notebook before the second, from the repository root. The original code expects a locally authorised dataset with the following structure:

```
Pesplanus Dataset/
    notpesplanus/
    pesplanus/
```

It creates the split directory and NumPy feature/label arrays locally. Existing split directories are reused by the original loader.

The feature extraction notebook was originally run with Python 3.9 and requires TensorFlow, TensorFlow Hub, NumPy, scikit-learn and XGBoost. The NODE notebook was originally run with Python 3.10 and requires PyTorch, PyTorch Tabular, pandas, NumPy and scikit-learn. The original TensorFlow Hub model must be available to extract features. Compatible package versions depend on the local compute environment.

The selected source cells retain the original architectures, parameters and training logic. Only unrelated experimental cells/classifiers, notebook outputs and duplicate code were removed; feature file name casing was aligned with the saved arrays for case-sensitive systems.

## Data access

Dataset: [Pesplanus Two Class Dataset (Kaggle)](https://www.kaggle.com/datasets/suleyman32/pesplanus-two-class-dataset). The data source was described by Gül et al. (2023) in [A Novel Deep Transfer Learning-Based Approach for Automated Pes Planus Diagnosis Using X-ray Image](https://doi.org/10.3390/diagnostics13091662). It comprises 842 lateral foot radiographs from 421 patients (440 normal and 402 pes planus images).

Download the dataset from the original source, subject to its access and usage terms, and arrange it locally as shown above. Medical images, patient identifiers, feature arrays and trained weights are not redistributed here. This is a research implementation, not a clinically validated diagnostic tool.
