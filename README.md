# Brain Tumor Detection Using MRI Images

An Image Processing course project from the **Biomedical Engineering Department, Faculty of Engineering, Minia University**.

The project explores classification of brain MRI images into four classes:

- `glioma_tumor`
- `meningioma_tumor`
- `no_tumor`
- `pituitary_tumor`

The project contains two classification approaches:
1. **Classical Machine Learning:** MATLAB preprocessing and feature extraction, followed by scikit-learn/XGBoost classification in Python.
2. **Deep Learning:** ResNet50 transfer learning using PyTorch.

> **Educational project only.** The models are not clinically validated and must not be used to make medical decisions.
## Visual Results

### Image Preprocessing Pipeline

The following figure illustrates the main preprocessing stages, from the original MRI image to the final cropped and resized image.

![MRI preprocessing pipeline](figures/pipeline_stages.png)

### Training and Test Image Comparison

The following example illustrates a visually matching MRI image appearing in the training and test splits, highlighting the importance of duplicate-image checks to avoid data leakage.

![Training and test matching image example](figures/leak_pair.png)

---
---

## 1. Dataset

**Dataset:** [Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)  
**Creator:** Sartaj Bhuvaji (Kaggle)

The project dataset contains 3,264 MRI images across four classes:

| Split | Number of images |
|---|---:|
| Training | 2,870 |
| Testing | 394 |
| **Total** | **3,264** |

The MRI dataset is **not included** in this repository. Download it from Kaggle and arrange the folders so that the dataset root contains `Training/` and `Testing/`, each with the four class folders.

For the MATLAB script, the expected local path is:

```text
Desktop/
└── Brain tumor classes/
    ├── Training/
    │   ├── glioma_tumor/
    │   ├── meningioma_tumor/
    │   ├── no_tumor/
    │   └── pituitary_tumor/
    └── Testing/
        ├── glioma_tumor/
        ├── meningioma_tumor/
        ├── no_tumor/
        └── pituitary_tumor/
```

If your dataset is stored elsewhere, update `datasetPath` in `matlab/mriproject.m`.

---

## 2. Project workflow

### A. MATLAB — preprocessing and feature extraction

File: `matlab/mriproject.m`

The MATLAB script loads the Training and Testing folders using `imageDatastore`, reads the images, extracts features from each image, and exports the feature matrices for Python.

#### Image preprocessing

The actual order in the MATLAB code is:

1. **Load image:** read the original image from the datastore.
2. **Grayscale conversion:** convert RGB images using `rgb2gray`; grayscale images are retained as they are.
3. **Median filtering:** apply a `3 × 3` median filter using `medfilt2`.
4. **Contrast enhancement:** apply CLAHE using `adapthisteq` with `ClipLimit = 0.02`.
5. **Thresholding:** create a binary head mask using Otsu thresholding (`graythresh`) multiplied by `0.5`.
6. **Hole filling:** fill holes using `imfill`.
7. **Largest component selection:** retain the largest connected component using `bwareafilt`.
8. **Erosion:** erode the mask using a disk structuring element. Its radius is scaled according to the original image size.
9. **Hole filling and largest-component selection:** fill holes and retain the largest component again.
10. **Dilation:** dilate the mask using a smaller disk structuring element, also scaled according to image size.
11. **Fallback mask:** if the ROI is empty, use the full image as the ROI.
12. **Apply ROI:** set pixels outside the ROI to zero in the enhanced image.
13. **Crop:** crop the image and ROI using the ROI bounding box.
14. **Resize:** resize the cropped brain image to `128 × 128`; resize the ROI mask to `128 × 128` using nearest-neighbour interpolation.

**Important:** The original image is not resized at the beginning of preprocessing. The resize to `128 × 128` happens only after the ROI has been identified and cropped.

#### Feature extraction

The MATLAB script extracts **424 features per image**:

| Feature group | Description | Number of features |
|---|---|---:|
| GLCM | Contrast, correlation, energy, homogeneity, averaged over four offsets | 4 |
| Intensity statistics | Mean, standard deviation, entropy, skewness, kurtosis | 5 |
| LBP | Local Binary Pattern histogram | 59 |
| HOG | Histogram of Oriented Gradients | 324 |
| Grid statistics | Mean and standard deviation in each cell of a `4 × 4` grid | 32 |
| **Total** | | **424** |

#### MATLAB output files

The script saves:

- `features.mat` — `XTrain`, `yTrain`, `XTest`, and `yTest`
- `X_train.csv` — training feature matrix
- `y_train.csv` — training labels
- `X_test.csv` — testing feature matrix
- `y_test.csv` — testing labels

These CSV files are used by the classical machine-learning notebook.

### B. Python — classical machine learning

Notebook: `notebooks/Brain_Tumor_Machine_Learning.ipynb`

The notebook performs the following steps:

1. Import the required libraries and set the random state.
2. Upload or load the four CSV files exported from MATLAB.
3. Validate matrix dimensions, labels, missing values, and class distribution.
4. Audit repeated feature vectors.
5. Remove training feature vectors that also occur in the test set, and remove repeated feature vectors inside the training set. The test set is kept unchanged.
6. Split the cleaned training data into 80% training and 20% validation using stratification.
7. Build six classifiers:
   - SVM (RBF)
   - K-Nearest Neighbors (KNN)
   - Random Forest
   - Logistic Regression
   - Decision Tree
   - XGBoost
8. Compare the classifiers using validation Accuracy, Macro Precision, Macro Recall, and Macro F1.
9. Tune the RBF-SVM with `GridSearchCV` when its validation result is competitive. The grid search uses the training subset only.
10. Select the final model using validation Macro F1.
11. Refit the selected model on all cleaned training data.
12. Evaluate the selected model on the held-out test set and display the classification report and confusion matrices.
13. Calculate tumor sensitivity and specificity by grouping the three tumor classes against `no_tumor`.
14. Run additional diagnostics: nearest-neighbour distances, feature-vector duplicate checks, train/test feature-distribution shift, and an exploratory proxy-group cross-validation analysis.
15. Keep alternative XGBoost tuning, training-time checks, and dataset-folder/sample-export utilities as optional exploratory sections.

**Feature-vector cleaning and image-level duplicate checking are different procedures.** The ML notebook compares 424-dimensional feature rows rounded to six decimal places. The Deep Learning notebook separately compares file hashes and grayscale pixel hashes.

### C. Python — Deep Learning with ResNet50

Notebook: `notebooks/Brain_Tumor_Deep_Learning_ResNet50.ipynb`

The deep-learning experiment uses PyTorch and pretrained ResNet50.

The workflow is:

1. Mount Google Drive and extract the dataset ZIP.
2. Locate the `Training` and `Testing` folders and inspect the number of images per class.
3. Check GPU availability.
4. Calculate file hashes and grayscale pixel hashes to audit duplicates.
5. Remove training images with a pixel-hash match in the test set and remove repeated pixel hashes inside training. The test set remains unchanged.
6. Split the cleaned training data into 80% training and 20% validation using stratification.
7. Resize images to `224 × 224`.
8. Apply training augmentation: random affine transformation, horizontal flip, and brightness/contrast changes.
9. Normalize images using ImageNet mean and standard deviation.
10. Load pretrained ResNet50 weights (`IMAGENET1K_V2`) and replace the final layer with a four-class classifier.
11. Calculate class weights from the training subset and use weighted cross-entropy loss.
12. Train using AdamW, a cosine annealing learning-rate scheduler, and early stopping based on validation Macro F1.
13. Restore and save the best validation checkpoint.
14. Evaluate on the held-out test set using Accuracy, Macro Precision, Macro Recall, Macro F1, a classification report, a confusion matrix, tumor sensitivity, and tumor specificity.
15. Inspect image dimensions, aspect ratio, brightness, standard deviation, and dark-pixel fraction.

---

## 3. Data leakage and dataset limitations

The project audit recorded **251 of the 394 test images** as having a grayscale pixel-hash match in the training split. This is based on the pixel-hash procedure in the Deep Learning notebook: images are converted to grayscale, and the pixel bytes plus image dimensions are hashed.

The project also removes repeated training images/features according to the cleaning rule used by each notebook. The resulting cleaned training count recorded in the project work was **2,556**. Each notebook prints its actual counts when run; the two cleaning procedures operate at different levels and their results should not be assumed to be identical.

The pixel-hash match count does not, by itself, establish that every matching pair has the same class label. The notebook separately reports conflicting labels among repeated pixel hashes within the training split.

Other limitations:

- The dataset does not provide patient IDs, so patient-wise splitting cannot be performed.
- Exact duplicate checks do not identify all near-duplicate images.
- The available dataset does not provide enough source metadata to establish why the training and testing image distributions differ.
- Differences in image size and brightness suggest a possible distribution shift, but do not prove its cause.
- Only the SVM is tuned in the primary classical ML workflow; additional XGBoost tuning is retained as an optional exploratory experiment.
- The ResNet50 notebook sets seeds for Python, NumPy, and PyTorch, but does not enforce fully deterministic execution. GPU and data-loader behavior may still cause run-to-run variation.

---

## 4. Previously recorded test results

The following values are **historical results recorded during the project work**. They are included for transparency and are not automatically reproduced by editing or opening the notebooks. Re-run the relevant notebook to obtain a new result.

| Experiment | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| SVM — original training set (overlap present) | 0.764 | 0.731 |
| SVM — cleaned training set | 0.500 | 0.499 |
| ResNet50 — run 1 | 0.612 | 0.607 |
| ResNet50 — run 2 | 0.673 | 0.669 |

The validation Macro F1 values recorded during the experiments ranged from 0.91 to 0.97. These validation values were not a reliable estimate of test performance. Keep validation results and test results clearly separated when presenting the project.

---

## 5. Repository structure

```text
Brain-Tumor-Detection/
│
├── README.md
├── requirements.txt
│
├── matlab/
│   └── mriproject.m
│
└── notebooks/
    ├── Brain_Tumor_Machine_Learning.ipynb
    └── Brain_Tumor_Deep_Learning_ResNet50.ipynb
```

The MRI dataset and generated CSV feature files are not included. If you decide to publish the generated feature CSV files, add them in a separate `features/` folder and make sure no private or restricted data is included.

---

## 6. Requirements

### MATLAB
The MATLAB script uses functions from MATLAB and Image Processing Toolbox, including `imageDatastore`, `rgb2gray`, `medfilt2`, `adapthisteq`, `imbinarize`, `graythresh`, `imfill`, `bwareafilt`, `imerode`, `imdilate`, `strel`, `regionprops`, `imcrop`, `imresize`, `graycomatrix`, `graycoprops`, `extractLBPFeatures`, and `extractHOGFeatures`.

### Python
Install the Python packages listed in `requirements.txt`. The Deep Learning notebook is designed for Google Colab with PyTorch and torchvision; pretrained ResNet50 weights require internet access the first time they are downloaded.

---

## 7. How to run

1. Download the MRI dataset from the Kaggle link above.
2. Place the dataset in the folder structure described in Section 1.
3. Open `matlab/mriproject.m` in MATLAB and update `datasetPath` if necessary.
4. Run the MATLAB script to generate `features.mat` and the four CSV files.
5. Open `Brain_Tumor_Machine_Learning.ipynb` in Google Colab or Jupyter and upload/place the CSV files in the working directory.
6. Run the ML notebook from top to bottom. Optional exploratory sections can be skipped if you only want the primary workflow.
7. For the deep-learning experiment, upload the dataset ZIP to Google Drive, update `ZIP_PATH` in the DL notebook, select a GPU runtime if available, and run the notebook from top to bottom.

---

## 8. Disclaimer

This repository documents an academic project for learning and experimentation. It is not a medical device, does not provide a diagnosis, and has not been clinically validated.
