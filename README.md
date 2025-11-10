# Ocular Disease Detection

A deep learning system for automatic detection of ocular diseases using Transfer Learning (ResNet-18) and Grad-CAM for model interpretability.

## Overview

This project implements a Transfer Learning approach to classify fundus images into four categories: **Cataract**, **Glaucoma**, **Diabetic Retinopathy**, and **Healthy**. The main innovation is the integration of **Grad-CAM** analysis to provide visual explanations of predictions.

**Architecture**: ResNet-18 pre-trained on ImageNet with fine-tuning of the final classification layer. Grad-CAM visualization on `layer4[-1].conv2`.

---

## Dataset

### Composition
| Category | Count |
|----------|-------|
| Glaucoma | 1,007 |
| Healthy | 1,074 |
| Diabetic Retinopathy | 1,098 |
| Cataract | 1,038 |
| **Total** | **4,217** |

### The Four Diagnostic Categories

**Cataract**: Progressive clouding of the lens that reduces transparency and causes blurred vision. It manifests as diffuse opacity in the fundus, often with overall loss of contrast. It is one of the most common ocular pathologies, especially in elderly patients, and can be caused by aging, trauma, or metabolic factors.

**Glaucoma**: A disease characterized by elevated intraocular pressure that damages the optic nerve. In the fundus, a depression of the optic disc (cupping) and thinning of the neuroretinal rim are observed. Glaucoma is silent and progressive, leading to irreversible vision loss if not treated promptly.

**Diabetic Retinopathy**: A complication of diabetes affecting the blood vessels of the retina. It manifests with microaneurysms, retinal hemorrhages, hard and soft exudates, and in advanced cases with neovascular proliferation. It is one of the leading causes of vision loss in working-age patients in developed countries.

**Healthy**: Normal fundus without signs of pathology. The optic disc is well-defined, retinal vessels show regular diameter, and the macula appears intact. This category represents the absence of disease and serves as a reference baseline in the classification model.

### Original Dataset Quality and Limitations

The original dataset presented **significant quality and organizational issues** that required extensive manual curation:

**1. Confusing and Non-Systematic Nomenclature**

Files lacked clear and standardized naming conventions. The original naming was inconsistent and difficult to interpret, making it complex to trace image origins, identify possible duplicates, and understand the dataset structure. This also made it difficult to detect contamination or cataloging errors at the patient level.

**2. Heterogeneous Image Quality**

Images exhibited significant variations in:
- Resolution (from low to moderate)
- Illumination and contrast
- Acquisition artifacts
- Overall quality not always suitable for clinical analysis

This heterogeneity reflects the various acquisition sources and equipment used, making the dataset poorly standardized compared to professional clinical benchmarks.

**3. Lack of Patient Stratification**

The original dataset **was not stratified by patient**. This means that images from the same patient (or the same eye) could exist simultaneously in training, validation, and test sets, introducing **implicit data leakage**. This is a critical issue in medical contexts, as a model could learn patient-specific characteristics rather than generalizable pathologies.

### Data Curation Interventions

To mitigate these critical issues, **extensive manual curation** was performed:

**Systematic Renaming and Patient Stratification**

Original files contained indications of **"left" and "right"** (left/right eye) in the nomenclature, though inconsistently and not always present. This information was extracted and used as the **fundamental basis for manual dataset stratification**. Thanks to these markers, it was possible to deliberately separate left and right eyes of the same patient, ensuring that images from the same individual did not end up simultaneously in training, validation, and test sets. This intervention **eliminated patient-specific data leakage**, a critical issue that would have invalidated validation results.

Subsequently, all files were renamed with a **uniform and traceable format** (`XXX_classname.jpg`), facilitating dataset management and quality.

**Final Preparation**:
- **Split**: 70% Training, 15% Validation, 15% Test (stratified by patient)
- **Preprocessing**: Resizing to 224×224, ImageNet normalization
- **Augmentation**: Light horizontal flip (p=0.5)
- **Class Balancing**: Weighted CrossEntropyLoss to handle residual imbalances

**Important Note on Quality**

Despite the curation efforts performed, the average dataset quality remains **below professional clinical dataset standards**. The results of this work should be interpreted with this limitation in mind.

---

## Results

### Final Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | 89% |
| AUC (OvR) | 0.9843 |
| Generalization Gap | +4.90% |

### Classification Report (Test Set)

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Glaucoma | 0.84 | 0.75 | 0.79 | 152 |
| Healthy | 0.85 | 0.91 | 0.88 | 162 |
| Diabetic Retinopathy | 0.97 | 0.98 | 0.97 | 166 |
| Cataract | 0.87 | 0.90 | 0.89 | 157 |
| Weighted Avg | 0.89 | 0.89 | 0.89 | 637 |

### Training Dynamics

The model shows rapid convergence (80%+ validation accuracy at epoch 2), consistent improvement until epoch 28, and good generalization (gap of 4.90%). The validation loss curve exhibits slight fluctuations (81-84% accuracy) but remains stable without severe overfitting.

---

## Grad-CAM Analysis

Grad-CAM provides visual explanations by highlighting the image regions that influence classification.

### Methodology

**Technique**: Standard Grad-CAM via manual hook registration on `layer4[-1].conv2`
- Gradient computation for individual samples
- Average pooling of gradients per channel
- Weighted combination of feature maps
- Min-max normalization to [0, 1] and upsampling to 224×224

### CAM Metrics by Class

| Class | Energy | Peak | Focus |
|-------|--------|------|-------|
| Glaucoma | 16.631 ± 3.795 | 1.00 | 0.0328 ± 0.0175 |
| Healthy | 19.377 ± 3.917 | 1.00 | 0.0241 ± 0.0129 |
| Diabetic Retinopathy | 16.242 ± 4.018 | 1.00 | 0.0329 ± 0.0185 |
| Cataract | 20.285 ± 3.244 | 1.00 | 0.0163 ± 0.0081 |

### Key Insights

The analysis reveals **clinically coherent attention patterns**: cataract shows maximum energy (19,802), reflecting wider activations due to the distributed nature of the pathology. Glaucoma presents lower energy (15,780), suggesting more localized attention to the optic nerve.

The **extremely low focus score** (0.018–0.037) across all classes indicates that the model integrates information across broad retinal regions rather than focusing on isolated features. Clinically, this makes sense: ocular diseases have distributed manifestations requiring global evaluation.

### Spatial Distribution

| Class | Center | Periphery |
|-------|--------|-----------|
| Glaucoma | 40.6% | 59.4% |
| Healthy | 36.7% | 63.3% |
| Diabetic Retinopathy | 35.8% | 64.2% |
| Cataract | 33.0% | 67.0% |

Cataract shows the strongest peripheral bias (67.0%), consistent with the nature of the disease affecting the lens. Glaucoma maintains center-periphery balance (40.6%), reflecting involvement of the optic nerve and retinal circular structures. Diabetic retinopathy and healthy eyes show more central distributions (35.8% and 36.7%, respectively).

---

## Limitations

The primary limitation lies in the **heterogeneous quality of the dataset** acquired from multiple sources. The low recall for glaucoma (75%) suggests that this class represents a particular challenge, likely due to the visual complexity of the pathology or presentation variability in the dataset.

Grad-CAM analysis reveals a **globally distributed attention strategy** rather than a focused one. While clinically interpretable, this represents a limitation compared to sharper interpretability obtainable with alternative techniques.

---

## Future Improvements

As the main future advancement, it would be desirable to have access to a **significantly larger dataset** with images acquired from **state-of-the-art ophthalmological equipment**. This would enable validation of the model under realistic clinical conditions and would represent a crucial step toward a system ready for real clinical applications.

---

**Status**: Completed  
**Last Updated**: 2025