# Methodology

## 1. Introduction

This chapter describes the methodology followed to develop and evaluate the Intelligent Document Understanding Framework using the SROIE receipt dataset.

The proposed methodology combines computer vision, Optical Character Recognition (OCR), Natural Language Processing (NLP), Machine Learning (ML), Deep Learning (DL) and Explainable AI (XAI).

The experiments were conducted in stages, beginning with receipt image inspection and OCR evaluation, followed by structured entity extraction, candidate classification, model analysis and final performance evaluation.

## 2. Dataset Preparation

### 2.1 Dataset Description

The SROIE receipt dataset was used for the experiments.

The dataset consists of:

- 626 training receipt images.
- 361 testing receipt images.
- Ground-truth annotations containing company, address, date and total information.

The dataset was divided into training and testing splits according to the supplied dataset organization.

### 2.2 Annotation Processing

The JSONL annotation files were inspected and normalized to prepare the ground-truth information.

The normalization process included:

- Reading receipt identifiers and entity annotations.
- Standardizing date representations.
- Normalizing monetary values.
- Handling missing and invalid values.
- Preserving the original annotation information for comparison.

The training annotation normalization successfully processed all 626 date records. Total values were successfully normalized for 625 records, with one missing value.

For the final test evaluation, currency prefixes and symbols were removed before numeric comparison. This prevented valid currency-prefixed amounts from being incorrectly treated as invalid values.

## 3. Image Preprocessing

### 3.1 Objective

Image preprocessing was investigated to determine whether improving receipt image characteristics could improve OCR recognition.

OpenCV was used to perform image-processing operations.

### 3.2 Techniques Evaluated

The following configurations were investigated:

1. Grayscale conversion.
2. Image enhancement.
3. Adaptive Mean Thresholding.
4. Adaptive Gaussian Thresholding.
5. Otsu Thresholding.
6. Alternative preprocessing and page segmentation configurations.

Each approach was evaluated using the OCR output generated from the test receipts.

### 3.3 Selection of Preprocessing Configuration

The experiments showed that grayscale preprocessing with Tesseract Page Segmentation Mode 6 achieved the lowest average Word Error Rate among the tested configurations.

Therefore, this configuration was retained as the main OCR setup for subsequent experiments.

## 4. Optical Character Recognition

### 4.1 OCR Engine

Tesseract OCR version 5.5.3 was used to recognize printed text from scanned receipt images.

The Python Pytesseract library provided the interface between Python and the Tesseract executable.

### 4.2 Page Segmentation Mode

Different Tesseract page segmentation configurations were investigated.

Page Segmentation Mode 6 (PSM 6) assumes a single uniform block of text and was selected based on the experimental results.

### 4.3 Training and Testing OCR

OCR text was extracted separately for the training and testing receipt images.

- Training OCR records: 626.
- Test OCR records: 361.

The extracted text was stored for subsequent normalization, entity extraction and evaluation.

### 4.4 Word Error Rate

OCR performance was evaluated using Word Error Rate (WER).

WER measures the difference between recognized text and reference text using substitutions, deletions and insertions.

The formula is:

WER = (S + D + I) / N

Where:

- S = Number of substitutions.
- D = Number of deletions.
- I = Number of insertions.
- N = Number of words in the reference text.

A lower WER indicates better transcription performance.

### 4.5 OCR Confidence Analysis

Tesseract confidence values were collected to investigate their relationship with transcription errors.

Mean confidence, median confidence and correlations between confidence and WER were calculated.

Confidence was treated as a heuristic indicator rather than a calibrated probability of correctness.

## 5. Text Normalization and NLP-Based Entity Extraction

### 5.1 Objective

The objective of the NLP stage was to identify four structured entities from OCR-generated receipt text:

- Company.
- Address.
- Date.
- Total.

### 5.2 Rule-Based Extraction

A sequence of rule-based extraction implementations was developed and evaluated.

The versions introduced different approaches to candidate identification, text processing, normalization and ranking.

The development process included:

- Pattern-based date recognition.
- Address and company candidate identification.
- Numeric and currency pattern recognition.
- Text normalization.
- Candidate scoring and ranking.
- Context-aware total extraction.
- Fallback handling for ambiguous or weak candidates.

### 5.3 Hybrid Extraction Configuration

The V6 implementation combined selected extraction approaches from earlier versions.

The V8 implementation introduced context-aware total candidate ranking.

V8.1 refined the total extraction decision process using candidate acceptance thresholds, score margins and additional exclusion rules.

The V8.1 configuration was evaluated on the training data and retained as the final total extraction configuration.

### 5.4 Entity Evaluation

Entity extraction was evaluated by comparing predictions with normalized ground-truth annotations.

Exact-match accuracy was used to measure the proportion of correctly extracted entities.

Precision, recall and F1-score were also calculated where applicable.

For total extraction, the corrected evaluation compared normalized numeric values rather than unprocessed currency strings.

## 6. Machine Learning Approach

### 6.1 Objective

A supervised machine learning baseline was developed to classify OCR text candidates into five categories:

- Address.
- Company.
- Date.
- Other.
- Total.

### 6.2 Candidate Generation

Text candidates were generated from OCR records using different line windows.

Candidate information included:

- Candidate text.
- Line position.
- Total number of lines.
- Window size.
- Similarity-based weak label.

A total of 53,757 candidates were generated.

### 6.3 Weak Label Generation

Candidate labels were generated by comparing candidate text with the available training annotations using approximate text matching.

This approach allowed the development of candidate classification experiments without manually annotating every candidate.

The generated labels were therefore treated as weak labels rather than independently verified ground-truth labels.

### 6.4 Feature Extraction

Character-level TF-IDF features were extracted using character n-grams.

Additional numerical features were included:

1. Character count.
2. Word count.
3. Digit ratio.
4. Uppercase ratio.
5. Window size.
6. Text position.
7. Date indicator.
8. Amount indicator.
9. Currency indicator.
10. Address indicator.
11. Company indicator.

The numerical features were scaled using MaxAbsScaler.

### 6.5 Model Training

An SGD-based Logistic Regression classifier was trained using the extracted features.

The dataset was divided at receipt level to prevent candidates from the same receipt appearing in both training and validation sets.

The experiment used:

- Training receipts: 497.
- Validation receipts: 125.
- Training candidates: 43,139.
- Validation candidates: 10,618.

The trained model and supporting feature-processing components were saved for later analysis.

## 7. Deep Learning Approach

### 7.1 Character CNN

A Character Convolutional Neural Network was developed to classify receipt text candidates.

The model processes character sequences and learns patterns that may help distinguish different entity categories.

### 7.2 Architecture

The implemented model includes:

- Character vocabulary and encoding.
- Character embedding layer.
- Two one-dimensional convolution branches.
- Convolution kernels of sizes 3 and 5.
- Feature pooling.
- Numerical feature input.
- Fully connected classification layer.
- Dropout regularization.

The model used a maximum sequence length of 128 and an embedding dimension of 16.

### 7.3 Training Configuration

The CNN was trained using PyTorch on CPU.

The training configuration included:

- Receipt-level training and validation split.
- Three completed training epochs.
- Batch size of 256.
- Downsampling of the majority Other class during training.
- Full validation candidate set retained for evaluation.

The training data contained 9,630 candidates after majority-class downsampling.

The validation set contained 10,618 candidates.

### 7.4 Model Evaluation

The Character CNN was evaluated using accuracy, precision, recall and F1-score.

Its performance was compared with the SGD Logistic Regression baseline using the same validation candidate split.

The comparison was interpreted with consideration of class imbalance and the difference in training sampling strategies.

## 8. LayoutLMv3 Feasibility Experiment

### 8.1 Objective

A pretrained LayoutLMv3 model was investigated to explore document representations that combine textual and visual information.

The experiment used the pretrained model:

`microsoft/layoutlmv3-base`

### 8.2 Input Preparation

A receipt image was processed with OCR to obtain text words and their bounding boxes.

The LayoutLMv3 processor prepared the required model inputs, including:

- Token IDs.
- Attention mask.
- Bounding-box coordinates.
- Receipt image pixel values.

### 8.3 Inference

The pretrained model was loaded and executed using CPU inference.

The experiment successfully generated contextual hidden-state representations from the receipt input.

### 8.4 Scope and Limitation

This was a pretrained inference feasibility experiment.

No SROIE-specific fine-tuning was performed, and no entity classification was implemented using the LayoutLMv3 output.

Consequently, the experiment demonstrates successful document representation extraction rather than measured entity extraction accuracy.

## 9. Explainable AI

### 9.1 Objective

Explainable AI techniques were investigated to understand which features influenced the machine learning classifier's decisions.

### 9.2 Coefficient Analysis

The coefficients of the trained SGD Logistic Regression classifier were examined.

The analysis included:

- Strong positive character n-grams.
- Strong negative character n-grams.
- Numerical feature coefficients.
- Class-wise coefficient summaries.

Positive coefficients indicate that a feature contributes positively to a particular class decision score, while negative coefficients contribute negatively.

### 9.3 Interpretation

The analysis provided insights into the character patterns and numerical features associated with the five classification categories.

These coefficients represent model-level feature relationships and should not be interpreted as causal explanations or calibrated probabilities.

The experiment provides a global view of model behaviour rather than individual prediction explanations.

## 10. Evaluation Metrics

The following metrics were used across the experiments.

### 10.1 Accuracy

Accuracy measures the proportion of correct predictions among all evaluated predictions.

Accuracy = Correct Predictions / Total Predictions

### 10.2 Precision

Precision measures the proportion of predicted positive instances that are correct.

Precision = TP / (TP + FP)

### 10.3 Recall

Recall measures the proportion of actual positive instances that are correctly identified.

Recall = TP / (TP + FN)

### 10.4 F1-Score

F1-score is the harmonic mean of precision and recall.

F1 = 2 × (Precision × Recall) / (Precision + Recall)

### 10.5 Weighted and Macro Averages

Weighted averages account for the number of instances in each class, while macro averages calculate the metric independently for each class and then give each class equal weight.

Both were considered because the candidate dataset contains a substantially larger number of Other candidates than entity candidates.

## 11. Error Analysis

Error analysis was conducted to investigate factors affecting extraction performance.

The analysis included:

- OCR recognition errors.
- Missing OCR output.
- Incorrect entity candidate selection.
- Incomplete address extraction.
- Company candidate ambiguity.
- Incorrect date recognition and selection.
- Incorrect total amount selection.

A manual visual review was conducted for the 16 incorrect non-empty date predictions.

Company and address errors were also investigated by examining the relationship between ground-truth values, predicted values and OCR text.

Similarity-based diagnostic categories were treated as indicators rather than definitive proof of the underlying error source.

## 12. Experimental Reproducibility

Experiments were implemented in Python using separate environments for conventional machine learning and deep learning.

The main environment supported OCR, image processing, NLP and machine learning experiments.

A separate CPU-based environment supported PyTorch and Transformers experiments.

Experiment outputs, evaluation reports, model files and intermediate results were stored in organized project output directories.

## 13. Methodology Summary

The overall methodology followed a staged experimental process:

1. Prepare and inspect the SROIE dataset.
2. Normalize receipt annotations.
3. Evaluate image preprocessing configurations.
4. Extract receipt text using Tesseract OCR.
5. Evaluate OCR performance using WER.
6. Develop rule-based entity extraction methods.
7. Evaluate the final extraction configuration.
8. Develop ML and CNN candidate classifiers.
9. Investigate pretrained LayoutLMv3 representations.
10. Analyze ML model coefficients using XAI.
11. Compare models and investigate extraction errors.

This methodology provides a structured experimental approach to understanding and extracting information from scanned receipts using multiple AI techniques.