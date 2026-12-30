# Intelligent Document Understanding Framework

## 1. Project Overview

### How Can AI Understand Information in Scanned Documents?

**An Intelligent Document Understanding Framework Using Computer Vision, Machine Learning, Deep Learning and Natural Language Processing**

This project explores how Artificial Intelligence can understand and extract meaningful information from scanned receipt documents. It develops and evaluates an Intelligent Document Understanding (IDU) framework using Optical Character Recognition (OCR), image preprocessing, rule-based information extraction, Machine Learning, Deep Learning, and Natural Language Processing.

The framework uses the SROIE receipt dataset to investigate the extraction of four important entities:

- Company
- Address
- Date
- Total

The project evaluates different OCR preprocessing techniques, develops rule-based extraction methods, investigates Machine Learning and Deep Learning approaches for candidate classification, performs pretrained LayoutLMv3 inference, and analyses model coefficients as an Explainable AI experiment.

The objective is to understand the strengths and limitations of different approaches rather than claim that every investigated model provides a complete end-to-end document understanding solution.

## 2. Problem Statement

Scanned receipts and invoices contain valuable business information, but their content is often stored as images rather than structured digital data.

Extracting information from these documents presents several challenges:

- Variations in receipt layouts and formatting.
- Different fonts, text sizes and image resolutions.
- Noise, blur and inconsistent image quality.
- OCR recognition errors.
- Irregular positioning of important information.
- Difficulty identifying company names, addresses, dates and totals.
- Ambiguity between similar numerical values and text fields.

Traditional OCR can convert document images into text, but OCR alone does not understand the meaning or role of the extracted text.

This project investigates how computer vision, OCR, rule-based methods, Machine Learning, Deep Learning and document-layout information can contribute to an intelligent document understanding framework.

## 3. Project Objectives

The main objectives are:

1. Study scanned receipt documents and the challenges associated with automatic information extraction.
2. Apply image preprocessing techniques to improve OCR performance.
3. Evaluate OCR output using Word Error Rate (WER).
4. Analyse the relationship between OCR confidence and recognition errors.
5. Develop rule-based methods for extracting company, address, date and total information.
6. Improve total extraction through successive rule-based model versions.
7. Investigate Machine Learning-based candidate classification.
8. Investigate a Character-level Convolutional Neural Network for candidate classification.
9. Compare Machine Learning and Deep Learning candidate-classification results.
10. Explore pretrained LayoutLMv3 for document representation and inference.
11. Perform an Explainable AI analysis of Machine Learning model coefficients.
12. Analyse experimental errors, limitations and possible future improvements.

## 4. Dataset

### SROIE Receipt Dataset

The project uses the SROIE receipt dataset, which contains scanned receipt images and corresponding annotations.

The dataset is divided into training and testing subsets.

| Dataset | Number of records |
|---|---:|
| Training | 626 |
| Testing | 361 |
| Total | 987 |

The dataset contains receipt images and annotations used for OCR evaluation and information extraction.

### Target Entities

| Entity | Description |
|---|---|
| Company | Name of the company or business |
| Address | Address information appearing on the receipt |
| Date | Receipt transaction date |
| Total | Total transaction amount |

The training annotations are used for development and evaluation of extraction approaches. The test dataset is used for final evaluation of the selected rule-based extraction approach.

The test set is not used to tune the final V8.1 extraction rules.

## 5. Technologies and Tools

The project uses the following technologies:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and preprocessing |
| Tesseract OCR | Text recognition from receipt images |
| Pytesseract | Python interface for Tesseract |
| NumPy | Numerical operations |
| Pandas | Data processing and analysis |
| Scikit-learn | Machine Learning and evaluation |
| PyTorch | Character-level CNN and LayoutLMv3 inference |
| Hugging Face Transformers | Pretrained LayoutLMv3 |
| SentencePiece | Tokenization dependency |
| Matplotlib | Result visualization |
| Joblib | Saving and loading Machine Learning models |
| JiWER | Word Error Rate evaluation |

### OCR Engine

Tesseract OCR version used:

`5.5.3.20260724`

Tesseract is installed separately from the Python requirements.

The configured executable location is:

`C:\Program Files\Tesseract-OCR\tesseract.exe`

## 6. System Architecture

The proposed framework consists of several experimental stages.

```text
                 SROIE RECEIPT DATASET
                          |
                          v
                 RECEIPT IMAGE INPUT
                          |
                          v
                IMAGE PREPROCESSING
                          |
                          v
                     OCR ENGINE
                  Tesseract OCR
                          |
                          v
                  EXTRACTED TEXT
                          |
             +------------+------------+
             |            |            |
             v            v            v
        OCR ANALYSIS   RULE-BASED    CANDIDATE
        AND EVALUATION EXTRACTION    GENERATION
                          |            |
                          v            v
                   ENTITY OUTPUT   ML / DL
                   Company        CLASSIFICATION
                   Address             |
                   Date                v
                   Total         MODEL COMPARISON
                          |
             +------------+------------+
             |            |            |
             v            v            v
         EVALUATION   LAYOUTLMv3    EXPLAINABLE AI
                      INFERENCE     ANALYSIS
```

The experiments are conducted as separate but related investigations. The Machine Learning, Character CNN and LayoutLMv3 experiments are not presented as fully integrated replacements for the final V8.1 rule-based extraction pipeline.

## 7. Methodology and Experimental Stages

### 7.1 Image Preprocessing

Receipt images are processed using computer vision techniques before OCR.

The investigated preprocessing approaches include:

- Grayscale conversion.
- Image enhancement.
- Adaptive Mean Thresholding.
- Adaptive Gaussian Thresholding.
- Otsu Thresholding.

The objective is to investigate whether preprocessing improves text recognition.

### 7.2 Optical Character Recognition

Tesseract OCR is used to recognize text from receipt images.

Different OCR configurations and preprocessing approaches are evaluated.

The Tesseract Page Segmentation Mode (PSM) 6 configuration applied to grayscale images produced the best average WER among the tested approaches.

### 7.3 OCR Evaluation

OCR performance is evaluated using Word Error Rate.

WER measures the difference between recognized text and reference text.

The calculation is:

\[
WER = \frac{S+D+I}{N}
\]

Where:

- S = Number of substitutions.
- D = Number of deletions.
- I = Number of insertions.
- N = Number of words in the reference text.

A lower WER indicates better text recognition.

OCR confidence is also analysed to investigate its relationship with recognition errors.

### 7.4 Rule-Based Entity Extraction

Rule-based extraction techniques are developed to identify the four target entities.

Different versions of the extraction logic are investigated.

The V3 approach provides the baseline entity extraction results.

The V6 approach uses a hybrid strategy, combining selected components from earlier extraction versions.

The V8 and V8.1 approaches focus on improving total amount extraction.

V8.1 is selected as the final total extraction approach based on training-set evaluation.

### 7.5 Machine Learning Candidate Classification

A Machine Learning baseline is developed to classify OCR-generated text candidates.

The candidate classes are:

- Company
- Address
- Date
- Total
- Other

The experiment uses a TF-IDF-based text representation and numerical features.

An SGD-based Logistic Regression classifier is evaluated using a receipt-level training and validation split.

The experiment uses weak labels generated from the available annotations and candidate-matching procedure.

Therefore, its results represent candidate-level classification performance and should not be interpreted as end-to-end receipt entity extraction accuracy.

### 7.6 Character-Level CNN

A Character-level Convolutional Neural Network is investigated for classifying text candidates.

The model learns character-level patterns from candidate text.

The training dataset is downsampled to reduce computational requirements.

The experiment uses a receipt-level split to separate training and validation receipts.

The CNN is evaluated using accuracy, precision, recall and F1-score.

Its results are candidate-level weak-label classification results, not final end-to-end entity extraction results.

### 7.7 LayoutLMv3

LayoutLMv3 is investigated as a pretrained document understanding model.

The experiment loads the pretrained model and processor, processes a receipt image and examines the generated representations.

The experiment verifies that the model can process document inputs and generate numerical representations.

**Important:** LayoutLMv3 was used for pretrained inference and representation extraction only. It was not fine-tuned on the SROIE training dataset, and no SROIE-specific entity classification or end-to-end extraction accuracy was established.

### 7.8 Explainable AI

An Explainable AI experiment is performed on the Machine Learning candidate classifier.

The experiment analyses the learned model coefficients and the features associated with the five output classes.

The analysis provides insight into the model's learned feature weights.

These coefficient values are not probabilities and do not establish causal explanations. The experiment is a global coefficient analysis rather than a complete explanation of individual predictions.

## 8. Experimental Results

### 8.1 OCR Preprocessing Comparison

The following results were obtained on the test dataset.

| OCR approach | Average WER |
|---|---:|
| Grayscale + PSM 6 | **39.71%** |
| Otsu Thresholding | 44.64% |
| Adaptive Gaussian Thresholding | 44.83% |
| Adaptive Mean Thresholding | 46.16% |

Grayscale preprocessing with Tesseract PSM 6 produced the lowest average WER among the tested configurations.

Compared with the baseline average WER of 43.73%, the PSM 6 approach improved WER by approximately 4.01 percentage points.

### 8.2 OCR Confidence Analysis

The OCR confidence analysis produced the following results:

| Metric | Result |
|---|---:|
| Mean OCR confidence | 73.12 |
| Median OCR confidence | 75.35 |
| Average WER | 39.71% |
| Average recognized words | 120.38 |
| Pearson correlation between confidence and WER | -0.7590 |
| Spearman correlation between confidence and WER | -0.6908 |

The negative correlation indicates that higher OCR confidence was generally associated with lower WER in the evaluated receipts.

However, OCR confidence should be treated as a heuristic indicator rather than a calibrated probability of correctness.

### 8.3 Rule-Based Entity Extraction Results

The final V8.1 test evaluation produced the following results:

| Entity | Correct predictions | Test records | Exact-match accuracy |
|---|---:|---:|---:|
| Company | 128 | 361 | 35.46% |
| Address | 121 | 361 | 33.52% |
| Date | 263 | 351 | 74.93% |
| Total | 237 | 361 | 65.65% |

Date evaluation uses 351 records with valid ground-truth dates.

### 8.4 Total Extraction: V3 vs V8.1

The final V8.1 approach is compared with the V3 baseline.

| Metric | V3 | V8.1 |
|---|---:|---:|
| Correct predictions | 196 | 237 |
| Incorrect predictions | 129 | 89 |
| Missing predictions | 36 | 35 |
| Exact-match accuracy | 54.29% | **65.65%** |

V8.1 produced 41 more correct total predictions than V3.

This represents an improvement of approximately 11.36 percentage points in exact-match accuracy.

The final V8.1 total extraction metrics are:

| Metric | Result |
|---|---:|
| Precision | 72.70% |
| Recall | 65.65% |
| F1-score | 69.00% |
| Exact-match accuracy | 65.65% |

### 8.5 Machine Learning and Character CNN Comparison

The Machine Learning baseline and Character CNN are compared using candidate-level validation metrics.

| Metric | ML baseline | Character CNN |
|---|---:|---:|
| Accuracy | 93.36% | 93.80% |
| Weighted Precision | 96.21% | 96.36% |
| Weighted Recall | 93.36% | 93.80% |
| Weighted F1-score | 94.42% | 94.77% |
| Macro Precision | Approximately 51.00% | 63.65% |
| Macro Recall | Approximately 81.00% | 71.32% |
| Macro F1-score | Approximately 61.00% | 62.43% |

The Character CNN achieved slightly higher overall accuracy and macro F1-score.

The ML macro precision, macro recall and macro F1 values are approximate because they were parsed from a rounded classification report. The original full-precision ML macro metrics were not retained in the comparison output.

The CNN showed a modest advantage in macro F1-score. However, the class-wise results differ, and neither model performs best across every class.

The high performance on the dominant `Other` class also influences the weighted metrics. Macro metrics provide additional insight into performance across the less frequent entity classes.

**Important evaluation distinction:** These metrics measure candidate-level classification using weak labels. They must not be directly compared with the V8.1 end-to-end entity extraction accuracy on the test receipts.

### 8.6 LayoutLMv3 Inference Results

The pretrained LayoutLMv3 inference experiment successfully processed a receipt image.

| Measurement | Result |
|---|---:|
| OCR words processed | 84 |
| Input token shape | (1, 512) |
| Bounding box shape | (1, 512, 4) |
| Pixel value shape | (1, 3, 224, 224) |
| Model loading time | 203.27 seconds |
| CPU inference time | 15.72 seconds |
| Hidden representation shape | (1, 453, 768) |

These results demonstrate successful pretrained inference and representation extraction.

They do not represent fine-tuned SROIE entity extraction performance.

### 8.7 Explainable AI Results

The Machine Learning coefficient analysis examined the learned feature weights.

The model used:

- 30,000 TF-IDF features.
- 11 numerical features.
- Five output classes.
- A coefficient matrix containing five rows and 30,011 feature columns.

The experiment provides a global view of the learned feature weights and their association with the model classes.

It does not establish causal relationships or provide calibrated prediction probabilities.

## 9. Project Structure

The project is organized into dataset, experimental output, documentation and Python script directories. Four core runtime files remain in the project root, while supporting experimental scripts are grouped under `scripts/`.

```text
Intelligent-Document-Understanding/
|
|-- Dataset/
|   `-- Raw/
|       |-- train/
|       |   |-- images/
|       |   `-- annotations.jsonl
|       `-- test/
|           |-- images/
|           `-- annotations.jsonl
|
|-- Output/
|   |-- Enhanced_All/
|   |-- Images/
|   |-- Multiple_PSM_Test/
|   |-- NLP_Entity_Extraction/
|   |-- Preprocessing_Test/
|   |-- PSM6_All/
|   |-- PSM_Preprocessing_Test/
|   |-- Deep_Learning/
|   `-- Explainable_AI/
|
|-- scripts/
|   |-- dataset/
|   |-- ocr/
|   |-- preprocessing/
|   |-- entity_extraction/
|   |-- evaluation/
|   |-- analysis/
|   |-- machine_learning/
|   |-- deep_learning/
|   |-- layoutlm/
|   |-- visualization/
|   `-- maintenance/
|
|-- docs/
|   |-- PROJECT_OVERVIEW.md
|   |-- METHODOLOGY.md
|   |-- EXPERIMENTAL_RESULTS.md
|   `-- LIMITATIONS_AND_FUTURE_WORK.md
|
|-- run_framework.py
|-- rule_based_entity_extraction_v2.py
|-- rule_based_entity_extraction_v3.py
|-- rule_based_entity_extraction_v8_1.py
|-- requirements.txt
|-- requirements-dl.txt
|-- .gitignore
`-- README.md
```

The four Python files in the project root provide the main framework and core rule-based entity extraction functionality:

- `run_framework.py` â€” runs the integrated document understanding framework.
- `rule_based_entity_extraction_v2.py` â€” provides the address extraction implementation.
- `rule_based_entity_extraction_v3.py` â€” provides the company, date and baseline total extraction implementation.
- `rule_based_entity_extraction_v8_1.py` â€” provides the improved total extraction implementation.

The `scripts` directory contains supporting scripts grouped by experimental purpose. This separation keeps the main runtime files accessible while organizing the individual experiments and analysis workflows.

The `Output` directory contains generated experimental results, OCR outputs, evaluation reports, model-related artifacts and analysis results. These files support the experiments described in this project.

The `Backup` directory is maintained separately as a local backup of the original Python scripts before organization.

## 10. Important Experimental Scripts

Supporting experimental scripts are organized into the following directories:

| Script directory | Experimental purpose |
|---|---|
| `scripts/dataset/` | Dataset preparation, annotation normalization and dataset-related utilities |
| `scripts/ocr/` | OCR execution, Tesseract configuration and OCR experiments |
| `scripts/preprocessing/` | Image preprocessing and enhancement experiments |
| `scripts/entity_extraction/` | Rule-based entity extraction experiments and test implementations |
| `scripts/evaluation/` | Evaluation of OCR and entity extraction results |
| `scripts/analysis/` | Error analysis, OCR confidence analysis and experimental investigations |
| `scripts/machine_learning/` | Machine Learning candidate classification |
| `scripts/deep_learning/` | Character-level CNN experiments |
| `scripts/layoutlm/` | LayoutLMv3 inference experiments |
| `scripts/visualization/` | Visual analysis, result presentation and contact-sheet generation |
| `scripts/maintenance/` | Script inventory and project maintenance utilities |

Important root-level framework and extraction files:

- `run_framework.py`
- `rule_based_entity_extraction_v2.py`
- `rule_based_entity_extraction_v3.py`
- `rule_based_entity_extraction_v8_1.py`

The supporting scripts implement the experimental workflow, including OCR comparisons, image preprocessing, entity extraction, evaluation, candidate-level Machine Learning and Deep Learning classification, LayoutLMv3 inference, Explainable AI and consolidated reporting.

Important supporting script paths:

- `scripts/machine_learning/train_ml_entity_classifier.py` â€” trains the Machine Learning candidate classifier.
- `scripts/machine_learning/explain_ml_entity_classifier.py` â€” analyses learned Machine Learning coefficients.
- `scripts/evaluation/create_final_consolidated_report.py` â€” generates the final consolidated entity evaluation report.

The project stores its script inventory records in `docs/project_inventory/`:

- `docs/project_inventory/script_inventory.csv`
- `docs/project_inventory/script_inventory_detailed.csv`

The experimental scripts generate their corresponding outputs under the `Output` directory. Scripts that use project-relative paths should be executed from the project root unless their implementation specifies otherwise.
## 11. Installation and Environment

### 11.1 Prerequisites

The project requires:

- Python 3.12.6.
- Windows or a compatible Python environment.
- Tesseract OCR.
- Required Python packages.
- Sufficient disk space for the dataset and experimental outputs.

### 11.2 Main Python Environment

Create a virtual environment:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install the main dependencies:

```powershell
python -m pip install -r requirements.txt
```

### 11.3 Deep Learning Environment

Deep Learning experiments use a separate environment.

Create the environment:

```powershell
python -m venv dl_venv
```

Activate it:

```powershell
.\dl_venv\Scripts\Activate.ps1
```

Install the Deep Learning dependencies:

```powershell
python -m pip install --upgrade pip
```

```powershell
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dl.txt
```

The separate environment helps isolate Deep Learning dependencies from the main OCR and Machine Learning environment.

### 11.4 Tesseract OCR Installation

Tesseract OCR must be installed separately on the system.

The project used the following executable path:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

If Tesseract is installed in a different location, the configured executable path in the relevant Python scripts may need to be updated.

## 12. Evaluation Metrics

The project uses different evaluation metrics depending on the experiment.

### Word Error Rate

Used to measure OCR recognition errors.

Lower WER indicates better OCR performance.

### Accuracy

Measures the proportion of correctly classified candidates or correctly extracted entities, depending on the evaluation task.

### Precision

Measures how many predicted positive instances are correct.

### Recall

Measures how many actual positive instances are successfully identified.

### F1-score

The harmonic mean of precision and recall.

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
\]

### Exact-Match Accuracy

For entity extraction, a prediction is considered correct when it matches the normalized ground-truth entity exactly.

### Macro and Weighted Metrics

Macro metrics calculate the average performance across classes without weighting by class frequency.

Weighted metrics account for the number of instances in each class.

This distinction is important because the candidate dataset contains a much larger `Other` class than the individual entity classes.

## 13. Limitations

The project has several limitations.

### OCR Limitations

- OCR performance depends on image quality and receipt layout.
- Some text recognition errors remain even after preprocessing.
- Higher OCR confidence does not guarantee correct text recognition.
- Four test receipts produced empty OCR output in the evaluated PSM 6 results.

### Rule-Based Extraction Limitations

- Company and address extraction remain challenging.
- Different receipt layouts can require different extraction rules.
- OCR errors can prevent the correct entity from being identified.
- Rule-based extraction may fail when the expected text patterns are absent or ambiguous.

### Machine Learning Limitations

- Candidate labels are weak labels generated through the annotation and candidate-matching procedure.
- Candidate-level validation metrics do not establish end-to-end extraction accuracy.
- Class imbalance affects overall performance.
- Some entity classes have lower F1-scores than the dominant `Other` class.

### Character CNN Limitations

- The training data was downsampled to reduce computational requirements.
- The model was evaluated at candidate level.
- Its results do not establish complete document-level information extraction performance.

### LayoutLMv3 Limitations

- The experiment used pretrained inference and representation extraction only.
- The model was not fine-tuned on SROIE.
- No SROIE-specific entity classification accuracy was established.
- CPU inference and model loading require additional processing time.

### Explainable AI Limitations

- The coefficient analysis is a global feature-weight analysis.
- Coefficients are not probabilities.
- The analysis does not establish causal relationships.
- Individual prediction explanations were not developed.

### Computational Limitations

The experiments were conducted using available local computing resources. Some Deep Learning experiments were therefore limited in training duration and computational scale.

## 14. Future Work

Possible future improvements include:

1. Fine-tune LayoutLMv3 on the SROIE dataset for document entity extraction.
2. Investigate end-to-end document understanding architectures.
3. Improve company and address extraction.
4. Develop stronger methods for handling OCR errors.
5. Investigate more advanced candidate-ranking approaches.
6. Explore improved handling of class imbalance.
7. Evaluate models on additional receipt and invoice datasets.
8. Investigate confidence calibration.
9. Develop individual prediction explanations using suitable Explainable AI techniques.
10. Integrate OCR, layout information and entity extraction into a unified framework.
11. Evaluate the framework on documents with different layouts and image-quality conditions.

These improvements could help move the framework towards more robust and generalizable document understanding.

## 15. Conclusion

This project investigated an Intelligent Document Understanding framework for extracting meaningful information from scanned receipts using Computer Vision, OCR, rule-based extraction, Machine Learning, Deep Learning and NLP.

The OCR experiments identified grayscale preprocessing with Tesseract PSM 6 as the best-performing tested configuration, achieving an average WER of **39.71%**.

The rule-based extraction experiments demonstrated an improvement in total amount extraction. The final V8.1 approach achieved **65.65% exact-match accuracy**, compared with **54.29%** for the V3 baseline, representing an improvement of approximately **11.36 percentage points**.

Machine Learning and Character CNN experiments demonstrated promising candidate-level classification performance. The Character CNN achieved slightly higher overall accuracy and macro F1-score, although performance varied across classes.

The LayoutLMv3 experiment successfully demonstrated pretrained document processing and representation extraction. However, it was not fine-tuned for SROIE-specific entity extraction.

The Explainable AI experiment provided a global analysis of learned Machine Learning coefficients.

Overall, the project demonstrates how multiple AI techniques can contribute to scanned-document understanding while highlighting the challenges associated with OCR quality, entity extraction, class imbalance and computational resources.

## 16. Detailed Project Documentation

Additional documentation is available in the `docs` directory.

| Document | Description |
|---|---|
| `PROJECT_OVERVIEW.md` | Project background, objectives and overall description |
| `METHODOLOGY.md` | Detailed experimental methodology and implementation |
| `EXPERIMENTAL_RESULTS.md` | Experimental results, comparisons and analysis |
| `LIMITATIONS_AND_FUTURE_WORK.md` | Project limitations and possible improvements |

These documents provide further explanations of the experiments, methodology, findings and future research directions.

---

**Project:** Intelligent Document Understanding Framework

**Degree:** MSc Data Science Final-Year Project

**Dataset:** SROIE Receipt Dataset

**Primary Entities:** Company, Address, Date and Total

**Programming Language:** Python

**Core Areas:** Computer Vision, OCR, Machine Learning, Deep Learning, NLP and Explainable AI

**Project Status:** Experimental implementation and evaluation completed; findings and limitations documented.


