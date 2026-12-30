# Intelligent Document Understanding Framework

## 1. Project Title

**How Can AI Understand Information in Scanned Documents? An Intelligent Document Understanding Framework Using Computer Vision, Machine Learning, Deep Learning and Natural Language Processing**

## 2. Project Overview

Intelligent Document Understanding (IDU) is a framework designed to process scanned receipts and automatically extract meaningful information from them.

Many business documents contain important information in printed text, including company names, addresses, transaction dates and total amounts. Extracting this information manually can be time-consuming and may introduce human errors.

This project investigates how computer vision, Optical Character Recognition (OCR), Natural Language Processing (NLP), Machine Learning (ML) and Deep Learning (DL) can be combined to develop an automated document-processing framework.

The framework uses the SROIE receipt dataset to evaluate OCR performance and structured entity extraction. It also investigates machine learning and deep learning approaches for classifying text candidates and explores pretrained LayoutLMv3 document representations.

## 3. Problem Statement

Scanned receipts are generally stored as images rather than structured digital documents. Extracting information from these images presents several challenges:

- Printed characters may be unclear, distorted or incorrectly recognized.
- Different receipts have different layouts and text arrangements.
- Company names and addresses may appear alongside similar text.
- Multiple numbers and dates can make entity identification difficult.
- OCR errors can affect the accuracy of subsequent information extraction.

The project addresses these challenges by developing and evaluating an intelligent framework that converts scanned receipt images into structured information.

## 4. Project Objectives

The main objectives are:

1. To investigate and implement OCR techniques for extracting text from scanned receipts.
2. To compare image preprocessing and Tesseract page segmentation configurations.
3. To evaluate OCR performance using Word Error Rate (WER).
4. To develop NLP-based methods for extracting company names, addresses, dates and total amounts.
5. To implement a rule-based entity extraction approach and evaluate improvements across different versions.
6. To develop a Machine Learning baseline using TF-IDF features and SGD Logistic Regression.
7. To develop a Character Convolutional Neural Network (CNN) for text candidate classification.
8. To investigate pretrained LayoutLMv3 for document representation.
9. To explore Explainable AI through analysis of machine learning model coefficients.
10. To evaluate system performance and investigate the sources of extraction errors.

## 5. Dataset

The project uses the **SROIE (Scanned Receipts OCR and Information Extraction) dataset**.

The dataset contains scanned receipt images and associated annotations used for OCR and information extraction experiments.

### Dataset distribution

| Dataset split | Number of receipts |
|---|---:|
| Training | 626 |
| Testing | 361 |
| Total | 987 |

The annotations provide ground-truth information for four important receipt entities:

- Company
- Address
- Date
- Total

The training annotations are used for developing and evaluating extraction approaches. The test split is used for final evaluation and error analysis.

## 6. Proposed Framework

The framework consists of the following stages:

### Stage 1: Input Document

Scanned receipt images are provided as input to the system.

### Stage 2: Image Processing

OpenCV is used to investigate image-processing operations such as grayscale conversion, enhancement and thresholding.

### Stage 3: Optical Character Recognition

Tesseract OCR is used to recognize text from receipt images. Different configurations are evaluated, and grayscale preprocessing with Page Segmentation Mode 6 is selected as the best-performing tested configuration.

### Stage 4: Text Preprocessing

Recognized text is processed and normalized to support downstream information extraction.

### Stage 5: NLP-Based Entity Extraction

Rule-based extraction methods identify four target entities:

- Company name
- Address
- Date
- Total amount

Multiple rule-based versions are evaluated, with V8.1 retained as the final total extraction configuration.

### Stage 6: Machine Learning

An SGD Logistic Regression classifier is developed using character-level TF-IDF features and numerical text features to classify text candidates.

### Stage 7: Deep Learning

A Character CNN is developed to learn character-level patterns and classify receipt text candidates.

Pretrained LayoutLMv3 is also investigated to examine contextual document representations using OCR text, bounding boxes and receipt images.

### Stage 8: Explainable AI

The coefficients of the trained machine learning classifier are examined to identify character patterns and numerical features that influence its class decision scores.

### Stage 9: Evaluation

The framework is evaluated using OCR metrics, entity extraction accuracy, precision, recall, F1-score, model comparisons and error-source investigations.

## 7. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing |
| Tesseract OCR | Text recognition |
| Pytesseract | Python interface for Tesseract |
| Pandas and NumPy | Data processing |
| Scikit-learn | Machine learning and evaluation |
| TF-IDF | Text feature extraction |
| SGD Logistic Regression | ML classification |
| PyTorch | Deep learning implementation |
| Character CNN | Character-level candidate classification |
| Hugging Face Transformers | LayoutLMv3 experimentation |
| Matplotlib | Data visualization |
| Joblib | Saving the ML model |

## 8. Project Scope

The project focuses on scanned receipt understanding using the SROIE dataset.

Its scope includes:

- Receipt image preprocessing.
- OCR configuration experiments.
- Text normalization.
- Rule-based extraction of structured entities.
- Machine learning and deep learning candidate classification.
- Pretrained document-model inference.
- Explainability through model coefficient analysis.
- Evaluation and diagnostic analysis.

The project does not claim that the ML and CNN candidate classifiers are fully integrated end-to-end receipt extraction systems. Their reported classification results are based on candidate-level evaluation against weak labels.

Similarly, the LayoutLMv3 experiment evaluates pretrained model inference and document representations. It does not include SROIE-specific fine-tuning or entity classification.

## 9. Expected Outcomes

The project aims to demonstrate how multiple AI techniques can contribute to scanned receipt understanding.

The expected outcomes include:

1. An evaluated OCR pipeline for receipt text recognition.
2. A rule-based entity extraction framework.
3. An ML candidate classification baseline.
4. A deep learning Character CNN baseline.
5. A pretrained LayoutLMv3 feasibility experiment.
6. An explainability analysis of ML model features.
7. A consolidated evaluation of system performance and limitations.

## 10. Conclusion

This project investigates the application of computer vision, OCR, NLP, machine learning and deep learning to the problem of understanding scanned receipts.

By combining text recognition, structured entity extraction, candidate classification and model analysis, the framework provides an experimental foundation for automated receipt information extraction.

The project also examines the limitations of OCR-based document processing and identifies opportunities for improving accuracy through more advanced document understanding techniques.