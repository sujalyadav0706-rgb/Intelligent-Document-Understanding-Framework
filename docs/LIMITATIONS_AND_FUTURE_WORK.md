# Limitations and Future Work

## 1. Introduction

The Intelligent Document Understanding Framework combines computer vision, Optical Character Recognition (OCR), Natural Language Processing (NLP), Machine Learning (ML), Deep Learning (DL) and Explainable AI (XAI) to extract structured information from scanned receipts.

Although the experiments demonstrated promising results, several technical and methodological limitations were identified.

This chapter discusses the limitations of the implemented framework and presents possible directions for future development.

## 2. Dataset Limitations

The experiments used the SROIE receipt dataset, containing 626 training receipts and 361 test receipts.

Although the dataset provides annotated receipt images and important business entities, it has several limitations.

- The dataset is limited to receipt-style documents.
- Receipt layouts, fonts, printing quality and image characteristics vary.
- The number of training receipts is relatively small for training large deep learning models.
- Performance on other document categories, such as invoices, forms and bank statements, has not been established.
- The dataset may not represent all real-world document conditions.

### Future Improvements

Future work could include:

- Evaluating the framework on additional public document datasets.
- Expanding the dataset with different receipt and invoice layouts.
- Testing documents captured under different lighting and image-quality conditions.
- Evaluating generalization across different document categories.
- Using carefully verified annotations to improve model training.

## 3. OCR Limitations

Tesseract OCR was used to recognize text from receipt images.

The best tested configuration was grayscale preprocessing with Page Segmentation Mode 6, which achieved an average test WER of 39.71%.

However, OCR performance remained inconsistent across individual receipts.

Some receipts improved after preprocessing, while others experienced higher recognition errors.

OCR limitations included:

- Incorrect recognition of similar-looking characters.
- Missing or incomplete text.
- Difficulty recognizing small or unclear printed text.
- Errors involving numbers, decimal points and dates.
- Variations caused by receipt layout and image quality.

The confidence analysis also showed that confidence scores are not perfect indicators of transcription correctness.

### Future Improvements

Potential improvements include:

- Evaluating additional OCR engines.
- Comparing OCR configurations using document-specific characteristics.
- Applying layout-aware preprocessing.
- Investigating image enhancement methods for low-quality receipts.
- Using OCR ensembles where appropriate.
- Developing confidence-based review mechanisms to identify uncertain OCR outputs.

Any additional OCR approach should be evaluated against the same ground-truth transcription methodology.

## 4. Rule-Based Entity Extraction Limitations

The rule-based extraction framework was developed through multiple versions.

The final selected configurations used different approaches for Company, Address, Date and Total extraction.

The final test results were:

| Entity | Exact-Match Accuracy |
|---|---:|
| Company | 35.46% |
| Address | 33.52% |
| Date | 74.93% |
| Total | 65.65% |

Date and Total extraction achieved higher accuracy than Company and Address extraction.

The lower Company and Address results indicate that identifying the correct text candidate remains challenging.

Important limitations include:

- Receipt layouts vary considerably.
- Company names may resemble other receipt text.
- Address information may span multiple lines.
- OCR errors can change important characters.
- Multiple numerical values can resemble the final payable amount.
- Rule-based methods depend on predefined patterns and contextual conditions.
- Exact-match evaluation does not award partial credit for nearly correct predictions.

The error analysis identified cases where the correct or partially correct text appeared to be supported by OCR output but was not selected correctly.

However, similarity-based diagnostic categories do not establish the exact cause of every extraction error.

### Future Improvements

Possible improvements include:

- Developing layout-aware entity candidate selection.
- Combining OCR text with bounding-box coordinates.
- Applying more robust multi-line address recognition.
- Using entity-specific candidate ranking.
- Investigating hybrid rule-based and machine learning extraction.
- Applying human review to uncertain predictions.
- Evaluating partial-match and character-level metrics alongside exact-match accuracy.

## 5. Machine Learning Limitations

The machine learning baseline used SGD Logistic Regression with character-level TF-IDF features and numerical features.

The model classified text candidates into five categories:

- Company
- Address
- Date
- Total
- Other

The model achieved a validation accuracy of 93.36% and a macro F1-score of approximately 0.61.

However, these results must be interpreted carefully.

### 5.1 Weak Supervision

Candidate labels were generated using approximate matching against annotated entity values.

Consequently, the candidate labels may contain noise.

A candidate may be incorrectly labelled because of:

- OCR recognition differences.
- Text normalization differences.
- Partial entity matches.
- Candidate-window construction.
- Ambiguous text patterns.

The model therefore learned from automatically generated candidate labels rather than a completely manually verified candidate-level annotation set.

### 5.2 Class Imbalance

The Other category represented the majority of validation candidates.

This contributed to high weighted performance and made accuracy alone insufficient for evaluating the minority entity classes.

### 5.3 Candidate-Level Evaluation

The model was evaluated on candidate classification rather than complete end-to-end receipt extraction.

Its validation results should not be interpreted as the final accuracy of a complete document understanding system.

### Future Improvements

Future ML work could include:

- Creating a manually verified candidate-level dataset.
- Investigating alternative classification algorithms.
- Improving class balancing.
- Evaluating probability calibration and class-specific thresholds.
- Incorporating layout and positional features.
- Testing the model as part of an end-to-end extraction pipeline.
- Measuring performance using independently verified entity-level predictions.

## 6. Deep Learning Limitations

A Character CNN was implemented using PyTorch.

The model used character embeddings, convolutional layers and numerical features.

It achieved a validation macro F1-score of 0.6243.

Although this was slightly higher than the ML baseline's approximate macro F1-score of 0.61, performance varied between entity classes.

The CNN performed better for Address and Total, while the ML baseline performed better for Company and Date.

### 6.1 Training Data Limitations

The CNN was trained using weak candidate labels generated from the training receipts.

The majority Other class was downsampled during training to reduce class imbalance.

The validation dataset was not downsampled.

This difference in training and validation distributions should be considered when interpreting the results.

### 6.2 Computational Limitations

Training was performed on CPU using a relatively small model.

The experiment was designed to demonstrate a practical character-based deep learning baseline within the available computational environment.

It was not intended to establish the performance of large-scale deep learning architectures.

### Future Improvements

Future deep learning experiments could investigate:

- Larger manually verified candidate datasets.
- Improved class-balancing strategies.
- Additional character and word-level representations.
- Layout-aware neural architectures.
- More extensive hyperparameter evaluation.
- GPU-based training where suitable hardware is available.
- End-to-end entity extraction evaluation.

## 7. LayoutLMv3 Limitations

The pretrained `microsoft/layoutlmv3-base` model was successfully loaded and evaluated using receipt image, OCR text and bounding-box information.

The experiment generated contextual document representations.

However, the model was not fine-tuned using the SROIE training annotations.

No SROIE-specific entity classification accuracy was measured.

Therefore, this experiment demonstrates the feasibility of pretrained document representation extraction rather than a completed LayoutLMv3 entity extraction system.

### Reasons for the Limited Experiment

- The pretrained model required substantial computational resources.
- Model loading and inference were relatively time-consuming on CPU.
- Fine-tuning would require additional training time and resource management.
- The available training dataset was limited.
- The project environment did not include a suitable CUDA-enabled GPU.

### Future Improvements

Future work could include:

- Fine-tuning LayoutLMv3 for the SROIE entity labels.
- Investigating smaller document understanding architectures.
- Using GPU acceleration.
- Evaluating token-level entity classification.
- Comparing LayoutLMv3 against the existing rule-based and candidate-classification approaches.
- Measuring entity-level precision, recall and F1-score on the independent test dataset.

## 8. Explainable AI Limitations

The Explainable AI experiment investigated the coefficients of the SGD Logistic Regression classifier.

Character-level TF-IDF features and numerical feature coefficients were examined to understand their contribution to class decision scores.

This provided a global view of the model's learned feature relationships.

However, coefficient analysis has limitations:

- It explains global model behaviour rather than individual predictions.
- Character n-grams may appear in multiple entity categories.
- Coefficients are influenced by feature representation and scaling.
- Positive and negative coefficients are not causal explanations.
- Coefficients do not represent calibrated probabilities.

### Future Improvements

Further explainability work could investigate:

- SHAP-based explanations for individual candidate predictions.
- LIME-based local explanations.
- Feature importance comparisons across entity categories.
- Visual explanations using receipt bounding boxes.
- Explanations that connect selected entities to their original receipt locations.

## 9. Evaluation Limitations

Different parts of the project use different evaluation methodologies.

OCR performance was measured using Word Error Rate.

Rule-based entity extraction was evaluated using exact-match entity comparison and additional precision, recall and F1 metrics.

Machine learning and Character CNN experiments were evaluated using candidate-level classification metrics.

LayoutLMv3 was evaluated through successful inference and representation generation rather than entity prediction accuracy.

These evaluation results are not directly interchangeable.

In particular, candidate-level classification accuracy should not be compared directly with end-to-end entity extraction accuracy.

The final test dataset was used for performance measurement and error analysis. It was not used as an iterative training or hyperparameter-tuning dataset.

### Future Improvements

A more comprehensive evaluation framework could include:

- Character Error Rate and Word Error Rate for OCR.
- Exact-match and normalized-match entity metrics.
- Entity-level precision, recall and F1-score.
- Candidate-level classification metrics.
- Per-document performance analysis.
- Statistical uncertainty estimates.
- Evaluation across additional document datasets.

## 10. Future Development of the Framework

The framework could be extended into a more comprehensive document understanding system.

A possible future architecture is:

1. Input scanned receipt or invoice.
2. Image quality assessment and preprocessing.
3. OCR text recognition and bounding-box extraction.
4. Layout-aware document representation.
5. Entity candidate generation.
6. Machine learning or deep learning entity classification.
7. Entity normalization and validation.
8. Explainability and confidence assessment.
9. Structured output generation.
10. Human verification of uncertain results.

This architecture would combine the strengths of OCR, document layout understanding and entity classification.

## 11. Conclusion

The project successfully explored multiple approaches to intelligent document understanding, including computer vision, OCR, rule-based NLP, machine learning, deep learning and Explainable AI.

The experiments also revealed important limitations involving OCR recognition, entity selection, weak supervision, computational resources and model evaluation.

The results show that no single method solved every document extraction challenge.

Future improvements should focus on better OCR quality, more reliable entity candidate selection, stronger training annotations, layout-aware models and more comprehensive explainability.

The limitations identified in this study provide a clear direction for extending the framework into a more robust and general-purpose document understanding system.