# Experimental Results and Analysis

## 1. Introduction

This chapter presents the experimental results obtained during the development of the Intelligent Document Understanding Framework using the SROIE receipt dataset.

The experiments cover OCR preprocessing, text recognition, OCR confidence analysis, rule-based entity extraction, machine learning, deep learning, LayoutLMv3 inference and Explainable AI.

The training dataset contained 626 receipts, while the independent test dataset contained 361 receipts.

Results are presented according to the type of experiment. Candidate-level classification results are distinguished from end-to-end entity extraction results.

## 2. OCR Experimental Results

### 2.1 OCR Preprocessing Comparison

Multiple image preprocessing configurations were evaluated to determine their effect on receipt text recognition.

The following average WER results were obtained:

| OCR Configuration | Average WER |
|---|---:|
| Baseline grayscale OCR | 43.73% |
| Grayscale + PSM 6 | 39.71% |
| Enhanced preprocessing | 46.09% |
| Adaptive Mean Thresholding | 46.16% |
| Adaptive Gaussian Thresholding | 44.83% |
| Otsu Thresholding | 44.64% |

Grayscale preprocessing with Tesseract PSM 6 achieved the lowest average WER among the tested configurations.

Compared with the baseline grayscale OCR result, PSM 6 reduced average WER by approximately 4.01 percentage points.

Therefore, grayscale preprocessing with PSM 6 was selected for subsequent OCR and entity extraction experiments.

### 2.2 Receipt-Level OCR Comparison

The PSM 6 configuration was evaluated across all 361 test receipts.

| Comparison Outcome | Number of Receipts |
|---|---:|
| Improved | 188 |
| Worsened | 137 |
| Unchanged | 36 |
| Total | 361 |

Although PSM 6 improved the overall average WER, individual receipt performance varied.

This indicates that a configuration that improves average OCR performance does not necessarily improve every document.

### 2.3 OCR Confidence Analysis

Tesseract confidence scores were investigated to understand their relationship with OCR transcription errors.

| Metric | Result |
|---|---:|
| Mean confidence | 73.12 |
| Median confidence | 75.35 |
| Mean WER | 39.71% |
| Pearson confidence-WER correlation | -0.7590 |
| Spearman confidence-WER correlation | -0.6908 |
| Empty OCR outputs | 4 |

Both correlation coefficients indicate a negative relationship between OCR confidence and WER.

Higher confidence scores were generally associated with lower transcription errors in the evaluated receipts.

However, OCR confidence is a heuristic measure and should not be interpreted as a calibrated probability of correctness.

## 3. Rule-Based Entity Extraction Results

### 3.1 Development of Rule-Based Versions

Multiple rule-based extraction implementations were developed to improve the identification of Company, Address, Date and Total entities.

The versions investigated different extraction rules, normalization strategies, candidate selection approaches and contextual scoring methods.

The V6 implementation combined selected extraction methods from earlier versions.

The V8 implementation introduced context-aware total candidate ranking.

V8.1 further refined total extraction through candidate acceptance thresholds, score-margin checks and exclusion rules.

### 3.2 Training Evaluation of Selected Versions

The following training results summarize the development of the selected rule-based configurations.

| Entity | V3 Correct | V3 Accuracy | V6 Correct | V6 Accuracy |
|---|---:|---:|---:|---:|
| Company | 229/626 | 36.58% | 229/626 | 36.58% |
| Address | 187/625 | 29.92% | 191/625 | 30.56% |
| Date | 490/626 | 78.27% | 490/626 | 78.27% |
| Total | 373/625 | 59.68% | 373/625 | 59.68% |

V6 retained the V3 Company, Date and Total extraction approaches while using the V2 Address extraction approach.

### 3.3 V8 and V8.1 Training Comparison

V8.1 was developed to improve total extraction using contextual candidate selection.

| Metric | V8 | V8.1 |
|---|---:|---:|
| Correct totals | 432 | 435 |
| Valid ground-truth totals | 625 | 625 |
| Exact-match accuracy | 69.12% | 69.60% |
| Precision | 74.10% | 74.61% |
| Recall | 69.12% | 69.60% |
| F1-score | 71.52% | 72.02% |

V8.1 achieved three additional correct predictions compared with V8.

The improvement was approximately 0.48 percentage points in exact-match accuracy.

The final V8.1 configuration was retained for the test evaluation.

## 4. Final Entity Extraction Test Results

### 4.1 Overall Performance

The final entity extraction evaluation was conducted using 361 test receipts.

| Entity | Valid Ground Truth | Correct | Errors | Exact-Match Accuracy |
|---|---:|---:|---:|---:|
| Company | 361 | 128 | 233 | 35.46% |
| Address | 361 | 121 | 240 | 33.52% |
| Date | 351 | 263 | 88 | 74.93% |
| Total | 361 | 237 | 124 | 65.65% |

Date evaluation excluded ten records without valid date ground truth.

Among the four entities, Date achieved the highest exact-match accuracy, followed by Total.

Company and Address remained more challenging because of variations in receipt layouts, OCR recognition errors and ambiguous text candidates.

### 4.2 Total Extraction: V3 versus V8.1

The final V8.1 total extraction configuration was compared with the V3 baseline.

| Metric | V3 | V8.1 |
|---|---:|---:|
| Correct predictions | 196 | 237 |
| Test receipts | 361 | 361 |
| Exact-match accuracy | 54.29% | 65.65% |

V8.1 achieved 41 additional net exact matches.

The accuracy improvement was 11.36 percentage points.

### 4.3 Prediction Transition Analysis

| Outcome | Number |
|---|---:|
| Both V3 and V8.1 correct | 191 |
| Both V3 and V8.1 incorrect | 119 |
| V3 correct, V8.1 incorrect | 5 |
| V3 incorrect, V8.1 correct | 46 |

The improvement was not achieved without regressions. V8.1 improved 46 receipts relative to V3 but introduced five regressions.

### 4.4 Final V8.1 Total Metrics

The corrected total evaluation produced the following results:

| Metric | Value |
|---|---:|
| Correct predictions | 237 |
| Incorrect non-empty predictions | 89 |
| Missing predictions | 35 |
| Non-empty predictions | 326 |
| Precision | 72.70% |
| Recall | 65.65% |
| F1-score | 69.00% |
| Exact-match accuracy | 65.65% |

Precision was calculated using the 326 non-empty predictions.

Recall and exact-match accuracy were calculated using all 361 valid ground-truth receipts.

## 5. Company and Address Error Analysis

### 5.1 Address Error Categories

There were 240 incorrect Address predictions.

| Diagnostic Category | Count | Percentage |
|---|---:|---:|
| Strong OCR support; possible extraction error | 190 | 79.17% |
| Partial OCR support; possible extraction error | 28 | 11.67% |
| No strong ground-truth match in OCR | 13 | 5.42% |
| Correct text likely in OCR but not extracted | 4 | 1.67% |
| Weak OCR support; possible OCR or layout error | 4 | 1.67% |
| Possible extraction or OCR quality error | 1 | 0.42% |

A total of 218 Address errors (90.83%) had strong or partial OCR support according to the diagnostic similarity categories.

This suggests that entity selection and extraction may account for a substantial portion of Address errors.

### 5.2 Company Error Categories

There were 233 incorrect Company predictions.

| Diagnostic Category | Count | Percentage |
|---|---:|---:|
| Strong OCR support; possible extraction error | 159 | 68.24% |
| Partial OCR support; possible extraction error | 40 | 17.17% |
| Weak OCR support; possible OCR or layout error | 23 | 9.87% |
| No strong ground-truth match in OCR | 10 | 4.29% |
| Correct text likely in OCR but not extracted | 1 | 0.43% |

A total of 199 Company errors (85.41%) had strong or partial OCR support according to the diagnostic similarity categories.

These findings indicate that candidate identification and selection are important areas for further investigation.

The categories are based on similarity-based diagnostic analysis and do not prove that the complete correct entity was available in OCR.

## 6. Date Error Analysis

The Date evaluation contained 351 valid ground-truth records.

| Metric | Count |
|---|---:|
| Correct predictions | 263 |
| Incorrect or missing predictions | 88 |
| Incorrect non-empty predictions manually reviewed | 16 |

The 16 incorrect non-empty predictions were manually reviewed against the receipt images.

| Visual Review Category | Count | Percentage |
|---|---:|---:|
| OCR recognition errors | 13 | 81.25% |
| Candidate selection errors | 2 | 12.50% |
| OCR or image quality issue | 1 | 6.25% |

The review suggests that character recognition errors were a major contributor among the manually reviewed incorrect non-empty date predictions.

These findings apply only to the 16 manually reviewed cases, not all 88 date errors.

## 7. Machine Learning Results

### 7.1 SGD Logistic Regression

The machine learning baseline used character-level TF-IDF features and numerical features to classify receipt text candidates.

A total of 53,757 candidates were generated.

| Dataset | Receipts | Candidates |
|---|---:|---:|
| Training | 497 | 43,139 |
| Validation | 125 | 10,618 |

The model achieved the following validation performance:

| Metric | Score |
|---|---:|
| Accuracy | 0.9336 |
| Weighted Precision | 0.9621 |
| Weighted Recall | 0.9336 |
| Weighted F1 | 0.9442 |
| Macro F1 | 0.6100 |

Class-wise F1-scores were:

| Class | F1-score |
|---|---:|
| Address | 0.47 |
| Company | 0.66 |
| Date | 0.44 |
| Other | 0.96 |
| Total | 0.50 |

The Other category contained the majority of validation candidates, which strongly influenced weighted performance.

The macro F1-score provides a more balanced view of the model's performance across the five classes.

## 8. Deep Learning Results

### 8.1 Character CNN

A Character CNN was trained using PyTorch to classify receipt text candidates.

The model used character embeddings, two convolution branches and numerical input features.

Training was conducted for three epochs on CPU.

The training candidate dataset was reduced through majority-class downsampling, while the complete validation set was retained.

### 8.2 CNN Validation Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.9380 |
| Weighted Precision | 0.9636 |
| Weighted Recall | 0.9380 |
| Weighted F1 | 0.9477 |
| Macro Precision | 0.6365 |
| Macro Recall | 0.7132 |
| Macro F1 | 0.6243 |

Class-wise F1-scores were:

| Class | F1-score |
|---|---:|
| Address | 0.73 |
| Company | 0.47 |
| Date | 0.34 |
| Other | 0.97 |
| Total | 0.61 |

The CNN achieved a macro F1-score of 0.6243 on the validation candidate set.

## 9. Machine Learning versus Deep Learning Comparison

Both models were evaluated using the same 10,618 validation candidates from 125 held-out receipts.

### 9.1 Overall Comparison

| Metric | SGD Logistic Regression | Character CNN |
|---|---:|---:|
| Accuracy | 0.9336 | 0.9380 |
| Weighted Precision | 0.9621 | 0.9636 |
| Weighted Recall | 0.9336 | 0.9380 |
| Weighted F1 | 0.9442 | 0.9477 |
| Macro Precision | 0.5100* | 0.6365 |
| Macro Recall | 0.8100* | 0.7132 |
| Macro F1 | 0.6100* | 0.6243 |

*The ML macro precision, recall and F1 values above are approximate values parsed from a rounded classification report. The comparison script did not recover their full-precision values.*

### 9.2 Class-Wise Comparison

| Class | ML F1 | CNN F1 | Higher Result |
|---|---:|---:|---|
| Address | 0.47 | 0.73 | CNN |
| Company | 0.66 | 0.47 | ML |
| Date | 0.44 | 0.34 | ML |
| Other | 0.96 | 0.97 | CNN |
| Total | 0.50 | 0.61 | CNN |

### 9.3 Interpretation

The Character CNN achieved slightly higher overall accuracy, weighted F1 and macro F1 than the SGD Logistic Regression baseline.

However, the difference in macro F1 was modest.

Performance varied by entity category:

- CNN performed better for Address and Total.
- ML performed better for Company and Date.
- Both models achieved similar performance for Other.

The CNN used majority-class downsampling during training, while the ML model used the full candidate training set.

Both models were trained and evaluated using weak candidate labels generated through approximate matching.

Therefore, these results measure candidate classification performance and should not be interpreted as end-to-end receipt entity extraction accuracy.

They should also not be directly compared with the V8.1 rule-based test-set exact-match results.

## 10. LayoutLMv3 Results

### 10.1 Pretrained Inference Experiment

The pretrained `microsoft/layoutlmv3-base` model was evaluated using a receipt image and its OCR-derived words and bounding boxes.

The experiment successfully processed the document and generated contextual hidden-state representations.

### 10.2 Inference Results

| Metric | Result |
|---|---:|
| Model | microsoft/layoutlmv3-base |
| Device | CPU |
| OCR word count | 84 |
| Maximum text length | 256 |
| Hidden size | 768 |
| Transformer layers | 12 |
| Hidden-state shape | [1, 453, 768] |
| Model loading time | 203.27 seconds |
| Inference time | 15.72 seconds |
| Output mean | 0.037186 |
| Output standard deviation | 0.676015 |
| Numerical output valid | True |

### 10.3 Interpretation

The pretrained LayoutLMv3 backbone successfully processed the receipt input and generated contextual document representations.

However, the experiment did not include SROIE-specific fine-tuning or entity classification.

It should therefore be considered a document representation feasibility experiment rather than a measured entity extraction model.

## 11. Explainable AI Results

### 11.1 Coefficient Analysis

The trained SGD Logistic Regression model was analyzed to identify character-level and numerical features associated with its classification decisions.

The model contained:

- Five output classes.
- 30,000 character TF-IDF features.
- 11 numerical features.
- A coefficient matrix of shape 5 × 30,011.

### 11.2 Positive Character Features

Examples of the strongest positive character features included:

| Class | Example Character Features |
|---|---|
| Address | `, `, ` 4`, ` j`, `, 4` |
| Company | ` s`, `ar`, `uar`, ` st` |
| Date | `201`, `01`, `20`, `18` |
| Other | ` n`, ` no`, ` 0`, `gst ` |
| Total | `al `, `tal `, `ota`, `tal` |

These character n-grams contributed positively to the corresponding class decision scores.

### 11.3 Numerical Feature Analysis

The model also used numerical features such as character count, word count, digit ratio, uppercase ratio, text position and entity-related indicators.

The coefficient analysis showed that different numerical patterns contributed differently across the five classes.

Since numerical features were scaled using MaxAbsScaler, coefficient magnitudes should be interpreted in the scaled feature space.

### 11.4 Interpretation and Limitations

The coefficient analysis provides a global view of model behaviour.

Positive coefficients increase the associated class decision score, while negative coefficients decrease it.

These relationships are not causal explanations and do not represent calibrated probabilities.

The analysis also does not provide a complete explanation for an individual receipt prediction.

## 12. Overall Research Findings

The experiments produced the following major findings:

1. Grayscale preprocessing with Tesseract PSM 6 achieved the lowest tested average WER of 39.71%.
2. OCR confidence showed a strong negative correlation with WER in the evaluated test set.
3. V8.1 improved Total exact-match accuracy by 11.36 percentage points compared with V3.
4. Date extraction achieved the highest final entity exact-match accuracy at 74.93%.
5. Company and Address extraction remain challenging because of candidate ambiguity, incomplete text and OCR-related errors.
6. The Character CNN achieved a slightly higher macro F1-score than the ML baseline on the weak-label validation task.
7. Neither candidate classifier performed best for every entity category.
8. LayoutLMv3 successfully generated pretrained document representations, but no entity classification was performed.
9. Coefficient analysis provided insight into the character and numerical features influencing ML class decision scores.

## 13. Limitations of the Experiments

The following limitations should be considered when interpreting the results:

- The evaluation was conducted using the SROIE receipt dataset.
- OCR errors affect downstream extraction quality.
- Company and Address exact-match performance remains relatively low.
- Some diagnostic error categories rely on similarity rather than definitive root-cause verification.
- ML and CNN candidate classifiers were trained using weak labels.
- The ML and CNN training sampling strategies differed.
- Weighted classification metrics were influenced by the majority Other class.
- LayoutLMv3 was not fine-tuned for SROIE entity extraction.
- The CNN and ML results represent candidate-level classification rather than end-to-end extraction.
- The final test results were used for evaluation and error analysis rather than iterative model tuning.

## 14. Conclusion

The experimental results demonstrate that combining OCR, computer vision and NLP-based extraction can provide a practical foundation for understanding scanned receipts.

The selected PSM 6 OCR configuration achieved an average WER of 39.71%. The V8.1 total extraction approach improved exact-match accuracy to 65.65%, compared with 54.29% for the V3 baseline.

The machine learning and deep learning experiments demonstrated the potential of candidate classification approaches, while the LayoutLMv3 experiment established the feasibility of generating contextual document representations.

The Explainable AI analysis provided additional insight into the behaviour of the ML classifier.

Overall, the experiments highlight both the potential and the limitations of automated receipt understanding and provide a foundation for future improvements in OCR accuracy, entity extraction and layout-aware document processing.