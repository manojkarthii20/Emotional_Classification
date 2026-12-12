# Text-Based Sentiment Analysis and Emotion Detection

## 1. Project summary

This project analyzes user-provided text and produces two outputs:

1. **Sentiment**: Positive, Negative, or Neutral.
2. **Emotion**: One of six classes from the training dataset: `anger`, `fear`, `joy`, `love`, `sad`, and `suprise`.

The implementation combines:
- A supervised machine-learning model for emotion classification.
- VADER, a lexicon/rule-based sentiment analyzer.
- NLTK Opinion Lexicon, a positive/negative word-list sentiment method.

> Scope note: the notebooks demonstrate notebook-based training and inference. They do not currently implement a web API, database, authentication, monitoring, or production deployment.

## 2. Repository contents

The supplied notebooks have these roles:

| File | Role |
|---|---|
| `Emotional(Project).ipynb` | Dataset exploration, cleaning, training, evaluation, and model export |
| `vader_project.ipynb` | Loads the saved model, predicts emotion, and calculates sentiment with VADER |
| `opinion_projectipynb.ipynb` | Loads the saved model, predicts emotion, and calculates sentiment using NLTK Opinion Lexicon |

Expected additional files:
- `combined_emotion.csv` — training dataset used by the training notebook.
- `emotional_xgb_classification.pkl` — trained model bundle exported by the training notebook.
- `requirements.txt` — Python dependencies.

## 3. Dataset

The training notebook loads `combined_emotion.csv`.

The recorded initial dataset contains:
- 422,746 rows
- 2 columns: `sentence` and `emotion`
- Both columns are object/string data
- No missing values were reported in the displayed initial null check

The six recorded emotion counts are:

| Emotion label | Count |
|---|---:|
| joy | 129,364 |
| sad | 116,044 |
| anger | 52,327 |
| fear | 39,584 |
| love | 24,378 |
| suprise | 9,830 |

The label `suprise` is the spelling present in the notebook output. If the source dataset intended `surprise`, standardize it consistently before training and inference.

## 4. Training workflow

### 4.1 Load and inspect data

The notebook uses Pandas to read the CSV and inspect it with `head()`, `describe()`, `info()`, `shape`, and `isnull().sum()`.

### 4.2 Clean text

The `clean_text` function:
- converts text to lowercase;
- removes URLs;
- removes characters outside the English letters and whitespace;
- collapses repeated whitespace and trims leading/trailing spaces.

This preprocessing is applied to the `sentence` column. Note that punctuation, digits, and non-English characters are removed by this function, which may discard useful meaning in some use cases.

### 4.3 Remove problematic records

The notebook:
- removes rows missing `sentence` or `emotion`;
- converts sentence values to strings;
- removes empty cleaned sentences;
- identifies sentences associated with more than one distinct emotion;
- removes those conflicting sentences;
- removes duplicate sentences, keeping the first occurrence.

The notebook output reports 22,295 conflicting sentence strings before their removal. The initial dataset's duplicate count after conflict removal was reported as zero before the explicit deduplication step.

### 4.4 Encode target labels

`LabelEncoder` converts emotion labels into integer classes. The fitted encoder is saved alongside the model so predictions can be converted back to readable labels.

### 4.5 Split data

The notebook uses an 80/20 train/test split with `random_state=42` and `stratify=y`.

### 4.6 Convert text to numeric features

`CountVectorizer` creates a bag-of-words representation. It learns a vocabulary from training text and represents each sentence by word-count features.

### 4.7 Train classifier

The notebook builds a Scikit-learn `Pipeline` containing:
1. `CountVectorizer`
2. `XGBClassifier`

Recorded XGBoost configuration:
- `objective='multi:softmax'`
- `num_class=len(le.classes_)`
- `eval_metric='mlogloss'`
- `max_depth=6`
- `learning_rate=0.1`
- `n_estimators=100`
- `random_state=42`
- `n_jobs=-1`

The pipeline is fitted on the training split and evaluated on the held-out test split.

## 5. Recorded evaluation results

The training notebook output reports:

| Metric | Recorded value |
|---|---:|
| Accuracy | 0.928942 |
| Weighted precision | 0.931619 |
| Weighted recall | 0.928943 |
| Weighted F1-score | 0.929011 |

Per-class report:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| anger | 0.95 | 0.89 | 0.92 | 10,465 |
| fear | 0.94 | 0.92 | 0.93 | 7,917 |
| joy | 0.89 | 0.96 | 0.93 | 25,873 |
| love | 0.89 | 0.97 | 0.93 | 4,876 |
| sad | 0.97 | 0.90 | 0.94 | 23,209 |
| suprise | 0.87 | 0.97 | 0.92 | 1,966 |

These are the saved notebook outputs; they have not been independently rerun as part of this README.

## 6. Alternative emotion model: Random Forest with TF-IDF

The additional notebook `Emotional(Project_2).ipynb` trains a second emotion-classification model using a different text representation and classifier. It uses the same `combined_emotion.csv` dataset and the same six emotion labels.

### 6.1 Data inspection and cleaning

The notebook inspects the dataset using `head()`, `info()`, `describe(include='all')`, `shape`, and `isnull().sum()`. It then:
- removes rows missing `sentence` or `emotion`;
- converts sentence values to strings;
- lowercases text;
- removes URLs;
- removes characters other than lowercase English letters, whitespace, and apostrophes;
- collapses repeated whitespace;
- removes empty cleaned sentences;
- identifies sentences associated with multiple emotion labels and removes those conflicting sentence groups;
- removes duplicate sentences, keeping the first occurrence.

The notebook reports 22,295 conflicting sentence strings. After removing conflicting groups, it reports 5,926 duplicate sentence rows before the explicit duplicate-removal step.

### 6.2 Label encoding and train-test split

`LabelEncoder` converts the six emotion labels into numeric class IDs. The notebook uses an 80/20 train-test split with `random_state=42` and `stratify=y`.

### 6.3 TF-IDF feature extraction

Instead of CountVectorizer, this notebook uses `TfidfVectorizer` inside a Scikit-learn `Pipeline`.

Recorded vectorizer settings:
- `stop_words=None`
- `ngram_range=(1, 2)` — unigrams and bigrams
- `max_features=50000`
- `sublinear_tf=True`
- `min_df=2`
- `max_df=0.5`

TF-IDF gives greater weight to terms that are informative in a document and less weight to terms that occur very commonly across documents. With `ngram_range=(1, 2)`, it can represent both individual words and two-word phrases.

### 6.4 Random Forest classifier

The TF-IDF vectorizer is followed by a `RandomForestClassifier` in the same pipeline.

Recorded settings:
- `n_estimators=200`
- `random_state=42`
- `min_samples_split=5`
- `max_depth=30`
- `min_samples_leaf=2`
- `max_features='sqrt'`
- `n_jobs=-1`
- `class_weight='balanced'`

Random Forest trains multiple decision trees on sampled data/features and combines their predictions. `class_weight='balanced'` adjusts class weights inversely according to class frequencies to help account for the imbalanced emotion distribution.

### 6.5 Recorded evaluation results

The notebook reports the following held-out test results:

| Metric | Recorded value |
|---|---:|
| Accuracy | 0.928350 |
| Weighted precision | 0.93 |
| Weighted recall | 0.93 |
| Weighted F1-score | 0.93 |

Per-class report:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| anger | 0.93 | 0.90 | 0.92 | 10,465 |
| fear | 0.92 | 0.94 | 0.93 | 7,917 |
| joy | 0.92 | 0.95 | 0.93 | 25,873 |
| love | 0.84 | 0.98 | 0.91 | 4,876 |
| sad | 0.97 | 0.90 | 0.94 | 23,209 |
| suprise | 0.84 | 0.99 | 0.91 | 1,966 |

The notebook also generates a confusion matrix and plots the top 30 terms by summed TF-IDF values. The TF-IDF plot is a vocabulary-level visualization; it is not a feature-importance explanation from the Random Forest model.

### 6.6 Model export

The notebook saves a dictionary containing:
- `pipeline`: the fitted TF-IDF + Random Forest pipeline;
- `label_encoder`: the fitted label encoder.

It exports this bundle as `emotional_RF_classification.pkl`.

This bundle has the same two-key structure (`pipeline` and `label_encoder`) expected by the two inference notebooks. Use the XGBoost artifact or Random Forest artifact consistently, and record which model produced each result.

### 6.7 Comparison of the two emotion models

| Aspect | XGBoost notebook | Random Forest notebook |
|---|---|---|
| Notebook | `Emotional(Project).ipynb` | `Emotional(Project_2).ipynb` |
| Text features | CountVectorizer | TfidfVectorizer |
| Classifier | XGBClassifier | RandomForestClassifier |
| Estimators | 100 boosting rounds | 200 trees |
| Feature settings | CountVectorizer defaults | Unigrams + bigrams, up to 50,000 features |
| Class balancing | No explicit `class_weight` configured | `class_weight='balanced'` |
| Recorded accuracy | 92.8942% | 92.8350% |
| Exported artifact | `emotional_xgb_classification.pkl` | `emotional_RF_classification.pkl` |

The recorded accuracies are close, but they do not establish that one model is definitively better. Compare models on the same held-out split and evaluation protocol, and consider per-class recall, inference time, model size, and validation results before selecting one.

## 7. Sentiment methods

### 6.1 VADER notebook

`vader_project.ipynb` loads the saved model bundle and uses NLTK's `SentimentIntensityAnalyzer`.

VADER returns four values:
- `neg`: negative proportion
- `neu`: neutral proportion
- `pos`: positive proportion
- `compound`: normalized overall sentiment score

The notebook applies these thresholds:
- compound >= 0.05: Positive
- compound <= -0.05: Negative
- otherwise: Neutral

It separately cleans the input text and passes it to the saved emotion-classification pipeline.

### 6.2 Opinion Lexicon notebook

`opinion_projectipynb.ipynb` uses NLTK's `opinion_lexicon` and `word_tokenize`.

It counts words found in the positive and negative word lists:
- `score = positive_score - negative_score`
- score > 0: Positive
- score < 0: Negative
- score == 0: Neutral

It also passes cleaned text to the saved emotion model.

Important: this notebook prints the label `VADER Scores` for the integer Opinion Lexicon score. That label is inaccurate. Rename it to `Opinion Lexicon Score` to describe the calculation correctly.

## 8. Inference workflow

The inference notebooks follow this general process:

1. Load a model bundle using `joblib.load`.
2. Extract `pipeline` and `label_encoder`.
3. Accept a text string from the user.
4. Calculate sentiment using either VADER or Opinion Lexicon.
5. Clean the text using the notebook's cleaning function.
6. Predict the encoded emotion using `model.predict([cleaned_text])`.
7. Decode the predicted class using `le.inverse_transform`.
8. Display the input, sentiment result, and emotion result.

## 9. Setup

Recommended: create a clean virtual environment using a Python version compatible with the selected package versions.

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### NLTK resources

Run once in the environment where the project executes:

```python
import nltk

nltk.download("vader_lexicon")
nltk.download("opinion_lexicon")
nltk.download("punkt")
nltk.download("punkt_tab")
```

The VADER notebook needs `vader_lexicon`. The Opinion Lexicon notebook needs `opinion_lexicon`, `punkt`, and `punkt_tab`.

## 10. Running the notebooks

1. Put `combined_emotion.csv` in the expected location or update the CSV path in `Emotional(Project).ipynb`.
2. Run the training notebook from top to bottom.
3. Confirm that `emotional_xgb_classification.pkl` is created.
4. Make the saved `.pkl` file available to the inference notebook.
5. Run either inference notebook and enter a sample sentence.

The current notebooks use Google Colab's `files.upload()` to upload the model and `files.download()` to download the exported artifact. For local Jupyter or a packaged application, replace these Colab-specific calls with ordinary filesystem paths.

## 11. Dependencies

See `requirements.txt`. The project uses:
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- NLTK
- Joblib
- WordCloud

Python standard-library modules such as `re` and `string` do not belong in `requirements.txt`.

## 12. Important engineering checks before presenting this as production-ready

1. **Model artifact selection:** the XGBoost notebook exports `emotional_xgb_classification.pkl`, while `Emotional(Project_2).ipynb` exports `emotional_RF_classification.pkl`. Both are dictionaries containing `pipeline` and `label_encoder`, matching the inference notebooks' expected structure. Choose the artifact corresponding to the model you intend to evaluate and document that choice.
2. **Consistent preprocessing:** training and inference should use exactly the same text-cleaning logic. Consider moving preprocessing into a reusable function or custom transformer included in the saved pipeline.
3. **Label spelling:** normalize `suprise` to `surprise` if that is the intended class name, and retrain after changing labels.
4. **Evaluation:** accuracy alone is insufficient for imbalanced classes. Retain per-class precision, recall, F1, a confusion matrix, and preferably cross-validation or a separate validation set.
5. **Data leakage and duplicates:** split strategy should account for repeated or near-duplicate text. Consider splitting by source/group where applicable and checking that semantically duplicate examples do not cross the train/test boundary.
6. **Reproducibility:** record the Python and package versions used for the successful training run. A version-range requirements file is convenient, but an exact lock file is better for reproducing a release.
7. **Model persistence security:** only load trusted `.pkl` files. Pickle/joblib artifacts can execute code when loaded.
8. **Input validation:** handle empty input, non-string input, and text that becomes empty after cleaning.
9. **Robust NLP:** the current cleaner keeps only English letters and spaces. Evaluate handling of emojis, negation, contractions, multilingual text, and punctuation before using real-world customer text.
10. **Deployment:** a production service would still need an API or UI, logging, error handling, tests, model/version tracking, monitoring, and privacy controls.

## 13. Suggested repository layout

```text
sentiment-emotion-detection/
├── notebooks/
│   ├── Emotional(Project).ipynb
│   ├── Emotional(Project_2).ipynb
│   ├── vader_project.ipynb
│   └── opinion_projectipynb.ipynb
├── data/
│   └── combined_emotion.csv
├── models/
│   ├── emotional_xgb_classification.pkl
│   └── emotional_RF_classification.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

Do not commit private or licensed datasets or large model artifacts unless you have permission and a reason to distribute them. Consider Git LFS or a model registry for large model files.

## 14. Short interview explanation

"I developed a text-based sentiment analysis and emotion detection system using NLP and machine learning. I trained two alternative multi-class emotion classifiers on a sentence-emotion dataset: an XGBoost model using CountVectorizer features and a Random Forest model using TF-IDF unigram/bigram features. During preprocessing, I handled missing values, normalized text, removed conflicting labels and duplicate sentences. I evaluated both models using accuracy, precision, recall, F1-score, and a confusion matrix; their recorded test accuracies were approximately 92.89% and 92.84%, respectively. I also implemented two lexicon-based sentiment approaches using VADER and NLTK Opinion Lexicon. The final inference workflow returns both sentiment and emotion predictions for user-entered text."

## 15. Current project limitations

The notebooks show a working experimental workflow, but they do not by themselves demonstrate:
- a deployed web application or REST API;
- real-time streaming or batch processing at scale;
- automated tests or CI/CD;
- model monitoring or drift detection;
- explainability analysis;
- security, authentication, or production data governance.

These are possible future improvements, not features currently evidenced by the notebooks.
