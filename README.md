# SafeHire AI – Job Posting Fraud Risk Screening System

\<p align="center">   \<strong>An AI/ML-powered web application for screening online job postings for patterns associated with fraudulent advertisements.\</strong> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3-blue?logo=python](https://img.shields.io/badge/Python-3-blue?logo=python)" alt="Python">   \<img src="[https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask](https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask)" alt="Flask">   \<img src="[https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)" alt="Machine Learning">   \<img src="[https://img.shields.io/badge/Model-TF--IDF%20%2B%20Logistic%20Regression-green](https://img.shields.io/badge/Model-TF--IDF%20%2B%20Logistic%20Regression-green)" alt="Model"> \</p>

---

## About the Project

**SafeHire AI** is a web-based job-posting risk screening application developed to help job seekers identify potentially suspicious employment advertisements.

Online recruitment platforms make job searching easier, but fraudulent job postings can also appear alongside genuine opportunities. These advertisements may contain misleading descriptions, unrealistic offers, suspicious requirements, or unsafe application instructions.

SafeHire AI provides an initial automated screening mechanism using Natural Language Processing (NLP) and Machine Learning.

Users can submit job postings through three different input methods:

- Pasted job description
- Uploaded PDF document
- Job-posting URL

The application extracts and processes the job-posting content using a shared machine learning pipeline consisting of **TF-IDF Vectorization and Logistic Regression**. The model generates a score that is compared against a predefined threshold, and the result is displayed through an interactive web dashboard.

> **Disclaimer:** SafeHire AI is a decision-support and screening tool. It does not prove whether a job posting or employer is genuinely fraudulent or legitimate. The displayed score is a model output, not a verified probability of real-world fraud. Always verify employment opportunities through official sources before applying.

---

## Project Preview

Add actual screenshots of your application in this section.

| Text Input     | PDF Input      | URL Input      |
| -------------- | -------------- | -------------- |
| Add screenshot | Add screenshot | Add screenshot |

**Dashboard Result:** Add a screenshot showing the prediction result and model score.

---

## Key Features

- **Multiple Input Methods:** Analyse job postings using pasted text, PDF uploads, or job URLs.
- **Automated Text Extraction:** Extract job-posting content from uploaded PDF files and accessible webpages.
- **Webpage Cleaning:** Attempts to remove irrelevant webpage elements such as navigation bars, scripts, cookie banners, forms, and other boilerplate content.
- **NLP-Based Text Processing:** Converts extracted text into numerical features using TF-IDF.
- **Machine Learning Classification:** Uses a trained Logistic Regression model to generate a classification score.
- **Threshold-Based Classification:** Applies a 25% threshold to determine the displayed classification label.
- **Interactive Dashboard:** Displays the model type, score, result, input source, threshold status, and verification guidance.
- **Lightweight Architecture:** Runs locally without requiring a GPU or deep learning framework for final predictions.

---

## How SafeHire AI Works

\<pre>              USER INPUT                  |        +---------+---------+        |         |         |       TEXT      PDF       URL        |         |         |        |    PDF Extraction |        |         |    Webpage Retrieval        |         |         |        |         |    HTML Parsing        |         |         |        +---------+---------+                  |            TEXT CLEANING                  |           TF-IDF VECTORIZER                  |        LOGISTIC REGRESSION                  |             MODEL SCORE                  |        THRESHOLD COMPARISON               0.25                  |         +--------+--------+         |                 |       < 0.25             >= 0.25         |                 |    LOWER MODEL-       POTENTIALLY    INDICATED RISK     FRAUDULENT         |                 |         +--------+--------+                  |           RESULT DASHBOARD \</pre>

### Step-by-Step Workflow

**1. User Input**

The user submits a job posting through text, PDF, or URL.

**2. Text Extraction**

- Text input is used directly.
- PDF input is processed to extract its textual content.
- URL input is retrieved, and webpage content is parsed to extract relevant text.

**3. Text Cleaning**

The extracted content undergoes light cleaning. Important information such as numbers and punctuation is preserved because salary details, contact information, and application instructions may contain useful signals.

**4. TF-IDF Vectorization**

The cleaned text is transformed into numerical feature vectors using the trained TF-IDF vectorizer.

**5. Logistic Regression Classification**

The transformed features are passed to the trained Logistic Regression classifier, which produces a model score.

**6. Threshold Comparison**

The score is compared with the deployed threshold of 0.25.

- Score below 0.25: **Lower model-indicated risk**
- Score equal to or above 0.25: **Potentially fraudulent**

**7. Dashboard Output**

The result is displayed through the web dashboard along with the model score and verification guidance.

---

## Machine Learning Methodology

The final SafeHire AI prediction pipeline uses:

**TF-IDF + Logistic Regression**

### 1. TF-IDF Vectorization

Term Frequency-Inverse Document Frequency (TF-IDF) is used to convert unstructured job-posting text into numerical features.

It represents the importance of terms within a document relative to the collection of documents.

The trained vectorizer is reused during application predictions.

### 2. Logistic Regression

Logistic Regression is used as the final binary classification algorithm.

Final model configuration:

| Parameter          | Value               |
| ------------------ | ------------------- |
| Algorithm          | Logistic Regression |
| C                  | 30                  |
| Class Weight       | balanced            |
| Feature Extraction | TF-IDF              |

The `class_weight="balanced"` setting helps address the class imbalance in the training dataset.

### 3. Threshold Selection

The classification threshold was selected using validation data.

| Threshold Information         |              Value |
| ----------------------------- | -----------------: |
| Validation-selected threshold | 0.2525763890468778 |
| Final deployed threshold      |               0.25 |

The deployed threshold is a project-specific classification rule, not a universal fraud detection standard.

### 4. Model Artifacts

The application loads three saved model artifacts:

| File                     | Purpose                                |
| ------------------------ | -------------------------------------- |
| `safehire_tfidf.pkl`     | Saved TF-IDF vectorizer                |
| `safehire_lr.pkl`        | Trained Logistic Regression classifier |
| `safehire_threshold.pkl` | Saved classification threshold         |

Joblib is used for saving and loading these artifacts.

---

## Dataset

The model was trained using a labelled fake job-posting dataset.

| Dataset Detail     | Information  |
| ------------------ | ------------ |
| Total postings     | 17,880       |
| Total columns      | 18           |
| Target column      | `fraudulent` |
| Class 0            | Legitimate   |
| Class 1            | Fraudulent   |
| Class distribution | Imbalanced   |

Fraudulent job postings represent a minority class in the dataset.

### Data Preparation and Leakage Prevention

A leakage-aware evaluation workflow was followed:

1. Duplicate and overlapping postings were handled before data splitting.
2. The dataset was divided into training, validation, and test sets.
3. The TF-IDF vectorizer was fitted only on training data.
4. Validation data was used for threshold selection.
5. The test set was kept unseen until final evaluation.

This approach helps provide a more reliable estimate of model performance.

---

## Model Performance

The final model was evaluated on an unseen test set containing **2,410 job postings**, including **107 fraudulent postings**.

### Evaluation Metrics

| Metric          |    Score |
| --------------- | -------: |
| ROC-AUC         | 0.964845 |
| PR-AUC          | 0.867664 |
| Fraud Precision |    0.754 |
| Fraud Recall    |    0.832 |
| Fraud F1-Score  |    0.791 |

### Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Legitimate | Fraudulent |
| ------------------ | ---------: | ---------: |
| Actual Legitimate  |       2274 |         29 |
| Actual Fraudulent  |         18 |         89 |

### Interpretation

- **True Negatives:** 2274
- **False Positives:** 29
- **False Negatives:** 18
- **True Positives:** 89

Since fraudulent postings are a minority class, precision, recall, F1-score, and PR-AUC are important evaluation measures.

ROC-AUC measures the model's ability to rank examples across classification thresholds. A ROC-AUC of 0.964845 should not be interpreted as 96% accuracy.

---

## Technology Stack

| Category             | Technology                      | Purpose                                |
| -------------------- | ------------------------------- | -------------------------------------- |
| Programming Language | Python                          | Backend and ML development             |
| Backend Framework    | Flask                           | Web application and request handling   |
| Machine Learning     | scikit-learn                    | Model implementation                   |
| Feature Extraction   | TF-IDF                          | Text representation                    |
| Classification       | Logistic Regression             | Job-posting classification             |
| Data Processing      | Pandas                          | Data handling                          |
| Numerical Processing | NumPy                           | Numerical operations                   |
| Model Serialization  | Joblib                          | Saving and loading model artifacts     |
| Frontend             | HTML                            | Page structure                         |
| Styling              | CSS                             | User interface design                  |
| Interactivity        | JavaScript                      | Dashboard interactions                 |
| PDF Processing       | Python PDF extraction library   | Extracting PDF text                    |
| URL Processing       | HTTP and HTML-parsing libraries | Retrieving and parsing webpage content |

**Important compatibility requirement:** The saved machine learning artifacts were created using scikit-learn 1.6.1. Use this version when loading the saved models.

---

## Project Structure

The main confirmed project files are:

```text
SafeHire-AI/
│
├── app.py
│
├── safehire_tfidf.pkl
├── safehire_lr.pkl
├── safehire_threshold.pkl
│
├── templates/
│   └── HTML templates
│
├── static/
│   └── CSS and JavaScript files
│
├── requirements.txt
│
└── README.md
```

The `templates` and `static` folders represent the application's frontend resources. Their exact contents depend on the repository structure.

---

## Installation and Setup

### Prerequisites

- Python 3 (use a version compatible with the project dependencies)
- pip
- Git
- Virtual environment support

### 1. Clone the Repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
```

### 2. Navigate to the Project Directory

```bash
cd SafeHire-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

Ensure that the installed scikit-learn version is 1.6.1.

```bash
pip install scikit-learn==1.6.1
```

### 6. Run the Application

```bash
python app.py
```

Open the following address in your browser:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

Keep the terminal running while using the application.

---

## How to Use

**Step 1:** Open the SafeHire AI dashboard.

**Step 2:** Select an input method.

- Text: Paste the complete job description.
- PDF: Upload a PDF containing a job advertisement. The PDF must contain extractable text; scanned image-only PDFs may not work.
- URL: Enter the link to an accessible job-posting webpage.

**Step 3:** Submit the job posting for analysis.

**Step 4:** The application extracts and processes the text.

**Step 5:** The trained model generates a score and compares it against the 25% threshold.

**Step 6:** View the classification result and verification guidance on the dashboard.

---

## Project Development

The project initially explored an LSTM-based deep learning approach using TensorFlow/Keras.

During development, the model approach was evaluated using a more leakage-aware validation workflow. TF-IDF with Logistic Regression was selected as the final approach because it provided a better balance of precision and recall for the fraudulent class on the evaluated dataset, while also being lightweight to run.

The final application uses the TF-IDF and Logistic Regression pipeline.

---

## Limitations

- The system cannot guarantee whether a job posting is fraudulent or genuine.
- Prediction quality depends on the training dataset and its representation of real-world job postings.
- The model was trained using one labelled dataset, which may not represent every job board, region, or time period.
- Evaluation metrics are based on a single test split containing 107 fraudulent postings.
- PDF and URL inputs were not evaluated on separately labelled datasets.
- PDF extraction quality depends on whether the document contains extractable text.
- Dynamically generated webpages may not provide easily extractable content.
- The model analyses textual content and does not verify employers against external sources.
- The system does not use structured signals such as company logos or independently verified company locations.

---

## Future Scope

The following improvements may be considered in future versions:

- Training with larger and more diverse datasets.
- Exploring transformer-based NLP models.
- Adding Explainable AI to show why a posting was flagged.
- Improving extraction from dynamically generated webpages.
- Supporting multilingual job-posting analysis.
- Integrating external job-verification sources.
- Implementing continuous model retraining with newly identified fraudulent patterns.

These are proposed future enhancements and are not part of the current implementation.

---



## Disclaimer

SafeHire AI is an educational project and a decision-support screening tool. Its output should not be treated as proof that an employer or job posting is fraudulent or genuine.

Users should independently verify job opportunities through official company websites and trusted recruitment sources before sharing personal information or applying.

---

