# 💳 Credit Risk Analyzer

### Machine Learning-Powered Loan Default Prediction

Credit Risk Analyzer is an educational machine learning web application that estimates the probability of loan default from an applicant's financial details and credit history. It combines a Scikit-learn preprocessing and classification pipeline with an interactive Streamlit interface.

> **Disclaimer:** This is an experimental project. Its output is not a lending decision, financial advice, or a guarantee of future borrower behaviour.

## Features

- Interactive form for applicant and loan information
- Estimated loan-default probability
- Lower-risk / higher-risk prediction display
- Model performance dashboard
- Accuracy, precision, recall, F1-score and ROC-AUC metrics
- Confusion matrix, ROC curve and classification report

## Tech Stack

- **Python** — application and model development
- **Pandas / NumPy** — data handling
- **Scikit-learn** — preprocessing and machine learning
- **Joblib** — saving and loading the trained pipeline
- **Streamlit** — interactive web application
- **Jupyter Notebook** — experimentation and model training

## Machine Learning

The saved model is a Scikit-learn `Pipeline` using Logistic Regression. The preprocessing pipeline handles numerical and categorical inputs, including missing-value imputation, numerical scaling and one-hot encoding.

### Input features

The application uses applicant and loan attributes such as:

- Applicant age
- Annual income
- Home ownership
- Employment length
- Loan intent
- Loan grade
- Loan amount
- Interest rate
- Loan percentage of income
- Previous default history
- Credit history length

## Model Evaluation

The following results were reported for a held-out test set of **6,305 records**:

| Metric | Score |
|---|---:|
| Accuracy | 81.93% |
| Precision (default class) | 55.80% |
| Recall (default class) | 78.71% |
| F1-score (default class) | 65.31% |
| ROC-AUC | 87.51% |

### Confusion matrix

| | Predicted: No default | Predicted: Default |
|---|---:|---:|
| Actual: No default | 4,094 | 849 |
| Actual: Default | 290 | 1,072 |

These metrics describe performance on the reported test split; they do not establish that the model is suitable for real lending decisions.

## Project Structure

```text
credit-risk-analyzer/
├── app.py
├── base.ipynb
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   ├── credit_card_model.pkl
│   └── evaluation_results.pkl
└── screenshots/
    ├── home.png
    ├── prediction.png
    └── dashboard.png
```

The structure above is a suggested repository layout. Include only files that exist in your project and that you are permitted to publish. If your app loads model files from `models/`, preserve those paths.

## Run Locally

### 1. Clone the repository

Replace `YOUR_GITHUB_USERNAME` with your GitHub username:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/credit-risk-analyzer.git
cd credit-risk-analyzer
```

### 2. (Recommended) Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the Streamlit app

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

## Screenshots

Add your own application screenshots to the `screenshots/` folder, then uncomment and update these examples:

<!--
![Application](screenshots/home.png)
![Prediction result](screenshots/prediction.png)
![Model dashboard](screenshots/dashboard.png)
-->

## Dataset

Add the original dataset name, source URL and licence/usage terms here before publishing. Do not upload the CSV unless you have checked that its licence permits redistribution. If redistribution is not permitted, document how to obtain it instead.

## Limitations and Future Work

- Evaluate probability calibration and threshold selection more carefully.
- Add explainability (for example, SHAP) and clearly communicate its limitations.
- Test robustness across relevant applicant groups and check for bias.
- Add automated tests and reproducible training instructions.
- Deploy the app after reviewing privacy, security and model limitations.

## Author

Puraskrit Dixit

GitHub: https://github.com/puraskritdixit-netizen/

---

If you find this educational project useful, feel free to star the repository.
