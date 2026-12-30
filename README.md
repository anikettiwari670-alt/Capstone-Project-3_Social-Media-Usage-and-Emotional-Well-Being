# Social Media Usage and Emotional Well-Being

A multiclass machine-learning project that explores whether demographic information and social-media usage patterns can be used to predict a user's **reported dominant emotional state**. The project includes a model-training notebook, saved preprocessing/model artifacts, and a Streamlit application for interactive predictions.

> **Important:** This is an educational machine-learning demonstration. It does not assess mental health, diagnose emotional or psychiatric conditions, or establish that social-media use causes a particular emotional state. Do not use its predictions for clinical, employment, educational, or other consequential decisions.

## Project Overview

The task is a supervised multiclass classification problem. The target variable, `Dominant_Emotion`, contains six labels:

- Happiness
- Sadness
- Anger
- Anxiety
- Boredom
- Neutral

The model learns patterns in the dataset; it does not directly observe a person's emotions.

## Dataset

The training notebook expects three CSV files in the project working directory:

- `train.csv`
- `val.csv`
- `test.csv`

These files are **not currently included in the GitHub repository**. Add the dataset source, licence/attribution, and instructions for obtaining or preparing these splits before attempting to reproduce model training.

### Features

| Feature | Type | Description |
|---|---|---|
| `Age` | Numeric | User age |
| `Gender` | Categorical | Gender category |
| `Platform` | Categorical | Social-media platform |
| `Daily_Usage_Time (minutes)` | Numeric | Daily social-media usage duration |
| `Posts_Per_Day` | Numeric | Number of posts per day |
| `Likes_Received_Per_Day` | Numeric | Likes received per day |
| `Comments_Received_Per_Day` | Numeric | Comments received per day |
| `Messages_Sent_Per_Day` | Numeric | Messages sent per day |

**Target:** `Dominant_Emotion` — the emotion category recorded in the dataset.

## Machine-Learning Workflow

The notebook `Capstone_Project_3_Social_Media_Usage_and_Emotional_Well_Being.ipynb` contains a reusable training pipeline:

1. Load the training, validation, and test CSV files.
2. Clean the data by removing identifier/unnamed columns, empty rows, invalid target labels, unsupported categories, and rows with missing or invalid numeric values.
3. Restrict age to 10–100 and daily usage time to 0–1,440 minutes.
4. One-hot encode `Gender` and `Platform`.
5. Fit a `StandardScaler` on the training split and transform validation/test data.
6. Train and compare seven classification algorithms.
7. Select the model using validation macro F1-score.
8. Refit the selected model and scaler using the combined training and validation data.
9. Evaluate the final model on the held-out test set.
10. Save the model, scaler, feature-column order, and a metadata JSON file.

### Models compared

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Support Vector Machine (RBF kernel)
- K-Nearest Neighbors
- Gaussian Naive Bayes

### Evaluation

The notebook calculates:

- Accuracy
- Macro-averaged F1-score
- Per-class precision, recall, and F1-score through a classification report

Macro F1 is used for model selection so each emotion class contributes equally to the selection metric. The notebook prints validation and test results when run. No performance figures are stated here because the repository does not currently contain the dataset splits or a saved `model_metadata.json` with reproducible evaluation results.

## Streamlit Application

The user interface is implemented in `app.py`. It accepts:

- Age
- Gender
- Social-media platform
- Daily usage time in minutes
- Posts per day
- Likes received per day
- Comments received per day
- Messages sent per day

After the user selects **Predict Emotional State**, the application:

1. Builds a one-row input DataFrame.
2. One-hot encodes the categorical inputs.
3. Aligns the input columns with the saved training feature schema.
4. Applies the saved scaler.
5. Generates a predicted emotion label.
6. Displays class probabilities when the model supports `predict_proba`.

The app loads three serialized artifacts:

- `best_model.joblib`
- `scaler.joblib`
- `model_columns.joblib`

All three must be generated from the same training run.

## Repository Structure

```text
Capstone-Project-3_Social-Media-Usage-and-Emotional-Well-Being/
├── Capstone_Project_3_Social_Media_Usage_and_Emotional_Well_Being.ipynb
├── app.py
├── best_model.joblib
├── scaler.joblib
├── model_columns.joblib
├── requirements.txt
└── README.md
```

| File | Description |
|---|---|
| `Capstone_Project_3_Social_Media_Usage_and_Emotional_Well_Being.ipynb` | Data cleaning, feature engineering, model comparison, evaluation, and artifact generation |
| `app.py` | Streamlit prediction interface |
| `best_model.joblib` | Trained classification model |
| `scaler.joblib` | Fitted feature scaler |
| `model_columns.joblib` | Expected feature names and order |
| `requirements.txt` | Application dependencies |
| `README.md` | Project documentation |

The notebook also writes `model_metadata.json` after training, but that file is not currently present in the repository.

## Run the Streamlit App Locally

### 1. Clone the repository

```bash
git clone https://github.com/anikettiwari670-alt/Capstone-Project-3_Social-Media-Usage-and-Emotional-Well-Being.git
cd Capstone-Project-3_Social-Media-Usage-and-Emotional-Well-Being
```

### 2. Create and activate a virtual environment

**Windows**
```bash
python -m venv .venv
.venv\\Scripts\\activate
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the app

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, typically `http://localhost:8501`.

## Reproduce Model Training

To run the notebook's training pipeline:

1. Obtain the dataset and create the three expected files: `train.csv`, `val.csv`, and `test.csv`.
2. Ensure each CSV contains the eight input features and the target column `Dominant_Emotion`.
3. Install the notebook dependencies (the current `requirements.txt` covers the app but does not list every library imported by the notebook).
4. Run all notebook cells from the repository root.

The notebook creates/overwrites `best_model.joblib`, `scaler.joblib`, `model_columns.joblib`, and `model_metadata.json`.

## Dependencies

The current `requirements.txt` includes:

- Streamlit
- Pandas
- NumPy
- scikit-learn
- Joblib
- Plotly

The committed notebook imports the libraries above that it uses, and its workflow is based on scikit-learn estimators. Use the pinned versions in `requirements.txt` for the app environment; consider adding a separate, fully pinned development requirements file for reproducible notebook execution.

## Known Issues and Recommended Improvements

### 1. Training and app category mismatch

The notebook accepts `Male`, `Female`, and `Non-binary` for Gender, and these platforms: Instagram, Twitter, Facebook, LinkedIn, Whatsapp, Telegram, and Snapchat.

The current Streamlit app offers only Male/Female and lists YouTube and TikTok, which are not among the notebook's accepted training categories; it also omits Whatsapp and Telegram. Because the app reindexes one-hot encoded features to the model schema, unsupported app choices can silently become all-zero category encodings. **Align the app's dropdown options with the categories used to train the model before relying on its predictions.**

### 2. Missing training data and metadata

The repository does not include `train.csv`, `val.csv`, `test.csv`, or the generated `model_metadata.json`. Add dataset provenance and a safe, reproducible way to obtain the splits. Publish the selected model name and actual validation/test metrics from the metadata.

### 3. Feature and input validation

Add clear validation for numeric inputs and ensure app input ranges match the training data. Consider handling unseen categories explicitly instead of silently mapping them to all-zero encodings.

### 4. Interpretation and bias

The dataset's recorded labels may be subjective, incomplete, or influenced by sampling and demographic bias. Prediction probabilities are model scores, not calibrated measures of a person's emotional state. Evaluate per-class performance and potential subgroup disparities before making broader claims.

### 5. Serialized artifact security

Only load Joblib files from trusted sources. Keep the model, scaler, feature schema, and training metadata versioned together.

## Future Enhancements

- Align Streamlit input categories with the training data.
- Add dataset source, licence, and reproducible split-generation instructions.
- Commit or publish model metadata and evaluation reports.
- Add confusion matrix, per-class metrics, and subgroup evaluation.
- Add automated tests for preprocessing, feature alignment, and predictions.
- Use a scikit-learn Pipeline to bundle preprocessing and the estimator where appropriate.
- Document the limitations and intended educational use of the project.

---

*Capstone Project 3 — Social Media Usage and Emotional Well-Being.*
