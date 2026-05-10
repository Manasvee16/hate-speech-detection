# Hate Speech Detection

This repository contains a hate speech detection pipeline and Streamlit demo app. It trains a baseline model and a transformer model using a raw dataset, then saves results, metrics, and trained model artifacts.

## Prerequisites

- Python 3.10 or newer
- `git` (optional, for cloning the repository)
- Recommended: a virtual environment

## Install Dependencies

1. Open a terminal in the repository root:
   ```bash
   cd "c:/Users/manas/Desktop/project 2/hate speech detection"
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/Scripts/activate
   ```
   On Windows PowerShell:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Requirements

The main training pipeline expects a CSV dataset at:

- `data/raw/combined_hate_speech_dataset.csv`

The dataset should include at least these columns:

- `text` — the text content to classify
- `hate_label` — the label for hate speech (binary or common hate identifiers)

If this file is not present, the pipeline will attempt to create a demo dataset, but it is best to provide a real dataset with the correct schema.

## Run the Training Pipeline

Use the main project entry point to train models, evaluate performance, and save output:

```bash
python main.py
```

This script will:

- create `models/`, `results/`, and `logs/` directories
- load and preprocess the dataset
- train a baseline TF-IDF + Logistic Regression model
- train a transformer model using XLM-RoBERTa
- compare model performance
- save trained models and evaluation reports

## Run the Streamlit App

After training, launch the demo app:

```bash
streamlit run app/app.py
```

Then open the local URL shown in the terminal to interact with the hate speech detector.

## Output Locations

- `models/` — saved baseline and transformer model artifacts
- `results/` — evaluation reports and comparison summaries
- `logs/` — logs and diagnostics

## Notes

- If you want to use a custom dataset, ensure the file path and column names match the expected schema.
- The Streamlit app loads saved models from `models/transformer_model` and `models/baseline_model.pkl`.
- If saved models are missing, the app attempts to fall back to demo or prebuilt behavior, but training the pipeline first is recommended.

## Troubleshooting

- If `pip install -r requirements.txt` fails because `requirements.txt` is empty, install packages manually:
  ```bash
  pip install streamlit transformers torch scikit-learn pandas numpy matplotlib seaborn shap
  ```
- If the dataset schema does not match, update the CSV column names to `text` and `hate_label`.
