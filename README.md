# DVC-Based Machine Learning Pipeline Lab

## Project Overview
This project demonstrates how DVC can be used to manage a simple machine learning workflow, including dataset preparation, model training, and evaluation. By tracking data artifacts, hyperparameters, and evaluation metrics, this lab highlights reproducibility in a data science pipeline.

## Objective
The purpose of this lab is to build a reproducible data science pipeline using DVC and Git.

## My Modifications from the Original Lab
This version was customized from the original DVC lab to effectively showcase real-world ML tracking:
- Replaced the original simple text-file tracking example with a real tabular machine learning dataset (the Wine dataset from scikit-learn).
- Added a full DVC pipeline with multiple stages (`prepare`, `train`, `evaluate`).
- Added parameterized model training using `params.yaml`.
- Added evaluation metrics tracking in JSON format (`metrics/metrics.json`).
- Removed dependency on private cloud credentials to ensure seamless local reproducibility.
- Rewrote the project documentation with clear rerun instructions.

## Tools and Technologies
- Python
- DVC
- Git
- pandas
- scikit-learn
- joblib
- YAML

## Project Structure
```text
.
├── .dvc/               # DVC configuration and cache directory
├── data/               # Data directory containing raw and processed datasets
├── metrics/            # Output folder for evaluation metrics
│   └── metrics.json    # JSON file storing accuracy, precision, etc.
├── models/             # Output folder for the trained ML model
│   └── model.pkl       # Serialized scikit-learn model
├── src/                # Python scripts for pipeline stages
│   ├── prepare_data.py # Data ingestion and train/test splitting
│   ├── train.py        # Model training using parameters
│   └── evaluate.py     # Model evaluation script
├── .gitignore          # Git ignore specifications
├── dvc.yaml            # DVC pipeline definition (stages, deps, outs, metrics)
├── params.yaml         # Configurable parameters for the ML pipeline
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## Workflow
1. **Data Preparation**: The `prepare` stage downloads the Wine dataset, saves it as raw data, and splits it into training and testing sets.
2. **Model Training**: The `train` stage accepts parameters from `params.yaml`, trains a Random Forest Classifier on the training data, and serializes the model.
3. **Model Evaluation**: The `evaluate` stage loads the trained model and test data, computes standard classification metrics, and saves the results to `metrics/metrics.json`.

## How to Run This Project
To clone and reproduce this pipeline, execute the following commands in your terminal:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
git init
dvc init
dvc repro
```