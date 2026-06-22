# Diabetes Risk Prediction Dashboard

## Overview
This project predicts diabetes risk using a Random Forest classification model and presents the results through an interactive Plotly HTML dashboard. It includes model training, evaluation, risk factor visualization, and browser-based dashboard output.

This is a strong portfolio project for healthcare Data Scientist, ML Analyst, and BI/Data Visualization roles.

## Business Problem
Population health teams need to understand which risk factors are associated with higher diabetes risk so they can prioritize preventive outreach, lifestyle programs, and chronic care management.

## Dataset Note
This repository uses **synthetic/demo health risk data generated inside the Python scripts**. The feature design is inspired by CDC BRFSS-style variables such as BMI, age, hypertension, activity level, smoking, and diet quality.

## Tech Stack
- Python: pandas, numpy, matplotlib
- Machine Learning: scikit-learn Random Forest
- Visualization: Plotly interactive dashboard
- Output: HTML dashboard that opens directly in a browser

## Repository Structure
```text
project3_disease_prediction/
├── diabetes_model.py         # Trains Random Forest model and saves evaluation chart
├── risk_dashboard.py         # Creates interactive Plotly dashboard
├── requirements.txt          # Project-specific Python dependencies
├── results/                  # Saved outputs after running scripts
└── README.md
```

## How to Run in VS Code
Open this folder in VS Code, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
mkdir -p results
```

Run model training:

```bash
python diabetes_model.py
mv -f diabetes_model.png results/
```

Run interactive dashboard generation:

```bash
python risk_dashboard.py
mv -f risk_dashboard.html results/
```

Open the dashboard in your browser on macOS:

```bash
open results/risk_dashboard.html
```

## Outputs
| Output | Description |
|---|---|
| `results/diabetes_model.png` | Model evaluation and feature analysis charts |
| `results/risk_dashboard.html` | Interactive diabetes risk dashboard |

## Sample Visuals
![Diabetes Model Evaluation](results/diabetes_model.png)

The interactive dashboard can be opened locally:

```bash
open results/risk_dashboard.html
```

## Dashboard Components
- Predicted diabetes risk by age and BMI group
- Key risk factor prevalence radar chart
- Interactive Plotly layout for browser-based analysis

## Key Skills Demonstrated
- Healthcare risk prediction
- Random Forest classification
- ROC-AUC and model evaluation
- Interactive dashboard development with Plotly
- Communication of risk factors to non-technical stakeholders

## How This Helps in a Data Scientist Role
This project demonstrates the full workflow from risk-factor feature design to predictive modeling and interactive visualization, which is directly relevant to healthcare analytics, population health, and chronic disease prevention work.
