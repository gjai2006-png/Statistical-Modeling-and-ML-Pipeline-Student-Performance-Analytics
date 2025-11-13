Student Performance Modeling & ML Pipeline
A complete ML pipeline for analyzing and predicting academic performance for a 10,000-student dataset.

This project implements an end-to-end machine learning pipeline for exploratory analysis, cohort balancing, predictive modeling, and hyperparameter tuning of a large synthetic student dataset.

It was built using an OOP-based workflow and includes both notebook-driven exploration and modular Python scripts.

Project Overview
The goal of this project is to understand factors influencing student GPA and build models that can predict performance reliably.

The pipeline performs:

Data cleaning & preprocessing

Exploratory Data Analysis (EDA)

Stratified sampling and cohort balancing

Feature engineering

GPA distribution modeling

Polynomial regression (degrees 1 to 6)

KNN regression

L1/L2 regularization (Lasso & Ridge)

Hyperparameter sweeps

Visualization-driven insights

The project uses a combination of notebooks (for analysis) and Python modules (for reusable pipeline components).

Repository Structure
Student-Performance-ML-Pipeline/
│
├── notebooks/                      # Jupyter notebooks used for analysis
│   ├── 1_preprocessing_and_eda.ipynb
│   ├── 2_stratified_sampling_and_splits.ipynb
│   ├── 3_feature_engineering.ipynb
│   └── 4_modeling_polyreg_knn_l1_l2.ipynb
│
├── src/                            # OOP pipeline components
│   ├── data_loader.py
│   ├── sampler.py
│   ├── model_trainer.py
│   ├── evaluator.py
│   └── pipeline.py
│
├── results/                        # Plots and metrics
│   ├── gpa_distribution.png
│   ├── sampling_balance_comparison.png
│   ├── poly_regression_curves.png
│   ├── regularization_sweep_heatmap.png
│   └── model_scores.csv
│
└── data/
    └── README.md                   # Dataset note (not included)
Key Features
1. Exploratory Data Analysis (EDA)

GPA histogram and distribution modeling

Correlation heatmaps

Outlier detection

Category-wise GPA comparisons

2. Stratified Sampling & Cohort Balancing

Stratified train/validation/test split

Balance by gender/branch

Pre- & post-sampling comparison plots

3. Modeling

Polynomial Regression (degrees 1–6)

KNN Regression

L1 (Lasso) / L2 (Ridge) regularization

MSE, RMSE, MAE evaluation

4. Hyperparameter Sweeps

Polynomial degree

Number of neighbors (K)

Regularization strength

Sweep heatmaps & best-model selection

5. OOP Pipeline

Reusable modules for:

Data loading

Sampling

Training

Evaluation

End-to-end pipeline.py runner

Example Insights
GPA is strongly influenced by attendance, study hours, and internal performance.

Stratified sampling reduces evaluation bias for underrepresented groups.

Polynomial regression degree 3 or 4 consistently outperforms linear baselines.

L1 regularization provides useful feature sparsity for interpretation.

Installation
Bash
pip install -r requirements.txt
Running the Pipeline
Bash
python src/pipeline.py
This runs:

Data loading

Preprocessing

Sampling

Model training

Evaluation

Dataset
The real dataset is not included due to confidentiality requirements.

To reproduce results:

Place your dataset in: data/student_data.csv

