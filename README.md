# Snack Sense - Snack Sales Analysis and Predictive Intelligence

Data science course project: SAS for preprocessing, EDA, feature engineering and statistics; Python (scikit-learn) for ML.

## Structure
- `01_Data_Collection/` raw data
- `02_Data_Preprocessing/`, `03_EDA/`, `04_Feature_Engineering/`, `05_Statistical_Analysis/` SAS programs
- `06_Machine_Learning/ml_models.py` regression and classification
- `08_Dashboard/build_dashboard.py` HTML dashboard

## Run
1. Run the four SAS programs in order (SAS Studio) to create `04_Feature_Engineering/snacks_analysis.csv`.
2. `pip install -r requirements.txt`
3. `python 06_Machine_Learning/ml_models.py`
4. `python 08_Dashboard/build_dashboard.py`

## Method notes
Chronological split: train up to 27 Mar 2004, test from 28 Mar 2004. No QtySold/Estimated_Revenue in classifier inputs (leakage).
CI runs only the Python stage; SAS programs need a SAS licence and are not run in CI.