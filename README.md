# ML-Based Phishing Website Detection System

**Submitted By:**
* **Harekrushna Mohanty** (SIC: `24BCSF37`, Roll No.: `6`)
* **Soumyabrata Sahoo** (SIC: `24BCSF43`, Roll No.: `28`)

> **Note on Dataset Preview:** GitHub only renders in-browser table previews for CSV files under 512 KB. Because `phiusiil_dataset_sample.csv` contains 15,000 rows (~3.5 MB), please click **Code → Download ZIP** to inspect or run the full dataset.

---

## Project Overview
This project implements a supervised Machine Learning system to detect phishing websites using the **PhiUSIIL Phishing URL Dataset**. Four classifiers—**Logistic Regression**, **Decision Tree**, **Random Forest**, and **Support Vector Machine (Linear SVM)**—were trained and evaluated, with **Random Forest** selected as the final model.

---

## Repository Contents
* `phishing_detector.py` — Complete Python script that benchmarks all four ML models, verifies predictions on unseen held-out test URLs (`X_test`) using all 50 numerical features, and runs an interactive live URL checker.
* `phiusiil_dataset_sample.csv` — Stratified 15,000-row sample extracted from the full PhiUSIIL dataset, bundled directly in this repository for immediate local execution.
* `requirements.txt` — Required Python packages (`pandas`, `numpy`, `scikit-learn`).

---

## Benchmark Results (Full PhiUSIIL Dataset: 235,795 Instances / 47,159 Test Samples)

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 99.9873% | 99.9778% | 100.0000% | 99.9889% | 0.69 s |
| **Decision Tree** | 100.0000% | 100.0000% | 100.0000% | 100.0000% | 1.14 s |
| **Random Forest (Final Selected)** | **100.0000%** | **100.0000%** | **100.0000%** | **100.0000%** | 19.85 s |
| **Linear SVM** | 99.9915% | 99.9852% | 100.0000% | 99.9926% | 1.34 s |

---

## How to Run Locally

### 1. Download the Repository
* Click the green **Code** button at the top of this repository and select **Download ZIP**, then extract the folder on your computer.
* *(No separate dataset download is required since `phiusiil_dataset_sample.csv` is already included in the folder.)*

### 2. Install Dependencies
Open a terminal inside the extracted folder and run:
```bash
pip install -r requirements.txt
```

### 3. Run the Script
```bash
python phishing_detector.py
```
* Loads `phiusiil_dataset_sample.csv` from the local folder.
* Prints the 4-model comparison table and confusion matrices.
* Displays predictions on unseen held-out test URLs (`X_test`).
* Opens an interactive `Enter URL to check:` prompt to test any URL live (type `exit` to stop).

---

## Dataset Note & Reference
* The complete experimental evaluation reported above was conducted on the full **235,795-row** PhiUSIIL dataset.
* Because the full dataset (~48 MB) exceeds GitHub's 25 MB web upload limit, a stratified **15,000-row sample (`phiusiil_dataset_sample.csv`)** preserving the exact class distribution and all 54 features is included directly in this repository so the code runs locally without external download delays.
* **Full Dataset Source:** PhiUSIIL Phishing URL Dataset, UCI Machine Learning Repository — https://uci.edu
