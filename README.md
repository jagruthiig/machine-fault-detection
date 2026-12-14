# AI-Based Machine Fault Detection

[![CI](https://github.com/jagruthiig/machine-fault-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/jagruthiig/machine-fault-detection/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

A vibration-signal machine-learning project for exploring bearing condition monitoring, anomaly detection, and fault classification using a selected subset of the Case Western Reserve University (CWRU) Bearing Dataset.

The workflow converts raw vibration recordings into interpretable signal features, trains classical machine-learning models, evaluates their predictions, and presents the analysis in an interactive Streamlit dashboard.

> Developed as part of the IBM SkillsBuild Data Analytics with AI Internship with BharatCares.

## Problem and approach

Bearing faults can change a machine's vibration patterns. This project explores how signal processing and machine learning can help identify abnormal behavior and distinguish common bearing conditions.

```text
CWRU vibration recordings
          |
          v
   Signal preprocessing
          |
          v
   Window segmentation
          |
          v
    Feature extraction
    /             \
Time-domain    Frequency-domain
    \             /
          v
   File-level train/test split
          |
     +----+----+
     |         |
     v         v
  Anomaly    Fault
 detection   classification
     |         |
     +----+----+
          |
          v
   Model evaluation
          |
          v
  Streamlit dashboard
```

## Implemented capabilities

- **Signal preprocessing:** DC removal, window segmentation, and Hann windowing.
- **Frequency analysis:** Fast Fourier Transform (FFT) and bearing characteristic frequencies.
- **Feature engineering:** time-domain statistics such as RMS, variance, standard deviation, peak, skewness, kurtosis, and crest factor, plus frequency-domain descriptors.
- **Anomaly detection:** Isolation Forest and One-Class SVM.
- **Fault classification:** Random Forest, Support Vector Machine, and k-Nearest Neighbors.
- **Evaluation:** accuracy, precision, recall, F1-score, macro F1-score, and confusion matrices.
- **Dashboard:** signal visualization, FFT analysis, feature inspection, bearing-frequency analysis, and model comparison.

## Dataset and evaluation scope

The current experiment uses **16 selected vibration recordings** across four conditions: Normal, Inner Race, Ball, and Outer Race. The recordings come from controlled laboratory experiments, not operating industrial equipment.

Data is split at the **source-file level before window generation** to reduce leakage from overlapping or neighboring windows originating from the same recording. The selected dataset is small, so results should be interpreted as an educational experiment rather than evidence of industrial performance.

Raw CWRU files are not included in this repository. Obtain the required recordings from the official [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) before running the data-preparation workflow.

## Technology stack

- **Language:** Python 3.10+
- **Data and signal processing:** NumPy, Pandas, SciPy
- **Machine learning:** scikit-learn
- **Visualization:** Matplotlib, Plotly
- **Dashboard:** Streamlit
- **Testing:** pytest
- **Development:** Jupyter notebooks, GitHub Actions

## Repository structure

| Path | Purpose |
|---|---|
| `src/` | Signal preprocessing, data loading, feature extraction, and ML logic |
| `notebooks/` | Exploration, preprocessing, feature extraction, anomaly detection, and classification |
| `app/` | Streamlit dashboard and pages |
| `tests/` | Unit tests |
| `data/` | Generated feature data and local dataset files |
| `models/` | Model artifacts |
| `reports/` | Evaluation outputs |
| `scripts/` | Utility scripts |

## Run locally

Requirements: Python 3.10+, Git, and the CWRU recordings used by the notebooks.

```bash
git clone https://github.com/jagruthiig/machine-fault-detection.git
cd machine-fault-detection
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app/app.py
```

Run tests:

```bash
pytest
```

Follow the notebooks in sequence to prepare the raw data, extract features, train models, and generate the files expected by the dashboard.

## Limitations

- Uses a selected subset of the CWRU laboratory dataset.
- Does not establish performance on live industrial machinery.
- Does not currently predict remaining useful life (RUL) or exact failure time.
- Results depend on the selected recordings, operating conditions, and evaluation split.

## Future improvements

- Evaluate on additional datasets and operating conditions.
- Add real-time sensor input and monitoring.
- Explore explainability methods such as SHAP.
- Compare deep-learning approaches with the classical baselines.
- Validate the workflow using real industrial data.

## Project status

This project demonstrates an end-to-end signal-processing and classical-ML workflow. It is an educational prototype, not a certified industrial fault-monitoring system.

## Maintainer

[GitHub profile](https://github.com/jagruthiig)
