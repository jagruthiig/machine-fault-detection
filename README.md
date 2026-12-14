# AI-Based Machine Fault Detection

[![CI](https://github.com/jagruthiig/machine-fault-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/jagruthiig/machine-fault-detection/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

**A vibration-signal machine-learning project that explores bearing condition monitoring, anomaly detection, and fault classification using the Case Western Reserve University (CWRU) Bearing Dataset.**

The project turns raw vibration recordings into interpretable signal features, trains classical machine-learning models, evaluates their predictions, and presents the workflow through an interactive Streamlit dashboard.

> Developed as part of the IBM SkillsBuild Data Analytics with AI Internship with BharatCares.

## At a glance

- **Problem:** bearing faults can produce vibration patterns that indicate abnormal machine behavior.
- **Input:** drive-end vibration signals from selected CWRU MATLAB recordings.
- **Signal processing:** DC removal, windowing, Hann windowing, and FFT analysis.
- **Feature engineering:** time-domain statistics, frequency-domain descriptors, and bearing defect-frequency features.
- **Models:** Isolation Forest and One-Class SVM for anomaly detection; Random Forest, SVM, and k-Nearest Neighbors for fault classification.
- **Interface:** Streamlit pages for signal exploration, feature inspection, and model evaluation.

## Project workflow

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
     File-level split
          |
    +-----+-----+
    |           |
    v           v
 Anomaly     Fault
 detection   classification
    |           |
    +-----+-----+
          v
    Model evaluation
          |
          v
   Streamlit dashboard
```

## Dataset and evaluation scope

The current experiment uses a selected subset of **16 vibration recordings** across four conditions: Normal, Inner Race, Ball, and Outer Race. The data comes from controlled laboratory experiments, not operating industrial equipment.

The project splits data at the **source-file level before generating windows**, reducing the risk that overlapping or neighboring windows from the same recording appear in both training and test sets. Results should still be interpreted within the limits of this small, controlled dataset.

The raw CWRU files are not committed to this repository. Download the appropriate recordings from the official [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) before running the data preparation and notebook workflow.

## Key engineering concepts

| Concept | How it is used |
|---|---|
| Vibration signal processing | Prepare and segment raw acceleration signals |
| FFT | Transform signals into frequency-domain representations |
| Feature engineering | Quantify signal energy, impulsiveness, shape, and spectral behavior |
| Bearing diagnostics | Calculate BPFO, BPFI, and BSF characteristic frequencies |
| Anomaly detection | Identify observations that differ from learned normal patterns |
| Supervised classification | Predict Normal, Inner Race, Ball, or Outer Race labels |
| Model evaluation | Compare accuracy, precision, recall, F1, and confusion matrices |

## Technology stack

- **Language:** Python 3.10+
- **Data and signal processing:** NumPy, Pandas, SciPy
- **Machine learning:** scikit-learn
- **Visualization:** Matplotlib, Plotly
- **Dashboard:** Streamlit
- **Testing:** pytest
- **Development:** Jupyter notebooks, GitHub Actions

## Repository map

| Path | Purpose |
|---|---|
| `src/` | Signal preprocessing, data loading, feature extraction, and ML logic |
| `notebooks/` | Step-by-step exploration, preprocessing, features, anomaly detection, and classification |
| `app/` | Streamlit dashboard and pages |
| `tests/` | Unit tests for preprocessing and feature extraction |
| `data/` | Location for generated feature data; raw dataset files are not included |
| `models/` | Model artifacts |
| `reports/` | Evaluation outputs and project reports |
| `scripts/` | Utility scripts |

---
## 🎯 Overview

The project uses vibration data from the **Case Western Reserve University (CWRU) Bearing Dataset** to:

* Process and analyze vibration signals
* Extract time- and frequency-domain features
* Detect abnormal behavior
* Classify bearing fault types
* Compare machine-learning models
* Visualize results through a Streamlit dashboard

## 🔄 Workflow

```text
CWRU Vibration Data
        ↓
Signal Preprocessing
        ↓
Feature Extraction
   ┌────┴────┐
   ↓         ↓
Time       Frequency
Domain      Domain
   └────┬────┘
        ↓
   Machine Learning
   ┌────┴─────────────┐
   ↓                  ↓
Anomaly Detection   Fault Classification
   ↓                  ↓
Isolation Forest    Random Forest
One-Class SVM       SVM / kNN
   └────────┬─────────┘
            ↓
      Model Evaluation
            ↓
    Streamlit Dashboard
```

## 📊 Dataset

**Case Western Reserve University Bearing Dataset**

Current experiment:

* 16 vibration recordings
* 4 conditions
* Normal
* Inner Race Fault
* Ball Fault
* Outer Race Fault

The data was collected under controlled laboratory conditions, so the results should not be considered equivalent to real-world industrial performance.

## ⚙️ Signal & Feature Processing

### Preprocessing

* DC removal
* Windowing
* Hann window
* FFT analysis

### Features

**Time-domain:** RMS, variance, standard deviation, peak, skewness, kurtosis, crest factor, etc.

**Frequency-domain:** FFT-based features and bearing characteristic frequencies such as **BPFO, BPFI and BSF**.

## 🤖 Machine Learning

### Anomaly Detection

* Isolation Forest
* One-Class SVM

### Fault Classification

* Random Forest
* Support Vector Machine
* k-Nearest Neighbors

## 🧪 Evaluation

Models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Macro F1-score
* Confusion Matrix

The data is split at the **file level before window generation** to reduce data leakage between training and testing.

## 🖥️ Streamlit Dashboard

The dashboard provides:

* Signal visualization
* FFT/frequency analysis
* Feature inspection
* Bearing frequency analysis
* Model comparison
* Confusion matrices
* Prediction analysis

## 🛠️ Tech Stack

* **Python**
* **NumPy, Pandas, SciPy**
* **Scikit-learn**
* **Matplotlib, Seaborn**
* **Streamlit**
* **Pytest**

## 📁 Project Structure

```text
machine-fault-detection/
│
├── app/          # Streamlit dashboard
├── data/         # Dataset / data references
├── models/       # Trained models
├── notebooks/    # Exploratory analysis
├── reports/      # Analysis outputs
├── scripts/      # Utility scripts
├── src/          # Core ML & signal processing
├── tests/        # Unit tests
│
├── requirements.txt
└── README.md
```

## 🚀 Installation

```bash
git clone https://github.com/jagruthiig/machine-fault-detection.git
cd machine-fault-detection

python -m venv .venv
```

### Windows

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run dashboard

```bash
streamlit run app/app.py
```

### Run tests

```bash
pytest
```

## 💼 Business Relevance

The project explores how vibration analytics can support **condition-based maintenance**:

```text
Vibration Monitoring
        ↓
Signal Analysis
        ↓
Anomaly Detection
        ↓
Fault Classification
        ↓
Maintenance Decision Support
```

## ⚠️ Limitations

* Small selected subset of the CWRU dataset
* Laboratory-controlled data
* Limited operating conditions
* No real industrial validation
* Does not currently perform RUL or exact failure-time prediction

## 🔮 Future Improvements

* More datasets and operating conditions
* Real-time sensor input
* SHAP-based explainability
* Deep-learning models
* Real-world industrial validation
* Automated maintenance alerts

## Project status

This is an educational machine-learning project built around a selected subset of the CWRU bearing dataset. It demonstrates a signal-processing and model-comparison workflow, but it has not been validated on live industrial machinery. The dataset itself is not included in this repository; obtain it from the official [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter) and follow the notebook workflow.

## Maintainer

[GitHub profile](https://github.com/jagruthiig)
