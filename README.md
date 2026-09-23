# AI-Based Bearing Fault Detection

A machine-learning system that analyzes vibration signals to detect abnormal bearing behavior and classify bearing faults using time- and frequency-domain features.

Developed as part of the **IBM SkillsBuild Data Analytics with AI Internship** with BharatCares.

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
Machine-fault-detection/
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
git clone https://github.com/jagruthigadila564-dotcom/Machine-fault-detection.git
cd Machine-fault-detection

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

## 👩‍💻 Author

**Jagruthi Gadila**
B.Tech Artificial Intelligence — Vidyajyoti Institute of Technology, Hyderabad

[GitHub](https://github.com/jagruthigadila564-dotcom)
