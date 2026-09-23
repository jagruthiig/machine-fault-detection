"""
app/pages/model_dashboard.py
=============================
Page 3 — Model Dashboard

Central evaluation hub:
  - Train or load classifiers and anomaly detectors.
  - View test-set confusion matrix and macro-averaged metrics.
  - Feature importance chart (Random Forest).
  - Anomaly score plot with ROC curve.
  - Model comparison table.
"""

import sys, pathlib
_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")

from app.utils import check_data_ready, load_feature_data, get_models_dir
from src import models as ml, visualisation
from src.features import ALL_FEATURE_NAMES

# Human-readable display names
_DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "svm":           "Support Vector Machine",
    "knn":           "k-Nearest Neighbours",
}


def _train_and_cache(model_name: str, data: dict):
    """Train a model, save it, and store results in session_state."""
    key = f"model_{model_name}"
    if key not in st.session_state:
        with st.spinner(f"Training {_DISPLAY_NAMES[model_name]} …"):
            clf = ml.train_classifier(model_name, data["X_train"], data["y_train"])
            res = ml.evaluate_classifier(clf, data["X_test"], data["y_test"])
            res["model_name"] = _DISPLAY_NAMES[model_name]
            ml.save_model(clf, str(get_models_dir() / f"{model_name}.pkl"))
            st.session_state[key]        = clf
            st.session_state[f"{key}_results"] = res
    return st.session_state[key], st.session_state[f"{key}_results"]


def _train_anomaly_and_cache(det_name: str, data: dict):
    """Train anomaly detector on Normal class only, cache results."""
    key = f"anomaly_{det_name}"
    if key not in st.session_state:
        with st.spinner(f"Training {det_name.replace('_', ' ').title()} …"):
            mask_train = data["y_train"] == "Normal"
            X_normal   = data["X_train"][mask_train]
            det = ml.train_anomaly_detector(det_name, X_normal)
            # Binary test labels: 0 = normal, 1 = any fault
            y_binary_test = (data["y_test"] != "Normal").astype(int)
            res = ml.evaluate_anomaly_detector(det, data["X_test"], y_binary_test)
            ml.save_model(det, str(get_models_dir() / f"{det_name}.pkl"))
            st.session_state[key]               = det
            st.session_state[f"{key}_results"]  = res
            st.session_state[f"{key}_y_binary"] = y_binary_test
    return (st.session_state[key],
            st.session_state[f"{key}_results"],
            st.session_state[f"{key}_y_binary"])


def render():
    st.header("🤖 Model Dashboard")
    st.markdown(
        "Train classifiers and anomaly detectors on the extracted features, "
        "then evaluate and compare them."
    )

    if not check_data_ready():
        st.warning(
            "Feature CSVs not found in `data/features/`.  \n"
            "Run `notebooks/03_feature_extraction.ipynb` first."
        )
        return

    data = load_feature_data()

    # ── tabs ──────────────────────────────────────────────────────────────────
    tab_clf, tab_anomaly, tab_compare = st.tabs(
        ["🏷️ Classification", "🔍 Anomaly Detection", "📊 Model Comparison"]
    )

    # ═══════════════════════ Tab 1: Classification ═══════════════════════════
    with tab_clf:
        st.subheader("Supervised Fault Classification")

        with st.sidebar:
            st.subheader("Model Dashboard")
            clf_name = st.selectbox(
                "Classifier", list(_DISPLAY_NAMES.keys()),
                format_func=lambda k: _DISPLAY_NAMES[k]
            )
            if st.button("🚀 Train / Reload", key="btn_train_clf"):
                # Clear cached result so it retrains
                st.session_state.pop(f"model_{clf_name}", None)
                st.session_state.pop(f"model_{clf_name}_results", None)

        clf, res = _train_and_cache(clf_name, data)

        # ── metric cards ─────────────────────────────────────────────────────
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy",  f"{res['accuracy']:.1%}")
        col2.metric("Macro F1",  f"{res['macro_f1']:.3f}")
        col3.metric("Test windows", f"{len(data['y_test']):,}")

        # ── confusion matrix + feature importance ─────────────────────────────
        col_cm, col_fi = st.columns([1, 1])

        with col_cm:
            st.markdown("**Confusion Matrix**")
            fig_cm = visualisation.plot_confusion_matrix(
                res["confusion_matrix"], res["class_names"]
            )
            st.pyplot(fig_cm, use_container_width=True)

        with col_fi:
            if clf_name == "random_forest" and hasattr(clf, "feature_importances_"):
                st.markdown("**Feature Importance (Random Forest)**")
                fig_fi = visualisation.plot_feature_importance(
                    clf.feature_importances_, ALL_FEATURE_NAMES
                )
                st.pyplot(fig_fi, use_container_width=True)
            else:
                st.info(
                    "Feature importance is only available for Random Forest.  \n"
                    "Switch to **Random Forest** to see which features matter most."
                )

        # ── full classification report ────────────────────────────────────────
        with st.expander("📋 Full classification report"):
            st.code(res["report"])

        with st.expander("📖 How to read the confusion matrix"):
            st.markdown("""
Each row represents the **true** fault class; each column the **predicted** class.  
Numbers on the **diagonal** are correct predictions.  
Off-diagonal numbers are misclassifications.

For example, if row "Inner Race" / column "Ball" has a non-zero value,  
the model confused some inner-race faults as ball faults.
""")

    # ═══════════════════════ Tab 2: Anomaly Detection ════════════════════════
    with tab_anomaly:
        st.subheader("Unsupervised Anomaly Detection")
        st.markdown(
            "Anomaly detectors are trained **only on healthy (Normal) data**.  \n"
            "They learn what 'normal' looks like and flag anything different as anomalous.  \n"
            "This is the most realistic industrial scenario."
        )

        det_choice = st.radio(
            "Detector",
            ["isolation_forest", "one_class_svm"],
            format_func=lambda k: k.replace("_", " ").title(),
            horizontal=True,
        )
        if st.button("🚀 Train / Reload", key="btn_train_det"):
            st.session_state.pop(f"anomaly_{det_choice}", None)
            st.session_state.pop(f"anomaly_{det_choice}_results", None)

        det, det_res, y_binary = _train_anomaly_and_cache(det_choice, data)

        # ── metric cards ─────────────────────────────────────────────────────
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ROC-AUC",         f"{det_res['roc_auc']:.3f}"
                    if not np.isnan(det_res["roc_auc"]) else "N/A")
        col2.metric("PR-AUC",          f"{det_res['pr_auc']:.3f}"
                    if not np.isnan(det_res["pr_auc"]) else "N/A")
        col3.metric("False Alarm Rate", f"{det_res['false_alarm_rate']:.1%}"
                    if not np.isnan(det_res["false_alarm_rate"]) else "N/A")
        col4.metric("Miss Rate",        f"{det_res['miss_rate']:.1%}"
                    if not np.isnan(det_res["miss_rate"]) else "N/A")

        # ── anomaly score plot ────────────────────────────────────────────────
        col_sc, col_roc = st.columns([2, 1])

        with col_sc:
            st.markdown("**Anomaly Scores on Test Set**")
            fig_sc = visualisation.plot_anomaly_scores(
                det_res["scores"], y_binary,
                title=f"{det_choice.replace('_', ' ').title()} — Test Set Scores"
            )
            st.plotly_chart(fig_sc, use_container_width=True)

        with col_roc:
            st.markdown("**ROC Curve**")
            if not np.isnan(det_res["roc_auc"]):
                fig_roc = visualisation.plot_roc_curve(
                    y_binary, det_res["scores"],
                    label=det_choice.replace("_", " ").title()
                )
                st.pyplot(fig_roc, use_container_width=True)
            else:
                st.info("ROC curve requires at least 2 classes in the test set.")

        with st.expander("📖 How anomaly detection works"):
            st.markdown("""
**Isolation Forest** randomly partitions the feature space with decision trees.  
Anomalous points are isolated quickly (few splits needed) and receive a high anomaly score.

**One-Class SVM** fits a tight hypersphere around the normal data.  
Points outside the sphere are flagged as anomalous.

**Key advantage over supervised classification:**  
The detector never needs to see fault data during training.  
It can flag *new* or *unknown* fault types that were not in the training set.
""")

    # ═══════════════════════ Tab 3: Model Comparison ═════════════════════════
    with tab_compare:
        st.subheader("Multi-model Comparison")

        if st.button("📊 Compare all three classifiers (trains them all)"):
            all_results = []
            for name in ["random_forest", "svm", "knn"]:
                clf_c, res_c = _train_and_cache(name, data)
                res_c["model_name"] = _DISPLAY_NAMES[name]
                all_results.append(res_c)

            df_compare = ml.compare_classifiers(all_results)
            st.session_state["comparison_df"] = df_compare

        if "comparison_df" in st.session_state:
            import pandas as pd
            st.dataframe(
                st.session_state["comparison_df"]
                .style.background_gradient(cmap="Blues", subset=["accuracy", "macro_f1"]),
                use_container_width=True
            )
            with st.expander("📖 Which model to choose?"):
                st.markdown("""
| Model | Best when | Limitation |
|---|---|---|
| **Random Forest** | You want feature importance & interpretability | Slightly more memory |
| **SVM** | Features are well-scaled; dataset is mid-sized | No native feature importance |
| **kNN** | Very intuitive "nearest-neighbour" logic needed | Slow on large datasets |

For this educational project **Random Forest** is recommended as the primary model  
because it provides built-in feature importance rankings.
""")
        else:
            st.info("Click the button above to train and compare all three classifiers.")
