"""Research dashboard for COSC 50303 — run locally with Streamlit.

Reads the committed aggregate research artifacts; only the selected ROS + RF
model is reconstructed for validation and interactive inference.
"""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
DATA = ROOT / "data" / "raw" / "creditcard.csv"
MODEL = "ROS + RF"
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
FAMILIES = {"Logistic Regression": "08_lr", "Random Forest": "09_rf",
            "XGBoost": "10_xgb", "Isolation Forest": "11_if"}
PALETTE = {"blue": "#356FA3", "teal": "#16806D", "red": "#B95646", "gray": "#78828D"}
GALLERY = {
    "Standard vs. Weighted Logistic Regression": ["07_lr_confusion_matrices.png", "07_lr_pr_roc_curves.png"],
    "Logistic Regression resampling": ["08_lr_confusion_matrices.png", "08_lr_metric_comparison.png", "08_lr_pr_roc_curves.png", "08_training_distribution.png"],
    "Random Forest": ["09_rf_confusion_matrices.png", "09_rf_metric_comparison.png", "09_rf_pr_roc_curves.png"],
    "XGBoost": ["10_xgb_confusion_matrices.png", "10_xgb_metric_comparison.png", "10_xgb_pr_roc_curves.png"],
    "Isolation Forest": ["11_if_confusion_matrices.png", "11_if_metric_comparison.png", "11_if_pr_roc_curves.png"],
    "Cross-validation": ["12_cv_stability.png", "12_cv_treatment_effects.png"],
    "Error analysis": ["13_error_overlap.png", "13_feature_importance.png"],
}


def read_table(name):
    return pd.read_csv(TABLES / name)


def read_config(name):
    return json.loads((TABLES / name).read_text())


def model_row(frame, model=MODEL):
    rows = frame.loc[frame["Model"] == model]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {model}, found {len(rows)}")
    return rows.iloc[0]


def show_table(df, digits=4):
    st.dataframe(df.round(digits), hide_index=True, use_container_width=True)


def show_plot(fig):
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def source(*names):
    st.caption("Source: " + "; ".join(names) + " · recorded research artifacts")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@st.cache_resource(show_spinner=False)
def prepare_demo(path, data_stamp, config_text, expected_hash):
    """Reproduce the original holdout ROS + RF model, not the 80 CV fits."""
    if sha256_file(path) != expected_hash:
        raise ValueError("Dataset SHA-256 does not match the research configuration.")
    config = json.loads(config_text)
    seed = config["seed"]
    frame = pd.read_csv(path)
    if list(frame.columns) != FEATURES + ["Class"] or frame.isna().any().any():
        raise ValueError("Unexpected dataset schema or missing values.")
    if set(frame["Class"].unique()) != {0, 1}:
        raise ValueError("Unexpected target labels.")
    if config["remove_exact_duplicates"]:
        frame = frame.drop_duplicates()
    X, y = frame[FEATURES], frame["Class"]
    if config["split"] != [0.8, 0.1, 0.1]:
        raise ValueError("Unexpected split configuration.")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp)
    counts = [(len(z), int(z.sum())) for z in (y_train, y_val, y_test)]
    if counts != [(226980, 378), (28373, 48), (28373, 47)]:
        raise ValueError(f"Original split counts not reproduced: {counts}")
    if not (set(X_train.index).isdisjoint(X_val.index) and
            set(X_train.index).isdisjoint(X_test.index) and
            set(X_val.index).isdisjoint(X_test.index)):
        raise ValueError("Overlapping data partitions.")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    sampler = RandomOverSampler(**config["samplers"][MODEL]["parameters"])
    X_fit, y_fit = sampler.fit_resample(X_train_scaled, y_train)
    model = RandomForestClassifier(**config["model_parameters"][MODEL])
    model.fit(X_fit, y_fit)
    model.set_params(n_jobs=1)  # deterministic accumulation during inference
    threshold = float(config["selected_thresholds"][MODEL])
    scores = model.predict_proba(X_val_scaled)[:, 1]
    predictions = (scores >= threshold).astype(int)
    tp, fn, fp, tn = confusion_matrix(y_val, predictions, labels=[1, 0]).ravel()
    return {"model": model, "scaler": scaler, "threshold": threshold,
            "X_val": X_val.reset_index(drop=True), "y_val": y_val.to_numpy(),
            "scores": scores, "predictions": predictions,
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
            "F1": f1_score(y_val, predictions), "AP": average_precision_score(y_val, scores)}


def check_demo(demo, recorded):
    return (all(demo[k] == int(recorded[k]) for k in ("TP", "FN", "FP", "TN"))
            and all(np.isclose(demo[k], float(recorded[k]), rtol=0, atol=1e-6)
                    for k in ("F1", "AP"))
            and np.isclose(demo["threshold"], float(recorded["Threshold"]), rtol=0, atol=1e-12))


def overview(cv, test, recon):
    st.header("Research overview")
    st.write("**Research question:** How do classification algorithms, imbalance treatments and validation-based decision thresholds affect fraud detection when fraudulent transactions are extremely rare?")
    a, b, c, d = st.columns(4)
    a.metric("Model configurations", len(cv))
    b.metric("CV model-fold evaluations", len(cv) * 5)
    checks = recon[["Confusion counts match", "Test metrics match", "Validation metrics match", "Top50 count match"]]
    passed = int(checks.astype(str).apply(lambda s: s.str.lower().eq("true")).to_numpy().sum())
    c.metric("Recorded reconstruction checks", f"{passed}/{checks.size}")
    d.metric("Original transactions", "284,807")
    st.subheader("Selected model: Random Oversampling + Random Forest")
    row, tr = model_row(cv), model_row(test)
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Mean CV F1", "Mean CV AP", "Original test F1", "Original test AP"],
                                 [row["F1 mean"], row["AP mean"], tr["F1"], tr["AP"]]):
        col.metric(label, f"{value:.2%}")
    st.caption("Historical experimental results, not newly computed test or CV results. ROS + RF ranked first in observed mean CV F1 and AP, not necessarily on every split.")
    st.markdown("""**Main findings**
- The effect of imbalance treatment depends on the algorithm; resampling is not universally helpful.
- ROS improved Random Forest F1 in all five folds, but the observed advantage over competing tree models is small.
- Eight of 47 original test frauds were missed by every configuration at its fixed threshold.
- Performance on one historical dataset does not establish real-world generalization.
""")
    source("12_cv_summary.csv", "12_cv_treatment_effects.csv", "09_rf_test_comparison.csv", "13_fraud_coverage.csv", "13_reconstruction_check.csv")


def methodology():
    st.header("Data & methodology")
    st.write("The public ULB/Worldline dataset contains two days of labeled transactions from 2013. Inputs are Time, Amount and 28 anonymized PCA features; Class is the target and is not a model input.")
    st.markdown("[Dataset access — ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Why imbalance matters")
        fig, ax = plt.subplots(figsize=(6, 3.1))
        counts = [284315, 492]
        bars = ax.barh(["Normal", "Fraud"], counts, color=[PALETTE["blue"], PALETTE["red"]])
        ax.set_xscale("log")
        ax.set_xlim(1, 1_000_000)
        ax.set_xlabel("Original transaction count (log scale)")
        ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=4)
        ax.invert_yaxis()
        show_plot(fig)
        st.write("Only 0.173% of records are fraud. Predicting every transaction as normal would yield over 99.8% accuracy but detect no fraud.")
    with c2:
        st.subheader("Data cleaning")
        show_table(pd.DataFrame({"Category": ["Total", "Normal", "Fraud"], "Original": [284807,284315,492], "After cleaning": [283726,283253,473], "Removed": [1081,1062,19]}))
        st.write("Exact duplicates were removed before splitting; identical rows do not necessarily prove identical physical events. No missing values were reported.")
    st.subheader("Holdout experimental protocol")
    show_table(pd.DataFrame({"Split":["Training", "Validation", "Test"],"Total":[226980,28373,28373],"Normal":[226602,28325,28326],"Fraud":[378,48,47]}))
    st.markdown("""1. Remove exact duplicates, then stratify the data into 80% training, 10% validation and 10% test (seed 42).
2. Fit StandardScaler on training features only; transform validation and test using the same fitted scaler.
3. Apply the chosen imbalance treatment only to the training partition, then train the model.
4. Choose the threshold that maximizes validation F1; use the first maximum in ascending threshold order for exact ties.
5. Evaluate the fixed model and threshold on the original test set. The test results are reported retrospectively; they are not an external validation dataset.
""")
    st.subheader("Five-fold cross-validation")
    st.write("Pool only the original training and validation partitions (255,353 records, 426 frauds). Use five shared stratified outer folds. In each fold, split the outer training partition into fitting and inner validation subsets (inner validation ratio 1/9). Fit preprocessing and sampling on the fitting subset, choose the threshold on inner validation, and evaluate on the outer fold. The original test set is excluded.")
    with st.expander("Exact CV split counts and configuration"):
        show_table(read_table("12_cv_fold_splits.csv"))
        st.json(read_config("12_cv_experiment_config.json"))
    st.subheader("Algorithms and controlled imbalance treatments")
    show_table(pd.DataFrame({"Method":["Logistic Regression", "Random Forest", "XGBoost", "Isolation Forest"],"Role":["Linear supervised baseline", "Bagged decision trees", "Boosted decision trees", "Unsupervised anomaly scoring (label-free fitting; supervised threshold selection)"]}))
    show_table(pd.DataFrame({"Treatment":["Standard", "Weighted", "RUS", "ROS", "SMOTE"],"Meaning":["No imbalance adjustment", "Increase minority-class importance in the loss", "Remove majority-class examples", "Repeat minority-class examples", "Generate synthetic minority feature vectors"]}))
    st.caption("Five treatments for each supervised algorithm plus one Isolation Forest configuration. Sampling ratio 0.1 means fraud/normal after sampling, not 10% of all transactions.")
    source("08_lr_experiment_config.json", "09_rf_experiment_config.json", "10_xgb_experiment_config.json", "11_if_experiment_config.json", "12_cv_experiment_config.json", "12_cv_fold_splits.csv")


def experiments(cv):
    st.header("Experiments & results")
    st.write("Compare the same 16 configurations under a shared evaluation protocol. F1 balances precision and recall; AP summarizes ranking performance for rare positives. PR-AUC and AP are reported separately.")
    metric = st.radio("Cross-validation metric", ["F1", "AP", "Precision", "Recall"], horizontal=True)
    ordered = cv.sort_values(f"{metric} mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6.4))
    ax.barh(ordered["Model"], 100*ordered[f"{metric} mean"],
            xerr=100*ordered[f"{metric} std"], capsize=3,
            color=[PALETTE["teal"] if m == MODEL else PALETTE["blue"] for m in ordered["Model"]], alpha=.9)
    ax.set_xlabel(f"Mean {metric} (%) ± one standard deviation")
    ax.set_xlim(0, max(100, float(100*(ordered[f"{metric} mean"]+ordered[f"{metric} std"]).max())+3))
    ax.grid(axis="x", alpha=.2)
    show_plot(fig)
    st.caption("Five outer evaluation folds. Error bars describe fold variability, not confidence intervals or statistical significance. The selected ROS + RF is highlighted.")
    with st.expander("Complete CV summary and all 80 fold results"):
        show_table(cv)
        show_table(read_table("12_cv_fold_results.csv"))
    st.subheader("Effect of imbalance treatments")
    effects = read_table("12_cv_treatment_effects.csv")
    e_metric = st.radio("Change relative to each algorithm's standard model", ["F1", "AP"], horizontal=True)
    values = effects[f"{e_metric} change (pp) mean"]
    labels = effects["Algorithm"] + " · " + effects["Technique"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, values, color=[PALETTE["teal"] if v >= 0 else PALETTE["red"] for v in values])
    ax.axvline(0, color="#333333", linewidth=.8)
    ax.invert_yaxis()
    ax.set_xlabel(f"Mean paired {e_metric} change (percentage points)")
    ax.grid(axis="x", alpha=.2)
    show_plot(fig)
    st.write("ROS improved RF mean F1 by 1.27 percentage points and improved F1 in all five folds. Weighting improved LR mean F1 by 3.13 points. All four XGBoost treatments reduced mean F1. These are descriptive observations, not significance tests.")
    with st.expander("Full paired treatment effects"):
        show_table(effects)
    st.subheader("Holdout comparison and investigation budget")
    family = st.selectbox("Experiment family", list(FAMILIES), index=1)
    prefix = FAMILIES[family]
    split = st.radio("Recorded holdout split", ["Validation", "Test"], horizontal=True)
    comparison = read_table(f"{prefix}_{split.lower()}_comparison.csv")
    show_table(comparison)
    st.caption("These are the original saved results at each model's validation-selected threshold. Model selection for the demo uses CV, not the highest test F1.")
    with st.expander("Training sample sizes and fitting time"):
        show_table(read_table(f"{prefix}_training_summary.csv"))
    with st.expander("Fixed top-50 test alert budget"):
        show_table(read_table(f"{prefix}_alert_budget.csv"))
        st.write("Rank test transactions by score and inspect only the top 50. This is a different operating rule from the fixed classification threshold.")
    source("12_cv_summary.csv", "12_cv_fold_results.csv", "12_cv_treatment_effects.csv", f"{prefix}_{split.lower()}_comparison.csv", f"{prefix}_alert_budget.csv")
    st.subheader("Original research figures")
    st.write("Explore the 19 saved figures by experiment. These are the original artifacts, not newly fitted results.")
    group = st.selectbox("Figure collection", list(GALLERY), index=2)
    file = st.selectbox("Figure", GALLERY[group])
    path = FIGURES / file
    if path.is_file():
        st.image(str(path), caption=file, use_container_width=True)
    else:
        st.warning(f"Missing figure: {file}")
    if "pr_roc" in file:
        st.caption("Precision–recall curves focus on positive-class detection; ROC curves are complementary and can appear favorable even under severe imbalance. Check the figure labels for the evaluation split.")
    elif "confusion" in file:
        st.caption("Read the actual/predicted axis labels and cell counts to identify false alarms and missed fraud.")


def interpretation(test, recon):
    st.header("Error analysis & interpretation")
    tr = model_row(test)
    st.subheader("Selected model: original test confusion matrix")
    matrix = np.array([[tr["TN"], tr["FP"]], [tr["FN"], tr["TP"]]], dtype=int)
    proportions = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.imshow(proportions, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i,j]:,}\n{proportions[i,j]:.2%}", ha="center", va="center",
                    color="white" if proportions[i,j] > .55 else "#111111", fontsize=11)
    ax.set_xticks([0, 1], ["Normal", "Fraud"])
    ax.set_yticks([0, 1], ["Normal", "Fraud"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    show_plot(fig)
    st.caption("Cell color and percentages are normalized within each actual class; counts are original test counts.")
    a,b,c,d = st.columns(4)
    for col, label, key in [(a,"Precision","Precision"),(b,"Recall","Recall"),(c,"F1","F1"),(d,"AP","AP")]:
        col.metric(label, f"{tr[key]:.2%}")
    st.write(f"Detected {int(tr['TP'])} of {int(tr['TP']+tr['FN'])} test frauds, missed {int(tr['FN'])}, and incorrectly flagged {int(tr['FP'])} normal transactions.")
    st.subheader("Shared detection failures")
    coverage = read_table("13_fraud_coverage.csv")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(coverage["Models detecting fraud"], coverage["Fraud cases"], color=[PALETTE["red"] if n == 0 else PALETTE["blue"] for n in coverage["Models detecting fraud"]])
    ax.set_xticks(range(17))
    ax.set_xlabel("Number of configurations detecting a case")
    ax.set_ylabel("Original test fraud cases")
    show_plot(fig)
    st.write("Eight test frauds were missed by all 16 configurations at their selected thresholds. Shared failures motivate further investigation; they do not establish a specific cause.")
    with st.expander("Fraud overlap, false-alarm overlap and selected model pairs"):
        for file in ["13_fraud_overlap.csv", "13_false_alarm_overlap.csv", "13_error_pairs.csv"]:
            st.markdown(f"**{file}**")
            show_table(read_table(file))
        st.caption("Overlap matrices count cases flagged by both configurations, separately for actual fraud and normal cases.")
    st.subheader("Permutation feature importance")
    imp = read_table("13_permutation_importance.csv")
    model = st.selectbox("Interpreted model", imp["Model"].unique().tolist(), index=imp["Model"].unique().tolist().index(MODEL))
    top = st.radio("Features displayed", ["Top 10", "All 30"], horizontal=True)
    order = imp[imp["Model"] == model].sort_values("AP decrease mean", ascending=False)
    if top == "Top 10":
        order = order.head(10)
    order = order.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4 if top == "Top 10" else 9))
    ax.barh(order["Feature"], order["AP decrease mean"], xerr=order["AP decrease std"], capsize=3, color=PALETTE["blue"])
    ax.axvline(0, color="#333333", linewidth=.8)
    ax.set_xlabel("Mean decrease in validation AP ± permutation SD")
    show_plot(fig)
    st.write("Shuffle one feature while keeping the others unchanged and measure the reduction in AP (three repeats on original validation data). Larger positive reductions indicate greater predictive reliance under this procedure, not causation. Negative importance values may occur. Anonymized PCA features have no known financial interpretation.")
    with st.expander("All 90 feature importance records and 64 reconstruction checks"):
        show_table(imp)
        show_table(recon)
        st.caption("Experiment 13 recorded four checks for each of 16 reconstructed configurations. RUS + RF used single-thread inference to resolve floating-point differences at the saved threshold without changing training settings or threshold.")
        st.json(read_config("13_error_analysis_config.json"))
    source("09_rf_test_comparison.csv", "13_fraud_coverage.csv", "13_fraud_overlap.csv", "13_false_alarm_overlap.csv", "13_permutation_importance.csv", "13_reconstruction_check.csv")


def live_demo(recorded):
    st.header("Interactive demonstration")
    st.info("Educational demonstration only. Scores are not calibrated fraud probabilities. Do not use this model for real financial decisions.")
    st.write("This section reconstructs only ROS + RF from the original dataset and saved configuration. All other dashboard results are read from historical files.")
    try:
        config_text = (TABLES / "09_rf_experiment_config.json").read_text()
        fingerprint = read_config("11_if_experiment_config.json")["dataset_sha256"]
        stat = DATA.stat()
        with st.spinner("Verifying dataset and reconstructing the selected model (cached after first run)…"):
            demo = prepare_demo(str(DATA), (stat.st_size, stat.st_mtime_ns), config_text, fingerprint)
        verified = check_demo(demo, recorded)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Live model unavailable: {exc}")
        st.caption("The other tabs still show the saved aggregate research results. Place the original creditcard.csv under data/raw/.")
        return
    if not verified:
        st.error("Reconstructed validation metrics do not match the recorded results. Prediction is disabled until this is resolved.")
        return
    st.success("Dataset fingerprint, original split counts, saved threshold, validation counts, F1 and AP verified.")
    with st.expander("Reconstructed validation metrics vs. saved reference"):
        show_table(pd.DataFrame({"Metric": ["TP","FN","FP","TN","F1","AP"], "Reconstructed": [demo[k] for k in ["TP","FN","FP","TN","F1","AP"]], "Recorded": [recorded[k] for k in ["TP","FN","FP","TN","F1","AP"]]}), digits=6)
    y, p = demo["y_val"], demo["predictions"]
    masks = {"Any validation transaction": np.ones(len(y), dtype=bool),
             "Known normal examples": y == 0, "Known fraud examples": y == 1,
             "True positive (detected fraud)": (y == 1) & (p == 1),
             "True negative (correct normal)": (y == 0) & (p == 0),
             "False positive (false alarm)": (y == 0) & (p == 1),
             "False negative (missed fraud)": (y == 1) & (p == 0)}
    st.subheader("Try a real validation transaction")
    st.caption("Known-class and outcome groups are filtered using recorded labels and reconstructed validation predictions for teaching only. The label is never used as a model feature. Examples are not an unbiased performance estimate.")
    group = st.selectbox("Example group", list(masks))
    indices = np.flatnonzero(masks[group])
    if not len(indices):
        st.warning("No transactions in this group.")
        return
    with st.form("transaction_form"):
        number = st.number_input("Example number within this group", min_value=1, max_value=int(len(indices)), value=1, step=1, key=f"case_{group}")
        submitted = st.form_submit_button("Predict transaction")
    if submitted:
        idx = int(indices[int(number)-1])
        raw = demo["X_val"].iloc[[idx]]
        score = float(demo["model"].predict_proba(demo["scaler"].transform(raw))[0, 1])
        threshold = demo["threshold"]
        predicted, actual = int(score >= threshold), int(y[idx])
        a,b = st.columns(2)
        a.metric("Model score", f"{score:.6f}")
        b.metric("Saved threshold", f"{threshold:.6f}")
        fig, ax = plt.subplots(figsize=(8, 1.5))
        ax.axvspan(0, threshold, color=PALETTE["teal"], alpha=.12)
        ax.axvspan(threshold, 1, color=PALETTE["red"], alpha=.12)
        ax.axvline(threshold, color="#333333", linestyle="--", label="Saved threshold")
        ax.scatter([score], [.5], color=PALETTE["blue"], s=90, zorder=4, label="Model score")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("Uncalibrated model score")
        ax.legend(loc="upper center", ncol=2, fontsize=8)
        show_plot(fig)
        if predicted:
            st.warning("Prediction: Potential fraud — flagged at this threshold")
        else:
            st.success("Prediction: Normal — not flagged at this threshold")
        outcome = {(0,0):"True negative", (0,1):"False positive", (1,0):"False negative", (1,1):"True positive"}[(actual,predicted)]
        st.write(f"Actual recorded label: **{'Fraud' if actual else 'Normal'}**")
        st.write(f"Outcome: **{outcome}**")
        st.caption("Classification uses full precision even when displayed values are rounded.")
    st.caption("Local data only. This application does not upload or export transaction rows or model files.")


def main():
    st.set_page_config(page_title="Credit Card Fraud Detection | Research Dashboard", layout="wide")
    st.title("Credit Card Fraud Detection Under Extreme Class Imbalance")
    st.caption("COSC 50303 · Data Mining · Fall 2026 · Research dashboard and local demonstration")
    st.caption("[GitHub research artifacts](https://github.com/tankajoshi122/credit-card-fraud-extreme-imbalance) · [Weights & Biases workspace](https://forge.coreweave.com/wandb/tankajoshi122-tcu/credit-card-fraud-extreme-imbalance)")
    try:
        cv = read_table("12_cv_summary.csv")
        test = read_table("09_rf_test_comparison.csv")
        validation = read_table("09_rf_validation_comparison.csv")
        recon = read_table("13_reconstruction_check.csv")
    except (OSError, ValueError) as exc:
        st.error(f"Cannot load saved research artifacts: {exc}")
        return
    # Select one section at a time so archived figures and the model are loaded only when needed.
    section = st.radio("Research sections", ["Overview", "Data & Methodology", "Experiments & Results", "Error Analysis", "Live Prediction"], horizontal=True, label_visibility="collapsed")
    st.divider()
    try:
        if section == "Overview":
            overview(cv, test, recon)
        elif section == "Data & Methodology":
            methodology()
        elif section == "Experiments & Results":
            experiments(cv)
        elif section == "Error Analysis":
            interpretation(test, recon)
        else:
            live_demo(model_row(validation))
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not display this research section: {exc}")
    st.divider()
    st.caption("Supplementary research evidence · Original saved results are not overwritten. Not a production fraud detection system.")


if __name__ == "__main__":
    main()
