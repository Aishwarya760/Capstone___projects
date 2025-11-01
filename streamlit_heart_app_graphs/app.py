
import streamlit as st
import pandas as pd
import numpy as np
import joblib, json, os
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
st.set_page_config(page_title="Heart Disease Detection (EDA + Model)", layout="wide")

# Load resources
model_pack = joblib.load(os.path.join(HERE, "model.pkl"))
model = model_pack["model"]
scaler = model_pack["scaler"]
feature_cols = model_pack["feature_columns"]

with open(os.path.join(HERE, "feature_info.json"), "r") as f:
    feature_info = json.load(f)

metrics = {}
metrics_path = os.path.join(HERE, "metrics.json")
if os.path.exists(metrics_path):
    metrics = json.load(open(metrics_path))

# Title and description
st.title("Heart Disease Detection")
st.markdown("Interactive app: EDA, model comparison, and prediction form.")

# Layout: two columns
left, right = st.columns((2,1))

with left:
    st.header("Exploratory Data Analysis (EDA)")
    try:
        df = pd.read_csv(os.path.join(HERE, "heart_disease_dataset (1).csv"))
    except Exception as e:
        st.error("Could not load dataset: " + str(e))
        df = pd.DataFrame()

    if not df.empty:
        # Select feature for distribution
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        sel = st.selectbox("Choose numeric feature for histogram/boxplot", numeric_cols, index=0)
        fig1 = plt.figure(figsize=(8,3))
        ax1 = fig1.add_subplot(121)
        ax1.hist(df[sel].dropna(), bins=20)
        ax1.set_title(f"Histogram of {sel}")
        ax2 = fig1.add_subplot(122)
        ax2.boxplot(df[sel].dropna(), vert=False)
        ax2.set_title(f"Boxplot of {sel}")
        st.pyplot(fig1)

        # Correlation heatmap (using matplotlib)
        corr = df[numeric_cols].corr()
        fig2 = plt.figure(figsize=(6,5))
        ax = fig2.add_subplot(111)
        cax = ax.matshow(corr)
        fig2.colorbar(cax)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticklabels(corr.columns)
        ax.set_title("Correlation matrix")
        st.pyplot(fig2)

        # Count plot for a categorical-like column if exists
        cat_candidates = [c for c in df.columns if c not in numeric_cols]
        if cat_candidates:
            cat = cat_candidates[0]
            fig3 = plt.figure(figsize=(6,3))
            ax3 = fig3.add_subplot(111)
            counts = df[cat].value_counts()
            ax3.bar(counts.index.astype(str), counts.values)
            ax3.set_title(f"Counts of {cat}")
            ax3.set_xlabel(cat)
            ax3.set_ylabel("Count")
            st.pyplot(fig3)

with right:
    st.header("Model comparison & Metrics")
    if metrics:
        best = metrics.get("best_model", "N/A")
        st.write(f"**Best model (by F1-score):** {best}")
        # prepare dataframe for display
        dfm = pd.DataFrame(metrics).transpose()
        st.dataframe(dfm)

        # Bar chart for F1 scores
        figm = plt.figure(figsize=(5,3))
        axm = figm.add_subplot(111)
        f1s = [metrics[m]['f1'] if isinstance(metrics[m], dict) and 'f1' in metrics[m] else 0 for m in ['LogisticRegression','RandomForest','SVC'] if m in metrics]
        names = [m for m in ['LogisticRegression','RandomForest','SVC'] if m in metrics]
        axm.bar(names, f1s)
        axm.set_ylabel("F1 score")
        axm.set_title("Model F1 comparison")
        st.pyplot(figm)
    else:
        st.write("No metrics available.")

    st.markdown("---")
    st.header("Prediction")
    st.write("Enter patient details in the sidebar and click Predict.")

# Sidebar inputs for prediction
st.sidebar.header("Patient input features")
input_data = {}
for col in feature_cols:
    info = feature_info.get(col, {"type":"numeric","min":0,"max":1,"mean":0})
    if info["type"] == "numeric":
        if "unique" in info:
            opts = info["unique"]
            opts_display = [int(x) if float(x).is_integer() else float(x) for x in opts]
            val = st.sidebar.selectbox(col, opts_display, index=0)
            input_data[col] = float(val)
        else:
            minv = info.get("min",0)
            maxv = info.get("max",1)
            meanv = info.get("mean",(minv+maxv)/2)
            step = (maxv-minv)/100 if (maxv-minv)!=0 else 1
            val = st.sidebar.number_input(col, min_value=float(minv), max_value=float(maxv), value=float(meanv), step=float(step))
            input_data[col] = float(val)
    else:
        vals = info.get("values", [])
        val = st.sidebar.selectbox(col, vals, index=0)
        try:
            input_data[col] = float(val)
        except:
            input_data[col] = val

if st.sidebar.button("Predict"):
    X_input = pd.DataFrame([input_data], columns=feature_cols)
    num_cols = X_input.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols)>0:
        X_input[num_cols] = scaler.transform(X_input[num_cols])
    pred = model.predict(X_input)[0]
    prob = None
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X_input)
            if probs.shape[1]==2:
                prob = probs[0][1]
            else:
                prob = probs[0].max()
        except Exception:
            prob = None
    st.write("### Prediction")
    st.write("**Heart disease present (1)**" if str(pred) == "1" else "**No heart disease (0)**")
    if prob is not None:
        st.write(f"Predicted probability/confidence: {prob:.3f}")

st.markdown("---")
st.write("Notes: Graphs use matplotlib and are displayed with st.pyplot. If categorical encodings differ from training, predictions may be invalid.")
