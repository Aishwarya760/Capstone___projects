
# app.py
# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from io import BytesIO
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(page_title="Manufacturing Parts/Hour Predictor", layout="wide")

st.title("🏭 Manufacturing Output Prediction — Parts per Hour")
st.write("This Streamlit app trains a Linear Regression model and visualizes predictions with charts.")

# --- DATA LOAD ---
st.sidebar.header("📂 Data")
uploaded = st.sidebar.file_uploader("Upload CSV dataset (optional)", type=["csv"])
default_local = "manufacturing_dataset_1000_samples.csv"

if uploaded is None:
    if Path(default_local).exists():
        df = pd.read_csv(default_local)
        st.sidebar.write(f"Loaded local sample: `{default_local}`")
    else:
        st.info("Upload your CSV dataset (or place `manufacturing_dataset_1000_samples.csv` next to app.py).")
        st.stop()
else:
    df = pd.read_csv(uploaded)
    st.sidebar.success("Dataset uploaded successfully.")

st.write("### Dataset Preview")
st.dataframe(df.head())

TARGET = "Parts_Per_Hour"
if TARGET not in df.columns:
    st.error(f"Target column `{TARGET}` not found in dataset.")
    st.stop()

possible_time_cols = [c for c in df.columns if "time" in c.lower()]
if possible_time_cols:
    df = df.drop(columns=possible_time_cols, errors="ignore")

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(float)

numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

st.sidebar.markdown("### 📊 Detected Columns")
st.sidebar.write(f"Numeric: {numeric_cols}")
st.sidebar.write(f"Categorical: {categorical_cols}")

# --- Preprocessing ---
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, numeric_cols),
    ("cat", cat_pipeline, categorical_cols)
])

# --- Training ---
st.sidebar.header("⚙️ Training Settings")
test_size = st.sidebar.slider("Test set size (%)", 10, 40, 20, 5) / 100
random_state = st.sidebar.number_input("Random seed", value=42, step=1)
train_button = st.sidebar.button("Train Model 🚀")

@st.cache_resource
def train_model(X, y, test_size, random_state):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    model = Pipeline([
        ("pre", preprocessor),
        ("lr", LinearRegression())
    ])
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    pre = model.named_steps["pre"]
    feat_names = []
    if numeric_cols:
        feat_names += numeric_cols
    if categorical_cols:
        ohe = pre.named_transformers_["cat"].named_steps["onehot"]
        feat_names += ohe.get_feature_names_out(categorical_cols).tolist()

    return model, X_test, y_test, preds, feat_names, mse, rmse, mae, r2

if train_button:
    with st.spinner("Training model..."):
        model, X_test, y_test, preds, feat_names, mse, rmse, mae, r2 = train_model(X, y, test_size, random_state)
    st.success("✅ Training completed!")

    st.subheader("📈 Model Performance")
    st.write(f"**RMSE:** {rmse:.3f}")
    st.write(f"**MAE:** {mae:.3f}")
    st.write(f"**R² Score:** {r2:.3f}")

    # --- Visualizations ---
    st.subheader("📊 Visualization Dashboard")

    # 1️⃣ True vs Predicted
    fig1, ax1 = plt.subplots()
    ax1.scatter(y_test, preds, alpha=0.7, color='royalblue')
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    ax1.set_xlabel("True Parts/Hour")
    ax1.set_ylabel("Predicted Parts/Hour")
    ax1.set_title("True vs Predicted")
    st.pyplot(fig1)

    # 2️⃣ Residuals Plot
    residuals = y_test - preds
    fig2, ax2 = plt.subplots()
    sns.histplot(residuals, kde=True, color="purple", ax=ax2)
    ax2.set_title("Residuals Distribution (y_true - y_pred)")
    st.pyplot(fig2)

    # 3️⃣ Feature Coefficients Bar Chart
    coefs = model.named_steps["lr"].coef_
    coef_df = pd.DataFrame({
        "Feature": feat_names,
        "Coefficient": coefs
    }).sort_values(by="Coefficient", key=abs, ascending=False)

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    sns.barplot(y="Feature", x="Coefficient", data=coef_df, palette="viridis", ax=ax3)
    ax3.set_title("Feature Importance (Linear Coefficients)")
    st.pyplot(fig3)

    # 4️⃣ Optional: Correlation Heatmap
    if st.checkbox("Show correlation heatmap"):
        fig4, ax4 = plt.subplots(figsize=(8, 6))
        sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax4)
        st.pyplot(fig4)

    # Sample comparison table
    compare_df = pd.DataFrame({
        "True": y_test.reset_index(drop=True),
        "Predicted": np.round(preds, 2)
    }).head(20)
    st.write("### 🔍 True vs Predicted (Sample of 20)")
    st.dataframe(compare_df)

    # --- Download trained model ---
    buffer = BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    st.download_button(
        "💾 Download Trained Model",
        data=buffer,
        file_name="manufacturing_lr_model.pkl",
        mime="application/octet-stream"
    )

else:
    st.info("👈 Click 'Train Model 🚀' in the sidebar to start training.")

st.write("---")
st.caption("Created by Aishwarya J | Streamlit + Scikit-Learn + Matplotlib")
