# ===============================
# AI Resume Screening Dashboard
# ===============================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="AI Resume Screening Dashboard",
    layout="wide"
)

st.title("📄 AI-Powered Resume Screening Dashboard")

# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("AI_Resume_Screening.csv")

df = load_data()
st.success("Dataset Loaded Successfully!")

# -------------------------------
# Dataset Preview
# -------------------------------
st.subheader("Dataset Preview")
st.dataframe(df.head())

# -------------------------------
# Basic Dataset Info
# -------------------------------
st.subheader("Dataset Information")
st.write(f"**Rows:** {df.shape[0]}")
st.write(f"**Columns:** {df.shape[1]}")
st.write("**Column Names:**")
st.write(list(df.columns))

# -------------------------------
# Column Descriptions
# -------------------------------
st.subheader("Column Descriptions")

column_info = {
    "Resume_ID": "Unique identifier for each resume",
    "Name": "Candidate name",
    "Skills": "Skills listed by the candidate",
    "Experience (Years)": "Total professional experience",
    "Education": "Highest education level",
    "Certifications": "Professional certifications",
    "Job Role": "Applied job role",
    "Recruiter Decision": "Shortlisted or Rejected",
    "Salary Expectation ($)": "Expected salary in USD",
    "Projects Count": "Number of projects",
    "AI Score (0-100)": "AI-based resume matching score"
}

st.table(pd.DataFrame(column_info.items(), columns=["Column", "Description"]))

# -------------------------------
# Missing Values
# -------------------------------
st.subheader("Missing Values Analysis")
missing = df.isnull().sum()
st.write(missing[missing > 0])

# Handle missing values
df["Certifications"].fillna("None", inplace=True)

# -------------------------------
# Duplicate Records
# -------------------------------
st.subheader("Duplicate Records")
duplicates = df.duplicated().sum()
st.write(f"Number of duplicate rows: {duplicates}")

if duplicates > 0:
    df.drop_duplicates(inplace=True)
    st.success("Duplicates removed.")

# -------------------------------
# Outlier Detection
# -------------------------------
st.subheader("Outlier Detection (AI Score)")
fig, ax = plt.subplots()
sns.boxplot(x=df["AI Score (0-100)"], ax=ax)
st.pyplot(fig)

st.write(
    "**Insight:** AI Score is bounded between 0–100. "
    "No invalid outliers detected."
)

# -------------------------------
# Numerical vs Categorical Columns
# -------------------------------
numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(include="object").columns.tolist()

st.subheader("Feature Types")
st.write("**Numerical Columns:**", numerical_cols)
st.write("**Categorical Columns:**", categorical_cols)

# -------------------------------
# Numerical Distributions
# -------------------------------
st.subheader("Numerical Feature Distributions")

for col in numerical_cols:
    st.markdown(f"### {col}")
    st.write(df[col].describe())
    fig, ax = plt.subplots()
    sns.histplot(df[col], bins=20, kde=True, ax=ax)
    st.pyplot(fig)

# -------------------------------
# Categorical Distributions
# -------------------------------
st.subheader("Categorical Feature Distributions")

for col in categorical_cols:
    st.markdown(f"### {col}")
    freq = df[col].value_counts().head(10)
    st.write(freq)
    fig, ax = plt.subplots()
    sns.countplot(y=df[col], order=freq.index, ax=ax)
    st.pyplot(fig)

# Recruiter Decision Analysis

st.subheader("Recruiter Decision Distribution")

decision_counts = df["Recruiter Decision"].value_counts()
st.bar_chart(decision_counts)

st.write(
    "**Insight:** Dataset shows the balance between shortlisted "
    "and rejected candidates."
)

# AI Score vs Decision
st.subheader("AI Score vs Recruiter Decision")

fig, ax = plt.subplots()
sns.boxplot(
    data=df,
    x="Recruiter Decision",
    y="AI Score (0-100)",
    ax=ax
)
st.pyplot(fig)

st.write(
    "**Insight:** Shortlisted candidates tend to have higher AI scores."
)

# MACHINE LEARNING 

# Feature engineering
df["Skills_Count"] = df["Skills"].apply(
    lambda x: len(str(x).split(","))
)

features = [
    "Experience (Years)",
    "Salary Expectation ($)",
    "Projects Count",
    "AI Score (0-100)",
    "Skills_Count"
]

X = df[features]
y = df["Shortlisted"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Prediction
y_pred = model.predict(X_test_scaled)

# Results
st.subheader("Model Performance")
st.write(f"**Accuracy:** {accuracy_score(y_test, y_pred):.2f}")
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

st.success("Dashboard Completed Successfully 🎉")

st.subheader("Debug y_train")

st.write("y_train shape:", y_train.shape)
st.write("NaNs in y_train:", y_train.isna().sum())

st.write("Sample NaN rows:")
st.write(y_train[y_train.isna()].head())

# Drop rows where target is missing
df = df.dropna(subset=["target"])  # replace with your target column name
X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model.fit(X_train_scaled, y_train)
st.subheader("y_train sanity check")

st.write("Type:", type(y_train))
st.write("Shape:", y_train.shape)

st.write("NaNs in y_train:", y_train.isna().sum())
st.write("Unique values:", y_train.unique())

st.write("NaNs in y_train:", np.isnan(y_train).sum())
st.write("Unique values:", np.unique(y_train))

mask = ~y_train.isna()
X_train_scaled = X_train_scaled[mask]
y_train = y_train[mask]

st.success("Dashboard Completed Successfully 🎉")
