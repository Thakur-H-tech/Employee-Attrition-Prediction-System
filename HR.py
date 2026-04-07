import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# ===============================
# Page Config
# ===============================
st.set_page_config(page_title="HR Attrition App", layout="wide")

# ===============================
# Title
# ===============================
st.title("💼 Employee Attrition Prediction System")
st.markdown("### 🔍 HR Analytics Dashboard with Machine Learning")

# ===============================
# Load Dataset
# ===============================
@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    df['Attrition'] = df['Attrition'].map({'Yes':1, 'No':0})
    return df

df = load_data()

# ===============================
# Sidebar Inputs
# ===============================
st.sidebar.header("🧾 Employee Details")

age = st.sidebar.slider("Age",
                        int(df['Age'].min()),
                        int(df['Age'].max()),
                        int(df['Age'].mean()))

monthly_income = st.sidebar.slider("Monthly Income",
                                   int(df['MonthlyIncome'].min()),
                                   int(df['MonthlyIncome'].max()),
                                   int(df['MonthlyIncome'].mean()))

years_at_company = st.sidebar.slider("Years at Company",
                                     int(df['YearsAtCompany'].min()),
                                     int(df['YearsAtCompany'].max()),
                                     int(df['YearsAtCompany'].mean()))

total_working_years = st.sidebar.slider("Total Working Years",
                                        int(df['TotalWorkingYears'].min()),
                                        int(df['TotalWorkingYears'].max()),
                                        int(df['TotalWorkingYears'].mean()))

job_satisfaction = st.sidebar.slider("Job Satisfaction",
                                     int(df['JobSatisfaction'].min()),
                                     int(df['JobSatisfaction'].max()),
                                     int(df['JobSatisfaction'].mean()))

work_life_balance = st.sidebar.slider("Work-Life Balance",
                                      int(df['WorkLifeBalance'].min()),
                                      int(df['WorkLifeBalance'].max()),
                                      int(df['WorkLifeBalance'].mean()))

distance = st.sidebar.slider("Distance From Home",
                             int(df['DistanceFromHome'].min()),
                             int(df['DistanceFromHome'].max()),
                             int(df['DistanceFromHome'].mean()))

# Categorical Inputs
overtime = st.sidebar.selectbox("Overtime", df['OverTime'].unique())
job_role = st.sidebar.selectbox("Job Role", df['JobRole'].unique())
department = st.sidebar.selectbox("Department", df['Department'].unique())
education_field = st.sidebar.selectbox("Education Field", df['EducationField'].unique())
marital_status = st.sidebar.selectbox("Marital Status", df['MaritalStatus'].unique())

# ===============================
# Model Preparation
# ===============================
df_model = pd.get_dummies(df, drop_first=True)

X = df_model.drop('Attrition', axis=1)
y = df_model['Attrition']

sm = SMOTE()
X_res, y_res = sm.fit_resample(X, y)

scaler = StandardScaler()
X_res = scaler.fit_transform(X_res)

model = RandomForestClassifier()
model.fit(X_res, y_res)

# ===============================
# Input Data Creation
# ===============================
input_dict = {
    "Age": age,
    "MonthlyIncome": monthly_income,
    "YearsAtCompany": years_at_company,
    "TotalWorkingYears": total_working_years,
    "JobSatisfaction": job_satisfaction,
    "WorkLifeBalance": work_life_balance,
    "DistanceFromHome": distance,
    "OverTime_" + overtime: 1,
    "JobRole_" + job_role: 1,
    "Department_" + department: 1,
    "EducationField_" + education_field: 1,
    "MaritalStatus_" + marital_status: 1
}

input_df = pd.DataFrame([input_dict])

# Add missing columns
for col in X.columns:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[X.columns]

# Scale input
input_scaled = scaler.transform(input_df)

# ===============================
# Layout Columns
# ===============================
col1, col2 = st.columns([2,1])

with col1:
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

with col2:
    st.subheader("📌 Model Info")
    st.write("Model Used: Random Forest")
    st.write("Data: IBM HR Dataset")
    st.write("Technique: SMOTE + Scaling")

# ===============================
# Prediction Section
# ===============================
st.markdown("## 🎯 Prediction Result")

if st.button("Predict Attrition"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Attrition ({probability:.2f})")
        st.warning("Recommendation: Improve engagement, salary, or workload")
    else:
        st.success(f"✅ Low Risk of Attrition ({probability:.2f})")
        st.info("Employee likely to stay")

# ===============================
# Footer
# ===============================
st.markdown("---")
st.markdown("✅ Developed using HR Analytics | Machine Learning | Streamlit")
# ===============================
# 📊 HR ANALYTICS DASHBOARD (GRAPHS)
# ===============================
st.markdown("## 📊 HR Analytics Dashboard")

import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# Row 1
# ------------------------------
col3, col4 = st.columns(2)

with col3:
    st.subheader("Attrition Distribution")
    fig1, ax1 = plt.subplots()
    sns.countplot(x='Attrition', data=df, ax=ax1)
    st.pyplot(fig1)

with col4:
    st.subheader("Age Distribution")
    fig2, ax2 = plt.subplots()
    sns.histplot(df['Age'], kde=True, ax=ax2)
    st.pyplot(fig2)

# ------------------------------
# Row 2
# ------------------------------
col5, col6 = st.columns(2)

with col5:
    st.subheader("Monthly Income vs Attrition")
    fig3, ax3 = plt.subplots()
    sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, ax=ax3)
    st.pyplot(fig3)

with col6:
    st.subheader("Job Satisfaction vs Attrition")
    fig4, ax4 = plt.subplots()
    sns.boxplot(x='Attrition', y='JobSatisfaction', data=df, ax=ax4)
    st.pyplot(fig4)

# ------------------------------
# Correlation Heatmap
# ------------------------------
st.subheader("Correlation Heatmap")

fig5, ax5 = plt.subplots(figsize=(10,6))
sns.heatmap(df_model.corr(), cmap='coolwarm', ax=ax5)
st.pyplot(fig5)

# ------------------------------
# Feature Importance
# ------------------------------
st.subheader("Top Factors Affecting Attrition")

importances = model.feature_importances_
feat_imp = pd.Series(importances, index=X.columns)

fig6, ax6 = plt.subplots()
feat_imp.nlargest(10).plot(kind='barh', ax=ax6)
st.pyplot(fig6)