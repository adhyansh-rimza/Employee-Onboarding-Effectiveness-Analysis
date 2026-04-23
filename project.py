import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(page_title="Onboarding Effectiveness Analyzer", layout="wide")

st.title("📊 Employee Onboarding Effectiveness Analysis + ML")

# -------------------------------
# Upload File
# -------------------------------
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("📌 Raw Data")
    st.dataframe(df.head())

    # -------------------------------
    # Identify column types
    # -------------------------------
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(include='object').columns.tolist()

    # -------------------------------
    # Sidebar Filters
    # -------------------------------
    st.sidebar.header("🔍 Filters")
    filtered_df = df.copy()

    for col in df.columns:

        if col in categorical_cols:
            options = df[col].dropna().astype(str).str.strip().unique().tolist()

            if len(options) > 1:
                selected = st.sidebar.multiselect(col, options, default=options)
                filtered_df = filtered_df[filtered_df[col].astype(str).str.strip().isin(selected)]
            else:
                st.sidebar.write(f"{col}: {options[0]}")

        else:
            min_val = float(df[col].min())
            max_val = float(df[col].max())

            if min_val == max_val:
                st.sidebar.write(f"{col}: {min_val}")
            else:
                selected = st.sidebar.slider(col, min_val, max_val, (min_val, max_val))
                filtered_df = filtered_df[
                    (filtered_df[col] >= selected[0]) &
                    (filtered_df[col] <= selected[1])
                ]

    st.subheader("📄 Filtered Data")
    st.dataframe(filtered_df)

    # -------------------------------
    # KPI Metrics
    # -------------------------------
    st.subheader("📊 Key Metrics")

    col1, col2, col3 = st.columns(3)

    if "Attrition" in filtered_df.columns:
        attr = filtered_df["Attrition"].astype(str).str.strip().str.lower()
        attr_rate = (attr == "yes").mean() * 100
        col1.metric("Attrition Rate", f"{attr_rate:.2f}%")

    if "JobSatisfaction" in filtered_df.columns:
        col2.metric("Avg Satisfaction", f"{filtered_df['JobSatisfaction'].mean():.2f}")

    if "YearsAtCompany" in filtered_df.columns:
        col3.metric("Avg Tenure", f"{filtered_df['YearsAtCompany'].mean():.2f}")

    # -------------------------------
    # ONBOARDING ANALYSIS
    # -------------------------------
    st.header("🎯 Onboarding Effectiveness Analysis")

    df_analysis = filtered_df.copy()

    # ✅ FIXED ATTRITION CONVERSION
    if "Attrition" in df_analysis.columns:
        df_analysis["Attrition"] = (
            df_analysis["Attrition"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"yes": 1, "no": 0})
        )

    # -------------------------------
    # 1. Early Attrition
    # -------------------------------
    st.subheader("1️⃣ Early Attrition")

    if "YearsAtCompany" in df_analysis.columns and "Attrition" in df_analysis.columns:
        early = df_analysis[df_analysis["YearsAtCompany"] <= 2]

        if len(early) > 0:
            rate = early["Attrition"].mean() * 100
            st.write(f"Early Attrition Rate (≤2 years): **{rate:.2f}%**")

        fig = px.histogram(
            df_analysis,
            x="YearsAtCompany",
            color=df_analysis["Attrition"].astype(str),
            barmode="group"
        )
        st.plotly_chart(fig, use_container_width=True)

    # -------------------------------
    # 2. Job Satisfaction
    # -------------------------------
    st.subheader("2️⃣ Job Satisfaction vs Attrition")

    if "JobSatisfaction" in df_analysis.columns and "Attrition" in df_analysis.columns:
        fig = px.box(
            df_analysis,
            x="Attrition",
            y="JobSatisfaction"
        )
        st.plotly_chart(fig, use_container_width=True)

    # -------------------------------
    # 3. Training Impact
    # -------------------------------
    st.subheader("3️⃣ Training Impact")

    if "TrainingTimesLastYear" in df_analysis.columns and "Attrition" in df_analysis.columns:
        train_df = df_analysis.groupby("TrainingTimesLastYear")["Attrition"].mean().reset_index()

        fig = px.bar(train_df, x="TrainingTimesLastYear", y="Attrition")
        st.plotly_chart(fig, use_container_width=True)

    # -------------------------------
    # 4. Department Analysis
    # -------------------------------
    st.subheader("4️⃣ Department-wise Attrition")

    if "Department" in df_analysis.columns and "Attrition" in df_analysis.columns:
        dept = df_analysis.groupby("Department")["Attrition"].mean().reset_index()

        fig = px.bar(dept, x="Department", y="Attrition")
        st.plotly_chart(fig, use_container_width=True)

    # -------------------------------
    # 5. Work-Life Balance
    # -------------------------------
    st.subheader("5️⃣ Work-Life Balance & Overtime")

    if all(col in df_analysis.columns for col in ["WorkLifeBalance", "OverTime", "Attrition"]):
        fig = px.box(
            df_analysis,
            x="OverTime",
            y="WorkLifeBalance",
            color="Attrition"
        )
        st.plotly_chart(fig, use_container_width=True)

    # -------------------------------
    # Visualization
    # -------------------------------
    st.header("📈 Custom Visualization")

    numeric_cols_filtered = filtered_df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols_filtered = filtered_df.select_dtypes(include='object').columns.tolist()

    if len(numeric_cols_filtered) >= 2:
        x_axis = st.selectbox("X-axis", numeric_cols_filtered)
        y_axis = st.selectbox("Y-axis", numeric_cols_filtered)
        color = st.selectbox("Color", [None] + categorical_cols_filtered)

        fig = px.scatter(filtered_df, x=x_axis, y=y_axis, color=color)
        st.plotly_chart(fig, use_container_width=True)

    # -------------------------------
    # Correlation
    # -------------------------------
    st.subheader("🔥 Correlation Heatmap")

    if len(numeric_cols_filtered) > 1:
        fig_corr = px.imshow(
            filtered_df[numeric_cols_filtered].corr(),
            text_auto=True
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    # -------------------------------
    # Machine Learning
    # -------------------------------
    st.header("🤖 ML Model (Linear Regression)")

    df_ml = filtered_df.copy()

    for col in df_ml.columns:
        if df_ml[col].dtype == "object":
            df_ml[col] = df_ml[col].astype(str).str.strip().str.lower()

            if set(df_ml[col].dropna().unique()) <= {"yes", "no"}:
                df_ml[col] = df_ml[col].map({"yes": 1, "no": 0})
            else:
                df_ml = pd.get_dummies(df_ml, columns=[col], drop_first=True)

    df_ml = df_ml.loc[:, df_ml.nunique() > 1]

    num_cols = df_ml.select_dtypes(include=np.number).columns.tolist()

    if len(num_cols) >= 2:
        target = st.selectbox("Select Target", num_cols)
        features = st.multiselect("Select Features", [c for c in num_cols if c != target])

        if features:
            X = df_ml[features]
            y = df_ml[target]

            if len(X) > 5:
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

                model = LinearRegression()
                model.fit(X_train, y_train)

                preds = model.predict(X_test)

                st.write("R²:", r2_score(y_test, preds))
                st.write("MAE:", mean_absolute_error(y_test, preds))

                fig = px.scatter(x=y_test, y=preds, labels={'x': 'Actual', 'y': 'Predicted'})
                st.plotly_chart(fig, use_container_width=True)

                # Prediction
                st.subheader("🔮 Predict New Data")

                input_data = {}
                for f in features:
                    input_data[f] = st.number_input(f, value=float(X[f].mean()))

                if st.button("Predict"):
                    pred = model.predict(pd.DataFrame([input_data]))[0]
                    st.success(f"Prediction: {pred:.2f}")

else:
    st.info("Upload a CSV file to start.")