import streamlit as st
import pandas as pd
import joblib

from src.preprocessing import load_and_preprocess_data

from src.visualizations import *
from src.evaluate import *
from src.evaluate import (
    evaluate_model,
    plot_confusion,
    plot_roc,
    feature_importance,
    plot_decision_tree_diagram
)
from src.predict import predict_customer

st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide"
)

df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

page = st.sidebar.selectbox(
    "Navigation",
    [
        "Home",
        "EDA",
        "Model Performance",
        "Prediction"
    ]
)

if page == "Home":

    st.title(
        "Customer Churn Prediction"
    )

    st.dataframe(df.head())

    st.write(df.describe())

elif page == "EDA":

    st.title("Exploratory Data Analysis")

    st.pyplot(
        churn_distribution(df)
    )

    st.pyplot(
        gender_vs_churn(df)
    )

    st.pyplot(
        contract_vs_churn(df)
    )

    st.pyplot(
        monthly_charges(df)
    )

    st.pyplot(
        tenure_distribution(df)
    )

    st.pyplot(
        correlation_heatmap(df)
    )

elif page == "Model Performance":

    model = joblib.load(
        "models/decision_tree_model.pkl"
    )

    X_train, X_test, y_train, y_test = \
        load_and_preprocess_data(
            "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
        )

    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    st.subheader("Metrics")

    st.write(metrics)

    st.pyplot(
        plot_confusion(
            model,
            X_test,
            y_test
        )
    )

    st.pyplot(
        plot_roc(
            model,
            X_test,
            y_test
        )
    )

    st.pyplot(
        feature_importance(
            model,
            X_test.columns
        )
    )

    st.pyplot(
        tree_visualization(
            model
        )
    )
    st.subheader("Decision Tree Structure")

    st.pyplot(
    plot_decision_tree_diagram(
        model,
        X_test.columns
    )
    )
elif page == "Prediction":

    st.title("Customer Churn Prediction")

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    tenure = st.slider(
        "Tenure",
        0,
        72,
        12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=1000.0
    )

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    internet = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )

    if st.button("Predict"):

        sample = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Contract": contract,
            "InternetService": internet
        }

        pred, prob = predict_customer(sample)

        if pred == 1:
            st.error(
                f"Customer Likely To Churn\n\nProbability: {prob:.2%}"
            )
        else:
            st.success(
                f"Customer Likely To Stay\n\nProbability: {(1-prob):.2%}"
            )
