import joblib
import pandas as pd


model = joblib.load(
    "models/decision_tree_model.pkl"
)

features = joblib.load(
    "models/features.pkl"
)


def predict_customer(input_data):

    sample = pd.DataFrame(
        [input_data]
    )

    sample = pd.get_dummies(
        sample
    )

    sample = sample.reindex(
        columns=features,
        fill_value=0
    )

    prediction = model.predict(sample)[0]

    if prediction == 1:
        return "Customer Likely To Churn"

    return "Customer Likely To Stay"
import joblib
import pandas as pd

model = joblib.load("models/decision_tree_model.pkl")
features = joblib.load("models/features.pkl")


def predict_customer(input_dict):

    sample = pd.DataFrame([input_dict])

    sample = pd.get_dummies(sample)

    sample = sample.reindex(
        columns=features,
        fill_value=0
    )

    prediction = model.predict(sample)[0]

    probability = model.predict_proba(sample)[0][1]

    return prediction, probability