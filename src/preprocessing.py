import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_preprocess_data(filepath):

    df = pd.read_csv(filepath)

    # Remove customer ID
    df.drop("customerID", axis=1, inplace=True)

    # Convert TotalCharges
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Fill missing values
    df["TotalCharges"].fillna(
        df["TotalCharges"].median(),
        inplace=True
    )

    # Target encoding
    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    # One-hot encoding
    df = pd.get_dummies(
        df,
        drop_first=True
    )

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )