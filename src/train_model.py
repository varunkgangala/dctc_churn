import joblib

from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import load_and_preprocess_data


def train_model():

    X_train, X_test, y_train, y_test = \
        load_and_preprocess_data(
            "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
        )

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_split=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    joblib.dump(
        model,
        "models/decision_tree_model.pkl"
    )

    joblib.dump(
        X_train.columns.tolist(),
        "models/features.pkl"
    )

    print("Model saved successfully")


if __name__ == "__main__":
    train_model()