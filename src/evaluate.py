import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

from sklearn.tree import plot_tree


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred)
    }

    return metrics


def plot_confusion(model, X_test, y_test):

    y_pred = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_title("Confusion Matrix")

    return fig


def plot_roc(model, X_test, y_test):

    probs = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(
        y_test,
        probs
    )

    auc = roc_auc_score(
        y_test,
        probs
    )

    fig, ax = plt.subplots()

    ax.plot(
        fpr,
        tpr,
        label=f"AUC = {auc:.3f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    ax.legend()

    return fig


def feature_importance(model, columns):

    importance = model.feature_importances_

    fig, ax = plt.subplots(figsize=(8, 8))

    sns.barplot(
        x=importance,
        y=columns,
        ax=ax
    )

    ax.set_title(
        "Feature Importance"
    )

    return fig


def tree_visualization(model):

    fig, ax = plt.subplots(
        figsize=(20, 10)
    )

    plot_tree(
        model,
        filled=True,
        max_depth=3,
        fontsize=8,
        ax=ax
    )

    return fig

from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

def plot_decision_tree_diagram(model, feature_names):

    fig, ax = plt.subplots(
        figsize=(25, 12)
    )

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["No Churn", "Churn"],
        filled=True,
        rounded=True,
        fontsize=8,
        impurity=True,
        proportion=True,
        ax=ax
    )

    plt.tight_layout()

    return fig