import matplotlib.pyplot as plt
import seaborn as sns


def churn_distribution(df):

    fig, ax = plt.subplots()

    sns.countplot(
        x="Churn",
        data=df,
        ax=ax
    )

    return fig


def gender_vs_churn(df):

    fig, ax = plt.subplots()

    sns.countplot(
        x="gender",
        hue="Churn",
        data=df,
        ax=ax
    )

    return fig


def contract_vs_churn(df):

    fig, ax = plt.subplots()

    sns.countplot(
        x="Contract",
        hue="Churn",
        data=df,
        ax=ax
    )

    plt.xticks(rotation=20)

    return fig


def monthly_charges(df):

    fig, ax = plt.subplots()

    sns.histplot(
        df["MonthlyCharges"],
        kde=True,
        ax=ax
    )

    return fig


def tenure_distribution(df):

    fig, ax = plt.subplots()

    sns.histplot(
        df["tenure"],
        kde=True,
        ax=ax
    )

    return fig


def correlation_heatmap(df):

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    sns.heatmap(
        df.corr(numeric_only=True),
        cmap="coolwarm",
        ax=ax
    )

    return fig