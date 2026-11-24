
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class HealthAnalyzer:
    """
    A class for performing statistical analysis
    and visualizations on health data.
    """

    def __init__(self, df):
        """
        Initialize the HealthAnalyzer.

        Args:
            df (pandas.DataFrame): Cleaned health dataset.
        """
        self.df = df.copy()

    def descriptive_statistics(self):
        """
        Calculate descriptive statistics for health variables.

        Returns:
            pandas.DataFrame: Mean, standard deviation,
            minimum and maximum values.
        """
        columns = [
            "age",
            "height",
            "weight",
            "systolic_bp",
            "cholesterol"
        ]

        return self.df[columns].describe().round(2)

    def correlation_analysis(self):
        """
        Calculate correlations between numerical variables.

        Returns:
            pandas.DataFrame: Correlation matrix.
        """
        columns = [
            "age",
            "height",
            "weight",
            "systolic_bp",
            "cholesterol",
            "disease"
        ]

        return self.df[columns].corr()

    def plot_correlation_heatmap(self):
        """
        Create a heatmap showing correlations
        between numerical health variables.
        """
        correlation = self.correlation_analysis()

        plt.figure(figsize=(9, 6))

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            linewidths=0.5
        )

        plt.title("Correlation Between Health Variables")
        plt.tight_layout()
        plt.show()

    def plot_age_blood_pressure(self):
        """
        Visualize the relationship between age
        and systolic blood pressure.
        """
        plt.figure(figsize=(8, 5))

        sns.scatterplot(
            data=self.df,
            x="age",
            y="systolic_bp",
            hue="sex",
            alpha=0.6
        )

        plt.title("Age vs Systolic Blood Pressure")
        plt.xlabel("Age (years)")
        plt.ylabel("Systolic Blood Pressure (mmHg)")

        plt.tight_layout()
        plt.show()

    def plot_disease_by_sex(self):
        """
        Visualize disease prevalence by sex.

        Calculates the percentage of participants
        with disease in each sex category.
        """
        disease_rates = (
            self.df.groupby("sex")["disease"].mean() * 100
        )

        plt.figure(figsize=(7, 5))

        sns.barplot(
            x=disease_rates.index,
            y=disease_rates.values,
            hue=disease_rates.index,
            legend=False,
            palette="Set2"
        )

        plt.title("Disease Prevalence by Sex")
        plt.xlabel("Sex")
        plt.ylabel("Disease Prevalence (%)")

        plt.tight_layout()
        plt.show()