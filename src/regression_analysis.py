
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


class RegressionAnalysis:
    """
    A class for performing simple and multiple
    linear regression on health data.
    """

    def __init__(self, df):
        """
        Initialize the regression analysis.

        Args:
            df (pandas.DataFrame): Cleaned health dataset.
        """
        self.df = df.copy()
        self.simple_model = None
        self.multiple_model = None

    def simple_regression(self):
        """
        Predict systolic blood pressure using age.

        Returns:
            dict: Regression model, predictions,
            coefficient, intercept and R-squared.
        """
        X = self.df[["age"]].to_numpy()
        y = self.df["systolic_bp"].to_numpy()

        self.simple_model = LinearRegression()

        self.simple_model.fit(X, y)

        predictions = self.simple_model.predict(X)

        return {
            "model": self.simple_model,
            "predictions": predictions,
            "coefficient": self.simple_model.coef_[0],
            "intercept": self.simple_model.intercept_,
            "r2": r2_score(y, predictions)
        }

    def multiple_regression(self):
        """
        Predict systolic blood pressure using age,
        weight, height and cholesterol.

        The dataset is divided into training and testing sets.

        Returns:
            dict: Model, predictions, actual values,
            coefficients and evaluation metrics.
        """
        features = [
            "age",
            "weight",
            "height",
            "cholesterol"
        ]

        X = self.df[features]
        y = self.df["systolic_bp"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        self.multiple_model = LinearRegression()

        self.multiple_model.fit(X_train, y_train)

        predictions = self.multiple_model.predict(X_test)

        # Evaluate model performance
        r2 = r2_score(y_test, predictions)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        coefficients = pd.Series(
            self.multiple_model.coef_,
            index=features
        )

        return {
            "model": self.multiple_model,
            "actual": y_test,
            "predictions": predictions,
            "r2": r2,
            "mae": mae,
            "rmse": rmse,
            "coefficients": coefficients
        }

    def plot_simple_regression(self, results):
        """
        Visualize actual blood pressure and
        the fitted linear regression line.

        Args:
            results (dict): Results from simple_regression.
        """
        X = self.df["age"].to_numpy()
        y = self.df["systolic_bp"].to_numpy()

        predictions = results["predictions"]

        order = np.argsort(X)

        plt.figure(figsize=(8, 5))

        plt.scatter(
            X,
            y,
            alpha=0.5,
            label="Actual observations"
        )

        plt.plot(
            X[order],
            predictions[order],
            color="red",
            linewidth=2,
            label="Regression line"
        )

        plt.xlabel("Age (years)")
        plt.ylabel("Systolic Blood Pressure (mmHg)")
        plt.title("Age vs Blood Pressure - Linear Regression")

        plt.legend()
        plt.tight_layout()
        plt.show()

    def plot_actual_vs_predicted(self, results):
        """
        Compare actual and predicted blood pressure.

        Args:
            results (dict): Results from multiple_regression.
        """
        actual = results["actual"]
        predicted = results["predictions"]

        plt.figure(figsize=(8, 5))

        plt.scatter(
            actual,
            predicted,
            alpha=0.6,
            color="steelblue"
        )

        minimum = min(actual.min(), predicted.min())
        maximum = max(actual.max(), predicted.max())

        plt.plot(
            [minimum, maximum],
            [minimum, maximum],
            color="red",
            linestyle="--",
            label="Perfect prediction"
        )

        plt.xlabel("Actual Blood Pressure (mmHg)")
        plt.ylabel("Predicted Blood Pressure (mmHg)")
        plt.title("Actual vs Predicted Blood Pressure")

        plt.legend()
        plt.tight_layout()
        plt.show()