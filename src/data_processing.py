
import pandas as pd


def load_data(file_path):
    """
    Load the health study dataset from a CSV file.

    Args:
        file_path (str): Path to the CSV file.

    Returns:
        pandas.DataFrame: Loaded dataset.
    """
    return pd.read_csv(file_path)


def clean_data(df):
    """
    Clean the health dataset.

    The function removes duplicates, converts numerical
    columns, standardizes categorical values and removes
    rows containing missing values.

    Args:
        df (pandas.DataFrame): Original dataset.

    Returns:
        pandas.DataFrame: Cleaned dataset.
    """
    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Convert numerical columns
    numeric_columns = [
        "id",
        "age",
        "height",
        "weight",
        "systolic_bp",
        "cholesterol",
        "disease"
    ]

    df[numeric_columns] = df[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Clean categorical columns
    df["sex"] = (
        df["sex"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["smoker"] = (
        df["smoker"]
        .astype("string")
        .str.strip()
        .str.capitalize()
    )

    # Remove rows with missing values
    df = df.dropna(
        subset=numeric_columns + ["sex", "smoker"]
    ).copy()

    # Ensure disease is binary
    df = df[df["disease"].isin([0, 1])].copy()

    return df


def prepare_dataset(file_path):
    """
    Load and clean the health study dataset.

    Args:
        file_path (str): Path to the CSV file.

    Returns:
        pandas.DataFrame: Prepared dataset.
    """
    df = load_data(file_path)
    df = clean_data(df)

    return df
