import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


def prepare_data(df):

    X = df.drop(columns=["id", "attrition"])

    y = df["attrition"].map({
        "Yes": 1,
        "No": 0
    })

    if y.isna().any():
        raise ValueError("Unexpected target values.")

    return X, y


def create_preprocessor(X):

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    boolean_features = X.select_dtypes(
        include=["bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline,
             numerical_features),
            ("categorical", categorical_pipeline,
             categorical_features),
            ("boolean", OneHotEncoder(
                handle_unknown="ignore"
            ), boolean_features)
        ],
        sparse_threshold=1.0
    )


def split_data(X, y):

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )