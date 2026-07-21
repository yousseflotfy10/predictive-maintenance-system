from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.data.feature_engineering import FeatureEngineer

class DataPreprocessor:
    def __init__(
        self,
        test_size=0.2,
        random_state=42,
    ):
        self.test_size = test_size
        self.random_state = random_state

        self.drop_columns = [
            "UDI",
            "Product ID",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF",
        ]

        self.target = "Machine failure"

        self.numeric_features = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Temperature Difference",
            "Power Index",
            "Temperature Ratio",
            "Wear per Torque",
            "Stress Index",
            "RPM per Torque",
            "Wear Rate",
            "Energy Index",
        ]

        self.categorical_features = [
            "Type"
        ]

        self.pipeline = None

    def preprocess(self, df):
        df = df.copy()

        df = df.drop(columns=self.drop_columns)

        X = df.drop(columns=self.target)
        y = df[self.target]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    StandardScaler(),
                    self.numeric_features,
                ),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    self.categorical_features,
                ),
            ]
        )

        self.pipeline = Pipeline(
            [
                ("feature_engineering", FeatureEngineer()),
                ("preprocessing", preprocessor),
            ]
        )

        X_train = self.pipeline.fit_transform(X_train)
        X_test = self.pipeline.transform(X_test)

        return X_train, X_test, y_train, y_test

    def save_pipeline(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)