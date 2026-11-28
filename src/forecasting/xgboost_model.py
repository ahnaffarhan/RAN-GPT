"""
XGBoost spatial traffic forecasting for RAN-GPT.

Provides model training, prediction, evaluation,
feature importance, and model serialization.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from src.forecasting.features import TARGET_COLUMN
from src.forecasting.metrics import evaluate_forecast


class TrafficForecaster:

    def __init__(
        self,
        feature_columns,
        parameters=None,
        random_seed=42
    ):

        self.feature_columns = list(feature_columns)

        self.parameters = {
            "objective": "reg:squarederror",
            "eval_metric": "mae",
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "max_depth": 5,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "device": "cpu",
            "n_jobs": 4,
            "random_state": random_seed,
            "early_stopping_rounds": 30
        }

        if parameters is not None:
            self.parameters.update(parameters)

        self.model = XGBRegressor(
            **self.parameters
        )

        self.is_fitted = False

    def prepare_features(self, dataframe):
        """
        Select and validate model input features.
        """

        missing = (
            set(self.feature_columns)
            - set(dataframe.columns)
        )

        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )

        features = dataframe[
            self.feature_columns
        ].astype(np.float32)

        if not np.isfinite(
            features.to_numpy()
        ).all():

            raise ValueError(
                "Non-finite input features."
            )

        return features

    def fit(self, train, validation):
        """
        Train using historical training data.

        Validation data is used for early stopping.
        """

        x_train = self.prepare_features(train)

        y_train = train[
            TARGET_COLUMN
        ].to_numpy(dtype=np.float32)

        x_validation = self.prepare_features(
            validation
        )

        y_validation = validation[
            TARGET_COLUMN
        ].to_numpy(dtype=np.float32)

        self.model.fit(
            x_train,
            y_train,
            eval_set=[
                (x_validation, y_validation)
            ],
            verbose=False
        )

        self.is_fitted = True

        return self

    def predict(self, dataframe):
        """
        Predict non-negative traffic demand in Mbps.
        """

        if not self.is_fitted:
            raise RuntimeError(
                "Model has not been trained."
            )

        features = self.prepare_features(
            dataframe
        )

        predictions = self.model.predict(
            features
        )

        # Traffic demand cannot be negative.

        return np.maximum(
            predictions.astype(np.float64),
            0.0
        )

    def evaluate(self, dataframe):
        """
        Evaluate forecasting performance.
        """

        predictions = self.predict(dataframe)

        return evaluate_forecast(
            dataframe[TARGET_COLUMN],
            predictions
        )

    def feature_importance(self):
        """
        Return ranked model feature importance.
        """

        if not self.is_fitted:
            raise RuntimeError(
                "Model has not been trained."
            )

        importance = pd.DataFrame({
            "feature": self.feature_columns,
            "importance":
                self.model.feature_importances_
        })

        return importance.sort_values(
            "importance",
            ascending=False
        ).reset_index(drop=True)

    def save(self, output_dir):
        """
        Save the trained model and its metadata.
        """

        if not self.is_fitted:
            raise RuntimeError(
                "Model has not been trained."
            )

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.model.save_model(
            str(output_dir / "xgboost_model.json")
        )

        metadata = {
            "feature_columns":
                self.feature_columns,

            "parameters":
                self.parameters,

            "best_iteration":
                int(self.model.best_iteration),

            "best_score":
                float(self.model.best_score),

            "forecast_horizon_minutes": 15,

            "target_column": TARGET_COLUMN
        }

        with (
            output_dir / "metadata.json"
        ).open("w") as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

    @classmethod
    def load(cls, output_dir):
        """
        Restore a previously trained forecasting model.
        """

        output_dir = Path(output_dir)

        with (
            output_dir / "metadata.json"
        ).open("r") as file:

            metadata = json.load(file)

        forecaster = cls(
            feature_columns=metadata[
                "feature_columns"
            ],
            parameters=metadata[
                "parameters"
            ]
        )

        forecaster.model.load_model(
            str(output_dir / "xgboost_model.json")
        )

        forecaster.is_fitted = True

        return forecaster