import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

from src.models.metrics import Metrics


class Evaluator:

    def __init__(
        self,
        metrics_dir="models/metrics",
        checkpoints_dir="models/checkpoints",
        reports_dir="reports",
    ):
        self.metrics_dir = Path(metrics_dir)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.reports_dir = Path(reports_dir)

        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        model,
        model_name,
        X_test,
        y_test,
    ):
        y_pred = model.predict(X_test)

        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = Metrics.calculate(
            y_true=y_test,
            y_pred=y_pred,
            y_prob=y_prob,
        )

        self._save_metrics(
            metrics,
            model_name,
        )

        self._save_model(
            model,
            model_name,
        )

        self._save_roc_curve(
            model,
            X_test,
            y_test,
            model_name,
        )

        self._save_pr_curve(
            model,
            X_test,
            y_test,
            model_name,
        )

        return metrics

    def _save_metrics(
        self,
        metrics,
        model_name,
    ):
        output_file = (
            self.metrics_dir /
            f"{model_name}_metrics.json"
        )

        with open(output_file, "w") as file:
            json.dump(
                metrics,
                file,
                indent=4,
            )

    def _save_model(
        self,
        model,
        model_name,
    ):
        output_file = (
            self.checkpoints_dir /
            f"{model_name}.pkl"
        )

        joblib.dump(
            model,
            output_file,
        )

    def _save_roc_curve(
        self,
        model,
        X_test,
        y_test,
        model_name,
    ):
        RocCurveDisplay.from_estimator(
            model,
            X_test,
            y_test,
        )

        plt.tight_layout()

        plt.savefig(
            self.reports_dir /
            f"{model_name}_roc_curve.png"
        )

        plt.close()

    def _save_pr_curve(
        self,
        model,
        X_test,
        y_test,
        model_name,
    ):
        PrecisionRecallDisplay.from_estimator(
            model,
            X_test,
            y_test,
        )

        plt.tight_layout()

        plt.savefig(
            self.reports_dir /
            f"{model_name}_pr_curve.png"
        )

        plt.close()