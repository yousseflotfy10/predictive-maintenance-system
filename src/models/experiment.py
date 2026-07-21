from pathlib import Path

import pandas as pd

from src.models.evaluate import Evaluator
from src.models.model_factory import ModelFactory
from src.models.train import Trainer
from src.models.tuning import ModelTuner


class ExperimentRunner:

    def __init__(self):
        self.tuner = ModelTuner()
        self.trainer = Trainer()
        self.evaluator = Evaluator()

    def run(
        self,
        model_names,
        X_train,
        y_train,
        X_test,
        y_test,
    ):
        results = []

        for model_name in model_names:

            print(f"\nTraining {model_name}...")

            model = ModelFactory.create(
                model_name
            )

            model = self.tuner.tune(
                model_name=model_name,
                model=model,
                X_train=X_train,
                y_train=y_train,
            )

            trained_model = self.trainer.train(
                model=model,
                X_train=X_train,
                y_train=y_train,
            )

            metrics = self.evaluator.evaluate(
                model=trained_model,
                model_name=model_name,
                X_test=X_test,
                y_test=y_test,
            )

            metrics["model"] = model_name

            results.append(metrics)

            print(
                f"{model_name} completed."
            )

        leaderboard = pd.DataFrame(results)

        leaderboard = leaderboard[
            [
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
            ]
        ]

        leaderboard = leaderboard.sort_values(
            by="f1",
            ascending=False,
        )

        Path("reports").mkdir(
            exist_ok=True
        )

        leaderboard.to_csv(
            "reports/model_comparison.csv",
            index=False,
        )

        return leaderboard