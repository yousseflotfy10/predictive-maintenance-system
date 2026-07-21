from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


class ModelFactory:

    @staticmethod
    def create(name):

        models = {

            "logistic": LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),

            "tree": DecisionTreeClassifier(
                random_state=42,
                max_depth=8,
            ),

            "random_forest": RandomForestClassifier(
                random_state=42,
            ),

            "xgboost": XGBClassifier(
                random_state=42,
                eval_metric="logloss",
                use_label_encoder=False,
            ),

            "lightgbm": LGBMClassifier(
                random_state=42,
                verbose=-1,
            ),

            "catboost": CatBoostClassifier(
                random_state=42,
                verbose=False,
            ),
        }

        if name not in models:
            raise ValueError(f"{name} is not supported.")

        return models[name]