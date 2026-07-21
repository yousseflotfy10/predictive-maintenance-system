from sklearn.model_selection import RandomizedSearchCV

from src.models.params import (
    RANDOM_FOREST_PARAMS,
    XGBOOST_PARAMS,
    LIGHTGBM_PARAMS,
    CATBOOST_PARAMS,
)


class ModelTuner:

    PARAMS = {
        "random_forest": RANDOM_FOREST_PARAMS,
        "xgboost": XGBOOST_PARAMS,
        "lightgbm": LIGHTGBM_PARAMS,
        "catboost": CATBOOST_PARAMS,
    }

    def tune(
        self,
        model_name,
        model,
        X_train,
        y_train,
        scoring="f1",
    ):

        if model_name not in self.PARAMS:
            return model

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=self.PARAMS[model_name],
            n_iter=10,
            cv=5,
            scoring=scoring,
            random_state=42,
            n_jobs=-1,
        )

        search.fit(
            X_train,
            y_train,
        )

        print(
            f"\nBest parameters for {model_name}:"
        )

        print(search.best_params_)

        return search.best_estimator_