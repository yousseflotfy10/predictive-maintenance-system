from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X["Temperature Difference"] = (
            X["Process temperature [K]"]
            - X["Air temperature [K]"]
        )

        X["Power Index"] = (
            X["Torque [Nm]"]
            * X["Rotational speed [rpm]"]
        )

        X["Temperature Ratio"] = (
            X["Process temperature [K]"]
            / X["Air temperature [K]"]
        )

        X["Wear per Torque"] = (
            X["Tool wear [min]"]
            / (X["Torque [Nm]"] + 1e-6)
        )

        X["Stress Index"] = (
            X["Torque [Nm]"]
            * X["Temperature Difference"]
        )

        X["RPM per Torque"] = (
            X["Rotational speed [rpm]"]
            / (X["Torque [Nm]"] + 1e-6)
        )

        X["Wear Rate"] = (
            X["Tool wear [min]"]
            / (X["Rotational speed [rpm]"] + 1e-6)
        )

        X["Energy Index"] = (
            X["Process temperature [K]"]
            * X["Torque [Nm]"]
        )

        return X