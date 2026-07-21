import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.data.save_processed import save_processed_data
from src.models.experiment import ExperimentRunner
from src.utils.config import Config


def main():
    # Load configuration
    config = Config()

    # Load dataset
    loader = DataLoader(
        config.get("data", "raw_path")
    )

    df = loader.load()

    print(f"Dataset loaded successfully: {df.shape}")

    # Preprocess data
    preprocessor = DataPreprocessor(
        test_size=config.get("model", "test_size"),
        random_state=config.get("project", "random_state"),
    )

    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)

    print(f"Training samples : {X_train.shape}")
    print(f"Testing samples  : {X_test.shape}")

    # Save preprocessing pipeline
    preprocessor.save_pipeline(
        "models/preprocessing_pipeline.pkl"
    )

    # Save processed datasets
    save_processed_data(
        X_train,
        X_test,
        y_train,
        y_test,
        config.get("data", "processed_path"),
    )

    # Run experiments
    runner = ExperimentRunner()

    leaderboard = runner.run(
    model_names=[
        "logistic",
        "tree",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
    ],
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    )

    print("\n==============================")
    print("Model Leaderboard")
    print("==============================")
    print(leaderboard)


if __name__ == "__main__":
    main()