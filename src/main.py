import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.data.save_processed import save_processed_data
from src.utils.config import Config


def main():
    config = Config()

    loader = DataLoader(
        config.get("data", "raw_path")
    )

    df = loader.load()

    preprocessor = DataPreprocessor(
        test_size=config.get("model", "test_size"),
        random_state=config.get("project", "random_state"),
    )

    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)

    preprocessor.save_pipeline(
        "models/preprocessing_pipeline.pkl"
    )

    save_processed_data(
        X_train,
        X_test,
        y_train,
        y_test,
        config.get("data", "processed_path"),
    )

    print("Training samples :", X_train.shape)
    print("Testing samples  :", X_test.shape)


if __name__ == "__main__":
    main()