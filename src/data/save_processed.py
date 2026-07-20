from pathlib import Path

import pandas as pd


def save_processed_data(
    X_train,
    X_test,
    y_train,
    y_test,
    output_dir,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(X_train).to_csv(
        output_dir / "X_train.csv",
        index=False,
    )

    pd.DataFrame(X_test).to_csv(
        output_dir / "X_test.csv",
        index=False,
    )

    y_train.to_csv(
        output_dir / "y_train.csv",
        index=False,
    )

    y_test.to_csv(
        output_dir / "y_test.csv",
        index=False,
    )