import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data.feature_engineering import FeatureEngineer

def test_temperature_difference():
    df = pd.DataFrame(
        {
            "Air temperature [K]": [300],
            "Process temperature [K]": [310],
            "Rotational speed [rpm]": [1500],
            "Torque [Nm]": [40],
            "Tool wear [min]": [100],
            "Type": ["L"],
        }
    )

    transformer = FeatureEngineer()

    result = transformer.transform(df)

    assert result["Temperature Difference"].iloc[0] == 10