from pathlib import Path
import pandas as pd


class DataLoader:
    def __init__(self, data_path):
        self.data_path = Path(data_path)

    def load(self):
        return pd.read_csv(self.data_path)


if __name__ == "__main__":
    loader = DataLoader("data/raw/ai4i2020.csv")
    df = loader.load()

    print(df.head())