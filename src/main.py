from data.loader import DataLoader


def main():
    loader = DataLoader("data/raw/ai4i2020.csv")

    df = loader.load()

    print(df.head())

    print()

    print(df.shape)

    print()

    print(df.columns)

    print()

    print(df.isnull().sum())

    print()

    print(df["Machine failure"].value_counts())

if __name__ == "__main__":
    main()