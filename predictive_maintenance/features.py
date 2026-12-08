from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DATA_PATH = Path("data/raw/ai4i2020.csv")
PROCESSED_DATA_DIR = Path("data/processed")

RANDOM_STATE = 42

FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

TARGET = "Machine failure"


def select_features(df):
    """Select the input features and target variable."""
    return df[FEATURES + [TARGET]].copy()


def split_dataset(df):
    """Create stratified training, validation and test sets."""
    train, temp = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df[TARGET],
    )

    val, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp[TARGET],
    )

    return train, val, test


def main():
    # Load the original dataset
    df = pd.read_csv(RAW_DATA_PATH)

    # Select relevant features and target
    df = select_features(df)

    # Split the dataset
    train, val, test = split_dataset(df)

    # Create output directory
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save processed datasets
    train.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    val.to_csv(PROCESSED_DATA_DIR / "val.csv", index=False)
    test.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)

    # Display information about each dataset
    for name, dataset in [
        ("Training", train),
        ("Validation", val),
        ("Test", test),
    ]:
        print(f"\n{name} dataset")
        print("Shape:", dataset.shape)
        print("Class distribution:")
        print(dataset[TARGET].value_counts())
        print("Class percentages:")
        print(dataset[TARGET].value_counts(normalize=True) * 100)

    print("\nData preparation completed successfully")


if __name__ == "__main__":
    main()
