
from pathlib import Path

from ucimlrepo import fetch_ucirepo


def main():
    # Download the dataset from UCI
    dataset = fetch_ucirepo(id=601)
    df = dataset.data.original

    # Create the output directory
    output_path = Path("data/raw/ai4i2020.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save the original dataset
    df.to_csv(output_path, index=False)

    # Display dataset information
    print("Dataset downloaded successfully")
    print("Dataset shape:", df.shape)
    print("\nFirst five rows:")
    print(df.head())
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nClass distribution:")
    print(df["Machine failure"].value_counts())


if __name__ == "__main__":
    main()
