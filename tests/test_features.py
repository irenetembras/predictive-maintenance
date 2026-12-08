import pandas as pd
import pytest

from predictive_maintenance.features import select_features, split_dataset


@pytest.fixture
def sample_dataset():
    """Create a small synthetic dataset for testing."""
    return pd.DataFrame(
        {
            "UID": range(100),
            "Type": ["M"] * 100,
            "Air temperature": [300.0] * 100,
            "Process temperature": [310.0] * 100,
            "Rotational speed": [1500] * 100,
            "Torque": [40.0] * 100,
            "Tool wear": range(100),
            "Machine failure": [0] * 80 + [1] * 20,
            "TWF": [0] * 100,
            "HDF": [0] * 100,
            "PWF": [0] * 100,
            "OSF": [0] * 100,
            "RNF": [0] * 100,
        }
    )


def test_select_features(sample_dataset):
    result = select_features(sample_dataset)

    expected_columns = [
        "Type",
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
        "Machine failure",
    ]

    assert list(result.columns) == expected_columns
    assert len(result) == len(sample_dataset)


def test_split_sizes(sample_dataset):
    df = select_features(sample_dataset)
    train, val, test = split_dataset(df)

    assert len(train) == 70
    assert len(val) == 15
    assert len(test) == 15


def test_no_data_overlap(sample_dataset):
    df = select_features(sample_dataset)
    train, val, test = split_dataset(df)

    assert set(train.index).isdisjoint(val.index)
    assert set(train.index).isdisjoint(test.index)
    assert set(val.index).isdisjoint(test.index)

    assert set(train.index) | set(val.index) | set(test.index) == set(df.index)


def test_stratified_split(sample_dataset):
    df = select_features(sample_dataset)
    train, val, test = split_dataset(df)

    original_ratio = df["Machine failure"].mean()

    for dataset in [train, val, test]:
        ratio = dataset["Machine failure"].mean()
        assert ratio == pytest.approx(original_ratio, abs=0.01)


def test_split_reproducibility(sample_dataset):
    df = select_features(sample_dataset)

    first_split = split_dataset(df)
    second_split = split_dataset(df)

    for first, second in zip(first_split, second_split):
        pd.testing.assert_frame_equal(first, second)
