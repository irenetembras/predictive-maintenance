import great_expectations as gx
import pandas as pd
import pytest

from predictive_maintenance.validate_data import create_expectation_suite


@pytest.fixture
def valid_data():
    """Create a small dataset with valid values."""
    return pd.DataFrame(
        {
            "Type": ["L", "M", "H"],
            "Air temperature": [300.0, 301.0, 302.0],
            "Process temperature": [310.0, 311.0, 312.0],
            "Rotational speed": [1500, 1600, 1700],
            "Torque": [40.0, 45.0, 50.0],
            "Tool wear": [20, 50, 100],
            "Machine failure": [0, 0, 1],
        }
    )


@pytest.fixture
def validation_definition():
    """Configure Great Expectations for testing."""

    context = gx.get_context(mode="ephemeral")

    source = context.data_sources.add_pandas(name="test_source")

    asset = source.add_dataframe_asset(name="test_dataset")

    batch_definition = asset.add_batch_definition_whole_dataframe("test_batch")

    suite = create_expectation_suite(context)

    return context.validation_definitions.add(
        gx.ValidationDefinition(
            name="test_validation",
            data=batch_definition,
            suite=suite,
        )
    )


def test_valid_data(validation_definition, valid_data):
    result = validation_definition.run(batch_parameters={"dataframe": valid_data})

    assert result.success


@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("Type", "UNKNOWN"),
        ("Machine failure", 2),
        ("Torque", -10.0),
        ("Air temperature", None),
    ],
)
def test_invalid_data(
    validation_definition,
    valid_data,
    column,
    invalid_value,
):
    valid_data.loc[0, column] = invalid_value

    result = validation_definition.run(batch_parameters={"dataframe": valid_data})

    assert not result.success


def test_missing_column(validation_definition, valid_data):
    invalid_data = valid_data.drop(columns=["Torque"])

    result = validation_definition.run(batch_parameters={"dataframe": invalid_data})

    assert not result.success


def test_invalid_column_type(validation_definition, valid_data):
    invalid_data = valid_data.copy()

    invalid_data["Rotational speed"] = invalid_data["Rotational speed"].astype(float)

    result = validation_definition.run(batch_parameters={"dataframe": invalid_data})

    assert not result.success
