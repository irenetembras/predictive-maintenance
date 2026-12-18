from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MachineInput(BaseModel):
    """Machine operating conditions."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    machine_type: Literal["L", "M", "H"]

    air_temperature: float = Field(ge=280, le=320)
    process_temperature: float = Field(ge=290, le=330)
    rotational_speed: int = Field(ge=1, le=4000)
    torque: float = Field(ge=0, le=100)
    tool_wear: int = Field(ge=0, le=300)


class PredictionOutput(BaseModel):
    """Machine failure prediction result."""

    prediction: Literal[0, 1]
    failure_probability: float = Field(ge=0, le=1)
    label: Literal["Failure", "No failure"]
