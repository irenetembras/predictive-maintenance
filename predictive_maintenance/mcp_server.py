from typing import Literal

from mcp.server import MCPServer

from predictive_maintenance.modeling.predict import predict_failure
from predictive_maintenance.schemas import MachineInput, PredictionOutput

mcp = MCPServer("Predictive Maintenance")


@mcp.tool()
def predict_machine_failure(
    machine_type: Literal["L", "M", "H"],
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
) -> PredictionOutput:
    """Predict machine failure using industrial sensor measurements.

    Args:
        machine_type: Product quality type (L, M or H).
        air_temperature: Air temperature in Kelvin.
        process_temperature: Process temperature in Kelvin.
        rotational_speed: Rotational speed in rpm.
        torque: Torque in Nm.
        tool_wear: Tool wear in minutes.

    Returns:
        Predicted class, estimated failure probability and label.
        The model is experimental and must not be used as the
        sole basis for safety-critical decisions.
    """
    data = MachineInput(
        machine_type=machine_type,
        air_temperature=air_temperature,
        process_temperature=process_temperature,
        rotational_speed=rotational_speed,
        torque=torque,
        tool_wear=tool_wear,
    )

    result = predict_failure(**data.model_dump())

    return PredictionOutput(**result)


if __name__ == "__main__":
    mcp.run()
