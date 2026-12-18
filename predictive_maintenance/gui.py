import gradio as gr
from pydantic import ValidationError

from predictive_maintenance.modeling.predict import predict_failure
from predictive_maintenance.schemas import MachineInput


def predict_from_gui(
    machine_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear,
):
    """Validate GUI inputs and predict machine failure."""

    try:
        data = MachineInput(
            machine_type=machine_type,
            air_temperature=air_temperature,
            process_temperature=process_temperature,
            rotational_speed=rotational_speed,
            torque=torque,
            tool_wear=tool_wear,
        )
    except ValidationError as exc:
        raise gr.Error("Invalid machine input.") from exc

    result = predict_failure(**data.model_dump())

    return (
        result["label"],
        result["failure_probability"] * 100,
    )


demo = gr.Interface(
    fn=predict_from_gui,
    inputs=[
        gr.Dropdown(
            choices=["L", "M", "H"],
            value="L",
            label="Product quality type",
        ),
        gr.Slider(
            minimum=280,
            maximum=320,
            value=300,
            step=0.1,
            label="Air temperature (K)",
        ),
        gr.Slider(
            minimum=290,
            maximum=330,
            value=310,
            step=0.1,
            label="Process temperature (K)",
        ),
        gr.Slider(
            minimum=1,
            maximum=4000,
            value=1500,
            step=1,
            label="Rotational speed (rpm)",
        ),
        gr.Slider(
            minimum=0,
            maximum=100,
            value=40,
            step=0.1,
            label="Torque (Nm)",
        ),
        gr.Slider(
            minimum=0,
            maximum=300,
            value=20,
            step=1,
            label="Tool wear (min)",
        ),
    ],
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Number(label="Estimated failure probability (%)"),
    ],
    title="Predictive Maintenance System",
    description=(
        "Enter machine operating conditions to predict the estimated risk of machine failure."
    ),
    article=(
        "Academic MLOps project using the AI4I 2020 dataset. "
        "Probabilities are not calibrated. "
        "Not intended for safety-critical industrial decisions."
    ),
    examples=[
        ["L", 300, 310, 1500, 40, 20],
        ["L", 300, 310, 1250, 65, 190],
        ["L", 300, 310, 2500, 12, 20],
    ],
)
