import asyncio
import sys

from mcp import Client, StdioServerParameters

VALID_INPUT = {
    "machine_type": "L",
    "air_temperature": 300.0,
    "process_temperature": 310.0,
    "rotational_speed": 1500,
    "torque": 40.0,
    "tool_wear": 20,
}


def server_parameters():
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "predictive_maintenance.mcp_server"],
    )


def test_mcp_list_tools():
    async def run():
        async with Client(server_parameters()) as client:
            result = await client.list_tools()

            names = [tool.name for tool in result.tools]

            assert "predict_machine_failure" in names

    asyncio.run(run())


def test_mcp_normal_prediction():
    async def run():
        async with Client(server_parameters()) as client:
            result = await client.call_tool(
                "predict_machine_failure",
                VALID_INPUT,
            )

            assert not result.is_error

            prediction = result.structured_content

            assert prediction["prediction"] == 0
            assert prediction["label"] == "No failure"
            assert 0 <= prediction["failure_probability"] <= 1

    asyncio.run(run())


def test_mcp_failure_prediction():
    async def run():
        payload = {
            **VALID_INPUT,
            "rotational_speed": 1250,
            "torque": 65.0,
            "tool_wear": 190,
        }

        async with Client(server_parameters()) as client:
            result = await client.call_tool(
                "predict_machine_failure",
                payload,
            )

            assert not result.is_error

            prediction = result.structured_content

            assert prediction["prediction"] == 1
            assert prediction["label"] == "Failure"
            assert 0 <= prediction["failure_probability"] <= 1

    asyncio.run(run())


def test_mcp_invalid_input():
    async def run():
        payload = {
            **VALID_INPUT,
            "torque": -10.0,
        }

        async with Client(server_parameters()) as client:
            result = await client.call_tool(
                "predict_machine_failure",
                payload,
            )

            assert result.is_error

    asyncio.run(run())
