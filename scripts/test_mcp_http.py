import asyncio
import os

from mcp import Client


async def main():
    async with Client(os.getenv("MCP_URL", "http://127.0.0.1:8000/mcp")) as client:
        tools = await client.list_tools()

        print("Available tools:")
        for tool in tools.tools:
            print(tool.name)

        result = await client.call_tool(
            "predict_machine_failure",
            {
                "machine_type": "L",
                "air_temperature": 300.0,
                "process_temperature": 310.0,
                "rotational_speed": 1250,
                "torque": 65.0,
                "tool_wear": 190,
            },
        )

        assert not result.is_error

        print("\nPrediction:")
        print(result.structured_content)


if __name__ == "__main__":
    asyncio.run(main())