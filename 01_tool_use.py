"""
01_tool_use.py
--------------
Goal: understand how Claude calls a tool you define.

The loop is the whole lesson:
  1. You send a user message plus a list of tool definitions.
  2. If the model wants data, it stops with stop_reason == "tool_use" and tells
     you which tool to run and with what arguments.
  3. You run the tool yourself, send the result back, and the model continues.
  4. When it has enough, it returns a normal text answer.

This is the same pattern that powers the text-to-SQL agent in Project 2,
where the "tool" becomes "run this SQL against the warehouse".

Run:  uv run 01_tool_use.py
"""

import json

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment
MODEL = "claude-sonnet-4-6"  # cheap and capable for dev; swap if you like

# --- 1. Define the tool (a JSON schema the model can read) ---------------------
tools = [
    {
        "name": "get_spot_price",
        "description": "Get the current electricity spot price for a New Zealand "
        "region in NZD per MWh.",
        "input_schema": {
            "type": "object",
            "properties": {
                "region": {
                    "type": "string",
                    "description": "Region name, e.g. 'Auckland'",
                }
            },
            "required": ["region"],
        },
    }
]

# --- A pretend data source. In Project 2 this becomes a real SQL query. --------
PRICES = {"auckland": 142.50, "wellington": 138.10, "christchurch": 129.75}


def get_spot_price(region: str) -> dict:
    price = PRICES.get(region.lower())
    if price is None:
        return {"error": f"No price available for region '{region}'."}
    return {"region": region, "price_nzd_per_mwh": price}


# --- 2. The agent loop ---------------------------------------------------------
def run(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]

    while True:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            tools=tools,
            messages=messages,
        )

        # No tool requested means we have the final answer.
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")

        # Record the assistant turn (it contains the tool_use request blocks).
        messages.append({"role": "assistant", "content": resp.content})

        # Run every tool the model asked for and collect the results.
        tool_results = []
        for block in resp.content:
            if block.type == "tool_use":
                if block.name == "get_spot_price":
                    result = get_spot_price(**block.input)
                else:
                    result = {"error": f"Unknown tool: {block.name}"}
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    }
                )

        # Feed the results back as the next user turn and loop.
        messages.append({"role": "user", "content": tool_results})


if __name__ == "__main__":
    question = "What's the spot price in Auckland, and is it higher than in Christchurch?"
    print(f"Q: {question}\n")
    print(f"A: {run(question)}")
