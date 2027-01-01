import argparse
import json
import os

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolUnionParam,
    ChatCompletionUserMessageParam,
)

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

MODEL = os.getenv("OPENROUTER_MODEL", default="anthropic/claude-haiku-4.5")


def execute_tool(name: str, arguments: str) -> str:
    try:
        tool_args = json.loads(arguments)
    except json.JSONDecodeError as e:
        return f"Error: invalid JSON arguments: {e}"

    if not isinstance(tool_args, dict):
        return "Error: tool arguments must be a JSON object"

    if name == "Read":
        file_path = tool_args.get("file_path")
        if not isinstance(file_path, str):
            return "Error: missing or invalid 'file_path' argument"
        try:
            with open(file_path) as f:
                return f.read()
        except (OSError, UnicodeDecodeError) as e:
            return f"Error reading '{file_path}': {e}"

    if name == "Write":
        file_path = tool_args.get("file_path")
        content = tool_args.get("content")
        if not isinstance(file_path, str):
            return "Error: missing or invalid 'file_path' argument"
        if not isinstance(content, str):
            return "Error: missing or invalid 'content' argument"
        try:
            parent = os.path.dirname(file_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(file_path, "w") as f:
                f.write(content)
            return f"Successfully wrote to '{file_path}'"
        except (OSError, UnicodeEncodeError) as e:
            return f"Error writing '{file_path}: {e}'"

    return f"Error: unknown tool '{name}'"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. CodeCrafters sets it when you run `codecrafters test` or `codecrafters submit`. To run your program directly, set it to your own OpenRouter key."
        )

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    user_message: ChatCompletionUserMessageParam = {"role": "user", "content": args.p}

    messages: list[ChatCompletionMessageParam] = [user_message]

    read_tool: ChatCompletionFunctionToolParam = {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    },
                },
                "required": ["file_path"],
            },
        },
    }

    write_tool: ChatCompletionFunctionToolParam = {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file",
                    },
                },
                "required": ["file_path", "content"],
            },
        },
    }

    tools: list[ChatCompletionToolUnionParam] = [read_tool, write_tool]

    while True:
        chat = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
        )

        if not chat.choices:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message

        # No tool calls (None or []) -> final response
        if not message.tool_calls:
            if message.content:
                print(message.content)
            break

        assistant_tool_calls: list[ChatCompletionMessageFunctionToolCallParam] = []
        tool_messages: list[ChatCompletionToolMessageParam] = []

        for tool_call in message.tool_calls:
            if tool_call.type != "function":
                continue

            assistant_tool_calls.append(
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
            )

            result = execute_tool(
                tool_call.function.name,
                tool_call.function.arguments,
            )
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

        assistant_message: ChatCompletionAssistantMessageParam = {
            "role": "assistant",
            "content": message.content,
            "tool_calls": assistant_tool_calls,
        }
        messages.append(assistant_message)
        messages.extend(tool_messages)


if __name__ == "__main__":
    main()
