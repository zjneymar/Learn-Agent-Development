import json
import math
import os
import time

from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


def calculator(expression: str) -> str:
    safe_dict = {}
    for k, v in math.__dict__.items():
        if not k.startswith("__"):
            safe_dict[k] = v
    safe_dict["abs"] = abs

    try:
        result = eval(expression, {"__builtins__": {}}, safe_dict)
        return str(result)
    except Exception as e:
        return f"计算错误:{e}"


def read_file(file_path: str) -> str:
    # 安全地读取本地文本文件（仅限沙箱目录内）
    # 相对路径基于 BASE_DIR 解析，而非 CWD
    if not os.path.isabs(file_path):
        abs_path = os.path.abspath(os.path.join(BASE_DIR, file_path))
    else:
        abs_path = os.path.abspath(file_path)
    if not abs_path.startswith(BASE_DIR):
        return f"错误：只能读取 {BASE_DIR} 目录下的文件，禁止读取 {abs_path}"
    try:
        with open(abs_path, "r", encoding="utf-8") as f:
            content = f.read()
        # 如果文件太大，可以截断，防止撑爆上下文（这里先不截断，后续可以加）
        return content
    except FileNotFoundError:
        return f"错误：文件 '{file_path}' 未找到"
    except PermissionError:
        return f"错误：没有权限读取 '{file_path}'"
    except UnicodeDecodeError:
        return f"错误：'{file_path}' 不是文本文件（或编码不是 UTF-8）"
    except Exception as e:
        return f"读取文件时出错：{e}"


tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算器计算数值",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "完整的数学表达式,例如10+12",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取本地文本文件的内容。支持相对路径和绝对路径，但只能读取当前项目文件夹内的文件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "文件路径，例如 'data.txt' 或 './notes/readme.md",
                    },
                },
                "required": ["file_path"],
            },
        },
    },
]

available_functions = {
    "calculator": calculator,
    "read_file": read_file,
}


def run_agent_loop(user_input: str, max_steps: int = 5, timeout: int = 60):
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个助手。严格遵守以下规则：\n"
                "1. 所有数学计算必须调用 calculator 工具，禁止自己心算\n"
                "2. 读取文件内容后，如果包含数学表达式，必须调用 calculator 计算\n"
                "3. 不要跳过工具调用直接给答案"
            ),
        },
        {"role": "user", "content": user_input},
    ]
    start_time = time.time()
    for i in range(max_steps):
        print(f"循环第{i + 1}轮：")
        elapsed = time.time() - start_time
        if elapsed > timeout:
            return f"超时错误,已超过最大时长:{timeout}"
        try:
            response = client.chat.completions.create(
                model="deepseek-v4-pro",
                messages=messages,
                tools=tools,
                tool_choice="auto",
                stream=False,
                reasoning_effort="high",
                extra_body={"thinking": {"type": "disabled"}},
                timeout=timeout,
            )
        except Exception as e:
            return f"调用API错误:{e}"

        # 追加历史记录
        msg = response.choices[0].message
        messages.append(msg)

        # 检查是否有工具调用
        if msg.tool_calls:
            # 执行工具调用
            print("检测到工具调用")
            for tool_call in msg.tool_calls:
                func_name = tool_call.function.name
                arg_str = tool_call.function.arguments

                try:
                    args_dict = json.loads(arg_str)
                except json.JSONDecodeError as e:
                    print(f"解析错误:{e}")
                    continue

                print(f"   -> 调用 {func_name}，参数 {args_dict}")
                func = available_functions.get(func_name)
                if func is None:
                    result = f"错误:未找到函数:{func_name}"
                else:
                    try:
                        result = func(**args_dict)
                    except Exception as e:
                        result = f"工具调用时出错:{e}"

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )
        else:
            # 无工具调用,返回数据
            return msg.content

    # 达到最大步数返回
    return f"达到最大步数 {max_steps}，强制停止。"


# 主程序
if __name__ == "__main__":
    answer = run_agent_loop("读取本地22.txt文件里的内容,回答里面的问题")
    print(answer)
