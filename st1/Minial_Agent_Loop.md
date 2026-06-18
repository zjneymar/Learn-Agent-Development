# LLM 工具调用与结构化输出

基于 DeepSeek API（OpenAI 兼容接口）的工具调用（Function Calling）与结构化 JSON 输出实践。

## 核心概念

### 工具调用三要素

| 术语                            | 含义                                 | 谁产生   |
| :------------------------------ | :----------------------------------- | :------- |
| **工具定义**（Tool definition） | 告诉 AI "有哪些工具可用、参数是什么" | 你的程序 |
| **工具调用**（Tool call）       | AI 发出的"请帮我执行某函数"的请求    | AI 模型  |
| **工具输出**（Tool output）     | 你的代码执行工具后返回的结果         | 你的程序 |

### 执行流程

```
你定义 tools → 发送 messages → 模型返回 tool_calls → 你执行函数 → 结果回传模型
```

## 工具类型

| 类型                     | 说明                                 | 示例                             |
| :----------------------- | :----------------------------------- | :------------------------------- |
| **函数工具**（Function） | JSON Schema 定义，结构化参数，最常用 | `get_weather(location: str)`     |
| **自定义工具**（Custom） | 自由文本输入输出，无 JSON 约束       | 任意文本处理                     |
| **内置工具**（Built-in） | 平台自带能力（搜索、代码执行等）     | `web_search`、`code_interpreter` |

## 工具定义示例

```python
tools = [{
    "type": "function",
    "function": {
        "name": "extract_info",
        "description": "提取用户信息",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "姓名"},
                "age":  {"type": "integer", "description": "年龄"},
                "city": {"type": "string", "description": "居住城市"},
            },
            "required": ["name", "age", "city"],
        },
    },
}]
```

> ⚠️ 注意：`name`、`description`、`parameters` 必须包在 `"function": {}` 内部，否则 API 报 400 错误。

## 工具选择模式

`tool_choice` 控制模型如何选择工具：

| 值                                                  | 行为                     |
| :-------------------------------------------------- | :----------------------- |
| `"auto"`（默认）                                    | 模型自行决定是否调用工具 |
| `"none"`                                            | 禁止调用工具，只生成文本 |
| `"required"`                                        | 必须调用某个工具         |
| `{"type": "function", "function": {"name": "xxx"}}` | 强制调用指定函数         |

## 结构化输出方法对比

| 方法                 | 实现方式                  | 可靠性 | 字段约束                     | 适用场景           |
| :------------------- | :------------------------ | :----- | :--------------------------- | :----------------- |
| **提示工程**         | 改提示词引导模型输出      | 低     | 无                           | 快速验证、概念测试 |
| **response_format**  | `{"type": "json_object"}` | 中     | 仅保证合法 JSON，不约束字段  | 只需纯 JSON 格式   |
| **函数调用**（推荐） | `tools` + `tool_choice`   | 高     | JSON Schema 定义类型、必填等 | 生产环境、数据提取 |
| **正则兜底**         | 正则匹配 + `json.loads()` | 中     | 无                           | 异常容错、后处理   |

### 总结

| 需求             | 推荐方案          |
| :--------------- | :---------------- |
| 快速测试         | 提示工程          |
| 只要 JSON 格式   | `response_format` |
| 生产级结构化数据 | **函数调用**      |
| 输出异常兜底     | 正则提取          |

---

# Agent Loop 实战拆解

基于 `demo01.py` 的 `run_agent_loop`，拆解三个核心任务。

## 任务 4：解析 Tool Call

模型返回的数据路径：

```
response → .choices[0].message → .tool_calls[]
                                       └─ .function
                                            ├─ .name       (函数名)
                                            └─ .arguments  (JSON 字符串)
```

要点：
- 一次响应可能返回多个 tool_call，需要遍历
- `arguments` 是 JSON 字符串，需解析为 dict
- 解析可能失败，catch 后 `continue` 跳过，不要阻断整个循环

## 任务 5：执行工具并回传

三步走：

1. **查表** — 用字典 `{"工具名": Python函数}` 根据 `func_name` 找到对应函数
2. **执行** — 把参数字典传入函数；失败时把错误信息作为 result（不中断循环）
3. **回传** — 以 `{"role": "tool", "tool_call_id": ..., "content": result}` 格式追加到 messages

数据回环：`发 messages → 模型返 tool_calls → 执行函数 → 结果拼回 messages → 下一轮发送`

## 任务 6：安全控制

### 最大步数

`for i in range(max_steps)` 限制循环轮次，防止模型反复调工具不停。

### 超时

记录开始时间，每轮循环检查是否超时。建议额外给 `create()` 加 `timeout` 参数，在 API 调用层面兜底。

### 三层错误处理

| 层级 | 捕获内容 | 策略 | 原因 |
|------|----------|------|------|
| API 调用 | 网络/服务端错误 | 直接 return | 不可恢复 |
| JSON 解析 | 模型输出非法 JSON | continue 跳过 | 不影响其他 tool_call |
| 工具执行 | 函数运行异常 | 错误信息喂回模型 | 让模型看到错误后自我纠正 |

### 完整时序

```
第1轮: 超时检查 → API 调用(read_file) → 解析 tool_call → 执行 → 结果回传
第2轮: 超时检查 → API 调用(calculator) → 解析 tool_call → 执行 → 结果回传
第3轮: 超时检查 → API 调用 → 无 tool_calls → return 最终回答
```

