"""
TinyHarness — Main Entry Point
================================
基于 LangGraph 的最小可运行 Agent Harness demo。

配置：编辑 .env 文件即可，无需改动代码。
支持多 Provider：anthropic / openai / deepseek / kimi / minimax / qwen / glm

架构层级：
  [User Input]
       ↓
  [agent_node]   ← 提示管理（含长期记忆注入）+ 模型推理
       ↓
  [guard_node]   ← 安全守卫（写操作/高危操作拦截）
       ↓
  [tool_node]    ← 工具执行
       ↓
  [agent_node]   ← 继续推理（循环，直到任务完成或达到上限）
       ↓
  [memory]       ← 长期记忆提炼 + 持久化写入 memory.json

用法：
  python harness.py
"""

from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# 连接节点
from langgraph.graph import StateGraph, END

from langgraph.graph.message import add_messages

# 工具节点
from langgraph.prebuilt import ToolNode

from typing_extensions import TypedDict

import config

# 安全守卫
from guard import should_confirm, request_human_approval

# 长期记忆
from memory import extract_and_save_memory, load_memories

# 提示词
from prompts import get_system_prompt

# 工具
from tools import TOOLS


# ──────────────────────────────────────────────────
# State 定义
# ──────────────────────────────────────────────────

class HarnessState(TypedDict):
    # 消息列表，包含用户输入、模型回复、工具调用结果等，按时间顺序排列
    messages: Annotated[list, add_messages]
    # 已执行的步骤数（每次 agent_node 推理完成后 +1）
    step_count: int
    # 安全守卫检查结果：True = 已批准，False = 拒绝（仅 guard_node 输出）
    approved: bool


# ──────────────────────────────────────────────────
# 模型初始化（通过 config.get_llm 按 provider 构建）
# ──────────────────────────────────────────────────

# 构建主模型实例，绑定工具
llm = config.get_llm(config.MAIN_MODEL).bind_tools(TOOLS)


# ──────────────────────────────────────────────────
# Nodes
# ──────────────────────────────────────────────────

# agent_node：负责提示管理和模型推理，每轮对话结束后 step_count +1
def agent_node(state: HarnessState) -> dict:
    """模型推理节点：注入系统提示（含长期记忆）→ 推理 → step_count +1"""
    # 组装系统提示：基础规则 + 长期记忆（如果有）
    system = SystemMessage(content=get_system_prompt())

    messages = [system] + state["messages"]

    print(f"\n[HARNESS] Step {state['step_count'] + 1}/{config.MAX_STEPS} — Agent thinking...")
    response = llm.invoke(messages)

    return {
        "messages": [response],
        "step_count": state["step_count"] + 1,
    }


# guard_node：安全守卫，检查模型的工具调用请求，决定是否批准执行
def guard_node(state: HarnessState) -> dict:
    """安全守卫节点：检查工具调用，写/删操作请求人工确认"""

    # 取最后一条消息（模型最新回复），检查是否有工具调用请求
    last = state["messages"][-1]

    approved = True

    if hasattr(last, "tool_calls") and last.tool_calls:
        for call in last.tool_calls:
            if should_confirm(call["name"], call["args"]):
                approved = request_human_approval(call["name"], call["args"])
                if not approved:
                    break

    return {"approved": approved}

# tool_node：工具执行节点，调用工具并把结果作为消息追加到 state["messages"] 中
tool_node = ToolNode(TOOLS)


# ──────────────────────────────────────────────────
# 路由函数
# ──────────────────────────────────────────────────

# agent_node 之后的路由：如果模型发出了工具调用请求，进入 guard_node；否则直接结束（END）
def route_after_agent(state: HarnessState) -> str:
    if state["step_count"] >= config.MAX_STEPS:
        print(f"\n[HARNESS] ⚠️  Max steps ({config.MAX_STEPS}) reached. Stopping.")
        return END
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "guard"
    return END


def route_after_guard(state: HarnessState) -> str:
    return "tools" if state["approved"] else END


# ──────────────────────────────────────────────────
# 构建图
# ──────────────────────────────────────────────────

# 构建图：定义节点和路由，编译成可执行的 Harness 实例
def build_harness():
    graph = StateGraph(HarnessState)
    graph.add_node("agent", agent_node)
    graph.add_node("guard", guard_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")

    # 确定 agent 下一步的流程：如果有工具调用请求，进入 guard；否则结束
    graph.add_conditional_edges("agent", route_after_agent)

    # 确定 guard 下一步的流程：如果批准，进入工具执行；否则结束
    graph.add_conditional_edges("guard", route_after_guard)

    # tools 执行完后回到 agent 继续推理（循环，直到任务完成或达到上限）
    graph.add_edge("tools", "agent")
    return graph.compile()

# 从 LangChain 消息 content 中提取可打印文本，兼容字符串和分段列表格式。
def message_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return ""

# 最新的非空助手回复文本，用于在每轮结束时展示给用户，兼容不同消息格式。
def latest_assistant_response(messages: list) -> str:
    """Return the latest non-empty assistant text from a message history."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message_text(message.content)
            if content:
                return content
    return "(Task completed — see tool outputs above)"

# 检查消息列表中是否包含任何用户输入（HumanMessage），用于决定是否保存记忆
def has_user_messages(messages: list) -> bool:
    """Check whether the current chat session contains any user turn."""
    return any(isinstance(message, HumanMessage) for message in messages)


# ──────────────────────────────────────────────────
# 主程序
# ──────────────────────────────────────────────────

def main():
    # 验证配置，确保 .env 中的设置正确无误，避免运行时错误
    config.validate()

    # 打印配置和记忆状态，构建 Harness 实例，等待用户输入任务
    print("=" * 55)
    print("  TinyHarness  —  LangGraph + Claude")
    print(f"  Provider    : {config.PROVIDER}")
    print(f"  Main Model  : {config.MAIN_MODEL}")
    print(f"  Memory Model: {config.MEMORY_MODEL}")
    print(f"  Max Steps   : {config.MAX_STEPS}")
    print(f"  Sandbox     : {config.SANDBOX_DIR}/")
    print("=" * 55)

    # 加载长期记忆，打印记忆概览（如果有），构建 Harness 实例
    existing = load_memories()
    if existing:
        print(f"\n[HARNESS] Found {len(existing)} long-term memory record(s).")
        print(f"          Last: {existing[-1]['date']} — {existing[-1]['summary'][:60]}...")
    else:
        print("\n[HARNESS] No long-term memory found. Starting fresh.")

    # 构建图实例，准备执行
    harness = build_harness()
    conversation_messages = []

    print("\nType your message below. Examples:")
    print("  • Write a Python script that prints Fibonacci numbers up to 100, then run it")
    print("  • Improve the script from last time")
    print("  • /reset clears this chat context")
    print("  • /exit or /quit saves memory and exits")
    print()

    while True:
        # 用户输入，支持 /reset（清除对话上下文但保留长期记忆）和 /exit（保存记忆并退出）
        user_input = input("Chat: ").strip()
        if not user_input:
            continue

        command = user_input.lower()
        if command in {"/exit", "/quit"}:
            break
        if command == "/reset":
            conversation_messages = []
            print("[HARNESS] Chat context reset. Long-term memory remains available.")
            continue

        # 每轮沿用对话历史，但把执行步数重置为本轮计数。
        init_state: HarnessState = {
            # 历史对话 + 本轮用户输入，供 agent_node 推理使用。工具调用结果也会追加到 messages 中，供后续步骤使用。
            "messages": conversation_messages + [HumanMessage(content=user_input)],
            "step_count": 0,
            "approved": True,
        }

        print("\n[HARNESS] Starting turn...\n")
        final_state = harness.invoke(init_state)
        conversation_messages = final_state["messages"]

        print("\n" + "=" * 55)
        print("  ASSISTANT")
        print("=" * 55)
        print(latest_assistant_response(conversation_messages))
        print("=" * 55)
        print(f"  Steps used this turn: {final_state['step_count']}/{config.MAX_STEPS}")
        print("=" * 55 + "\n")

    # 退出时，如果本轮运行中有用户对话，就总结并写入长期记忆。
    if has_user_messages(conversation_messages):
        print("\n[HARNESS] Extracting long-term memory...")
        summary = extract_and_save_memory(conversation_messages, "interactive chat session")
        print(f"[HARNESS] Memory saved: {summary}\n")
    else:
        # 没有有效对话时不写 memory.json，避免产生空记忆。
        print("\n[HARNESS] No chat messages to save. Goodbye.\n")


if __name__ == "__main__":
    main()
