from langchain_core.messages import AIMessage, HumanMessage

from src.memory import ConversationMemory, trim_history


def test_trim_history_keeps_window_and_starts_on_human():
    messages = []
    for i in range(5):
        messages.append(HumanMessage(content=f"u{i}"))
        messages.append(AIMessage(content=f"a{i}"))
    trimmed = trim_history(messages, max_messages=4)
    assert len(trimmed) <= 4
    assert trimmed[0].type == "human"
    assert trimmed[-1].content == "a4"


def test_conversation_memory_append_and_clear():
    memory = ConversationMemory(max_messages=4)
    for i in range(4):
        memory.append_turn(f"u{i}", f"a{i}")
    assert len(memory.load()) <= 4
    memory.clear()
    assert memory.load() == []


def test_conversation_memory_set_messages():
    memory = ConversationMemory(max_messages=4)
    memory.set_messages([HumanMessage(content="hola"), AIMessage(content="buenas")])
    assert [m.content for m in memory.load()] == ["hola", "buenas"]
