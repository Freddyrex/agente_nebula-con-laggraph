"""Memoria conversacional (R6) basada en LangChain.

Se usa ``InMemoryChatMessageHistory`` como buffer y ``trim_messages`` para
mantener una ventana de mensajes. El grafo recibe la lista de mensajes en su
estado y la CLI conserva la instancia entre turnos.
"""

from __future__ import annotations

import warnings

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage, trim_messages

from .config import MAX_HISTORY_MESSAGES


def trim_history(
    history: list[BaseMessage] | None,
    max_messages: int = MAX_HISTORY_MESSAGES,
) -> list[BaseMessage]:
    """Recorta el historial con la utilidad oficial de LangChain.

    ``token_counter=len`` hace que cada mensaje cuente como una unidad, de modo
    que ``max_messages`` actúa como tamaño de ventana en mensajes. La ventana
    empieza siempre en un mensaje humano para no dejar una respuesta huérfana.
    """
    messages = list(history or [])
    if len(messages) <= max_messages:
        return messages
    trimmed = trim_messages(
        messages,
        max_tokens=max_messages,
        strategy="last",
        token_counter=len,
        include_system=False,
        start_on="human",
    )
    return list(trimmed)


class ConversationMemory:
    """Buffer de conversación persistente durante una sesión de CLI."""

    def __init__(self, max_messages: int = MAX_HISTORY_MESSAGES) -> None:
        self.max_messages = max_messages
        # LangChain 1.6 marcó esta clase como obsoleta de cara a 2.0; sigue
        # siendo el buffer en memoria estable en la versión fijada. El aviso se
        # silencia para no ensuciar la salida de tests y de la CLI.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._history = InMemoryChatMessageHistory()

    def load(self) -> list[BaseMessage]:
        return trim_history(self._history.messages, self.max_messages)

    def set_messages(self, messages: list[BaseMessage]) -> None:
        self._history.clear()
        for message in trim_history(messages, self.max_messages):
            self._history.add_message(message)

    def append_turn(self, user_input: str, answer: str) -> None:
        self._history.add_user_message(user_input)
        self._history.add_ai_message(answer)
        self.set_messages(self._history.messages)

    def clear(self) -> None:
        self._history.clear()
