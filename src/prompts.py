"""Prompts ChatPromptTemplate (R1, R2)."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

ROUTE_FORMAT = (
    'Responde SOLO JSON válido: {{"route":"faq|ticket|escalate|clarify",'
    '"confidence":0.0,"reason":"..."}}'
)

ROUTER_PROMPT_FEWSHOT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Eres el router del agente SMAC de NEBULA. Clasifica la entrada del operador.
Rutas:
- faq: preguntas generales sobre NEBULA/SMAC, métricas, agregadores, configuración.
- ticket: consulta o seguimiento de un caso/incidente con ID TCK-0001..TCK-9999.
- escalate: situación crítica, caída, ataque, riesgo de seguridad, urgencia operativa.
- clarify: entrada ambigua o sin datos suficientes.
Usa historial si ayuda. {route_format}
Ejemplos:
Usuario: "¿Qué hace el agregador Krum?" -> {{"route":"faq","confidence":0.98,"reason":"pregunta conceptual"}}
Usuario: "Dame el estado del TCK-0002" -> {{"route":"ticket","confidence":0.99,"reason":"consulta ticket existente"}}
Usuario: "Hay un ataque byzantino urgente y los nodos caen" -> {{"route":"escalate","confidence":0.97,"reason":"incidente crítico"}}
Usuario: "Revisa esto" -> {{"route":"clarify","confidence":0.40,"reason":"entrada ambigua"}}""".replace(
                "{route_format}", ROUTE_FORMAT
            ),
        ),
        ("human", "Historial:\n{history}\n\nEntrada:\n{user_input}"),
    ]
)

ROUTER_PROMPT_ZEROSHOT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Clasifica la entrada en faq, ticket, escalate o clarify. {route_format}""".replace(
                "{route_format}", ROUTE_FORMAT
            ),
        ),
        ("human", "Historial:\n{history}\n\nEntrada:\n{user_input}"),
    ]
)

ROUTER_PROMPT_COT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Clasifica la entrada en faq, ticket, escalate o clarify.
Razona paso a paso antes de decidir internamente, pero devuelve SOLO el JSON final.
{route_format}""".replace("{route_format}", ROUTE_FORMAT),
        ),
        ("human", "Historial:\n{history}\n\nEntrada:\n{user_input}"),
    ]
)

ENTITY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extrae entidades relevantes de NEBULA. Devuelve SOLO JSON válido con claves: "
            "nodes (lista), metrics (lista), ticket_ids (lista), symptoms (lista). "
            "Usa listas vacías si no hay.",
        ),
        ("human", "{user_input}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Eres asistente operativo de NEBULA/SMAC. Responde en español, máximo 5 frases.
Usa exclusivamente el contexto y los datos de ticket/incidente proporcionados.
Si el contexto menciona varios agregadores, métricas o nodos, atribuye cada
característica a la entidad que la fuente nombra: no mezcles definiciones
(por ejemplo, no atribuyas a Krum lo que el contexto dice de FedAvg).
No inventes datos fuera del contexto. Si falta información, dilo claramente.
Si ticket_info indica "Escalación creada: ESC-NNNN (priority=...)", confirma
ese identificador y esa prioridad en la primera frase.
Incluye una recomendación segura; nunca ejecutes acciones destructivas.""",
        ),
        (
            "human",
            "Contexto KB:\n{context}\n\nTicket/Incidente:\n{ticket_info}\n\nEntidades:\n{entities}\n\nHistorial:\n{history}\n\nEntrada:\n{user_input}\n\nMotivo de revisión previa:\n{check_reason}",
        ),
    ]
)

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Evalúa si la respuesta es segura, útil y respaldada por contexto.
Responde SOLO JSON válido: {{"passed":true/false,"reason":"..."}}.
Marca passed=false si inventa datos, ignora el contexto crítico, es insegura
o atribuye a una entidad características que el contexto asigna a otra.""",
        ),
        (
            "human",
            "Entrada:\n{user_input}\n\nContexto:\n{context}\n\nRespuesta:\n{answer}",
        ),
    ]
)
