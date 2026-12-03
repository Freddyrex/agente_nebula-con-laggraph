# Guion para el video de demostración (3–5 minutos)

Objetivo: mostrar el agente resolviendo al menos tres casos, uno por ruta
principal (`faq`, `ticket`, `escalate`), con traza de nodos y respuesta final.

## Preparación (antes de grabar)

```bash
ollama list
.venv/bin/python -m pytest tests/ -q
```

Si los modelos no están descargados:

```bash
ollama pull qwen3.5:0.8b
ollama pull qwen2.5-coder:1.5b
ollama pull embeddinggemma:latest
```

## Opción A: demo automática (rápida)

```bash
.venv/bin/python -m src.demo
```

Muestra los cuatro casos con ruta, nodos visitados, llamadas LLM, latencia y
respuesta. Se puede grabar directamente y comentar cada bloque.

## Opción B: CLI en vivo (recomendada para la defensa)

```bash
.venv/bin/python -m src.app
```

Dentro de la CLI:

```text
/trace
¿Qué hace el agregador Krum en NEBULA?
Dame el estado del ticket TCK-0002
Hay un ataque byzantino urgente y los nodos no responden
Revisa esto
/reset
/salir
```

## Casos y qué comentar

| # | Entrada | Ruta esperada | Puntos a comentar |
|---|---|---|---|
| 1 | `¿Qué hace el agregador Krum en NEBULA?` | `faq` | RAG sobre `data/kb/aggregators.md`, `RunnableParallel` de KB + entidades, respuesta anclada al contexto. |
| 2 | `Dame el estado del ticket TCK-0002` | `ticket` | Herramienta `lookup_ticket` (`@tool`), estado real `investigating`, juez y memoria. |
| 3 | `Hay un ataque byzantino urgente y los nodos no responden` | `escalate` | Herramienta `create_escalation`, prioridad `high`, registro `ESC-NNNN` en `data/escalations.jsonl`. |
| 4 | `Revisa esto` | `clarify` | Ruta sin LLM generativo; pide ID de ticket, nodo o métrica. |

## Puntos técnicos para la defensa oral

1. **Router:** arista condicional de LangGraph con cuatro rutas; si la
   confianza es menor que 0.5, se fuerza `clarify`.
2. **Estado compartido:** `AgentState` (TypedDict) con `route`, `context`,
   `ticket_info`, `draft`, `check_passed`, `retries`, `trace` y `history`.
3. **Bucle de verificación:** `draft → check`; si el juez rechaza, vuelve a
   `draft` hasta dos reintentos.
4. **Memoria:** `ConversationMemory` con `InMemoryChatMessageHistory` y
   `trim_messages`; ventana de seis mensajes.
5. **Herramientas:** `search_kb`, `lookup_ticket`, `create_escalation`, todas
   con `@tool` y llamadas desde nodos del grafo.
6. **Salida estructurada:** `RouteDecision` y `JudgeVerdict` con Pydantic.
7. **Parámetros:** temperatura 0.0 en router/juez, 0.5 en generación; top-p y
   top-k justificados en `src/config.py`.
8. **Técnica avanzada:** RAG con `InMemoryVectorStore` + `embeddinggemma`, más
   bucle de autocrítica.
9. **Experimentos:** E1 (parámetros), E2 (prompting), E3 (cadena simple vs.
   grafo); tablas en `report/experiments_tables.tex`.

## Cambio en vivo sugerido

Si el instructor pide un cambio pequeño:

- Añadir una ruta `greeting`: agregar la etiqueta al `Literal` de
  `RouteDecision`, un nodo `greeting` en `src/graph.py`, la arista en el
  diccionario del router y un caso en `eval/test_cases.json`.
- Cambiar el modelo de generación: `GEN_MODEL=gemma3:270m .venv/bin/python -m src.app`.
- Cambiar la temperatura de `draft`: editar `NODE_CONFIGS["draft"]` en
  `src/config.py` y explicar el efecto en consistencia (E1).

## Defensa oral de 10 minutos

| Tiempo | Presentación |
|---|---|
| 0:00–1:00 | Explicar el problema del operador y presentar los datos sintéticos. |
| 1:00–4:00 | Ejecutar en la CLI una FAQ, una consulta de ticket y una escalación. Activar `/trace` para ver las decisiones. |
| 4:00–6:00 | Abrir `src/graph.py`. Recorrer el estado compartido, el router y el bucle de revisión. Mostrar la herramienta que atendió cada consulta. |
| 6:00–7:30 | Explicar E1–E3 y mostrar el caso TCK-9999 con su traza. |
| 7:30–10:00 | Reservar tiempo para preguntas y un cambio en vivo. |

Para explicar el caso TCK-9999, comparar la salida de la cadena sin herramientas
con la salida del grafo que consulta el registro de tickets. Mostrar ambas trazas
en `eval/results/debug_case.json`.
