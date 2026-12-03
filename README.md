# Agente LangGraph para soporte operativo de NEBULA/SMAC

Agente inteligente construido con **LangChain + LangGraph** para el dominio de
NEBULA, una plataforma de aprendizaje federado descentralizado (DFL). El agente
responde preguntas sobre la plataforma, consulta tickets sintéticos, crea
escalaciones y pide aclaraciones cuando la consulta es ambigua. Toda la
inferencia usa **modelos abiertos servidos con Ollama**; no hay APIs de pago.

[Repositorio del proyecto en GitHub](https://github.com/Freddyrex/agente_nebula-con-laggraph)

## Propuesta para aprobación docente

**Título:** Asistente de soporte operativo para NEBULA/SMAC.  
**Usuarios:** Estudiantes y operadores durante simulaciones de aprendizaje
federado descentralizado.  
**Pregunta:** ¿Puede un agente local resolver consultas sobre métricas y
agregadores, recuperar tickets y registrar incidentes con trazas verificables?  
**Alcance:** Cuatro rutas en una CLI, documentación acotada, tickets
sintéticos y escalaciones en un archivo local.  
**Evaluación:** 16 entradas fijas y tres experimentos sobre muestreo,
estrategias de prompting y diseño del agente.  
**Aprobación docente:** Pendiente de confirmación.

## Problema y solución

Durante una simulación federada el operador debe interpretar métricas como
`accuracy`, `f1_macro`, `round_time_s`, `cpu_percent` y `ram_percent`, decidir si
un nodo es un *straggler*, si conviene cambiar de agregador y cuándo escalar un
incidente. El agente convierte ese flujo en cuatro rutas:

| Ruta | Qué hace | Nodos |
|---|---|---|
| `faq` | Responde con RAG sobre `data/kb` y extracción de entidades en paralelo | `route → faq_retrieve → draft → check → finalize` |
| `ticket` | Busca un ticket `TCK-NNNN` en `data/tickets.json` | `route → ticket_lookup → draft → check → finalize` |
| `escalate` | Crea una escalación `ESC-NNNN` con prioridad | `route → escalate → draft → check → finalize` |
| `clarify` | Pide más datos sin llamar al modelo generativo | `route → clarify → finalize` |

El nodo `check` actúa como juez; si rechaza la respuesta, el grafo vuelve a
`draft` hasta un máximo de dos reintentos. La memoria conversacional conserva
una ventana de seis mensajes entre turnos.

## Cumplimiento de requisitos

| ID | Requisito | Evidencia en el repositorio |
|---|---|---|
| R1 | ≥3 `ChatPromptTemplate` con rol de sistema, variables y formato de salida | `src/prompts.py`: router zero-shot, few-shot y CoT, extractor, respuesta y juez |
| R2 | Few-shot (≥3 ejemplos) o CoT | `ROUTER_PROMPT_FEWSHOT` incluye 4 ejemplos; `ROUTER_PROMPT_COT` pide razonamiento paso a paso |
| R3 | Cadena LCEL secuencial | `ENTITY_PROMPT \| llm \| StrOutputParser` y `ANSWER_PROMPT \| llm \| StrOutputParser` en `src/chains.py` |
| R4 | `RunnableParallel` con ≥2 ramas combinadas | `context_chain = RunnableParallel(kb=..., entities=...)` en `src/chains.py` |
| R5 | Router con ≥3 rutas | Arista condicional de LangGraph con `faq`, `ticket`, `escalate`, `clarify` en `src/graph.py` |
| R6 | Memoria conversacional usada entre turnos | `src/memory.py` (`ConversationMemory` + `trim_messages`) y estado `history` del grafo |
| R7 | `StateGraph` con estado tipado, ≥4 nodos, aristas condicionales y bucle | `src/graph.py`: `AgentState`, 8 nodos, router condicional y bucle `check → draft` |
| R8 | ≥1 herramienta que el agente llama | `src/tools.py`: `search_kb`, `lookup_ticket`, `create_escalation` (`@tool`), invocadas desde el grafo |
| R9 | Salida estructurada validada | `src/schemas.py`: `RouteDecision` y `JudgeVerdict` (Pydantic) |
| R10 | Solo modelos abiertos | `src/config.py`: Qwen y `embeddinggemma` vía `langchain-ollama`; sin APIs de pago |
| R11 | Temperatura, top-p y top-k por nodo, justificados | `src/config.py` (`NODE_CONFIGS`) y configuración por nodo |
| R12 | Técnica avanzada | RAG sobre `data/kb` con `InMemoryVectorStore` + embeddings, y bucle de autocrítica con juez |
| R13 | Interfaz de usuario (bonus) | CLI en `src/app.py` + demo no interactiva en `src/demo.py` |

## Modelos

| Uso | Modelo por defecto | Variable |
|---|---|---|
| Router, extractor y juez | `qwen3.5:0.8b` | `ROUTER_MODEL` |
| Generación de respuestas | `qwen2.5-coder:1.5b` | `GEN_MODEL` |
| Embeddings para RAG | `embeddinggemma:latest` | `EMBED_MODEL` |

Los tres modelos suman menos de 3 GB en disco (cuantizados). El agente funciona
en CPU; no requiere GPU.

## Instalación y ejecución (<5 comandos)

Requisitos: Python 3.11+, [Ollama](https://ollama.com) y [uv](https://docs.astral.sh/uv/). Inicie el servicio de Ollama si todavía
no está activo.

```bash
ollama pull qwen3.5:0.8b && ollama pull qwen2.5-coder:1.5b && ollama pull embeddinggemma:latest
uv venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m src.app
```

Para ejecutar los experimentos y regenerar las figuras del informe:

```bash
.venv/bin/python eval/run_experiments.py
.venv/bin/python eval/make_figures.py
```

También puede usar `make install`, `make run`, `make test`, `make eval` y
`make figures` (ver `Makefile`).

## Interfaz gráfica con Streamlit

Si aún no tienes el proyecto en tu equipo, clónalo y entra en su carpeta:

```bash
git clone https://github.com/Freddyrex/agente_nebula-con-laggraph.git
cd agente_nebula-con-laggraph
```

Si Ollama no está activo, inicia el servicio en otra terminal y déjala abierta:

```bash
ollama serve
```

Desde la carpeta del proyecto, instala las dependencias y descarga los
modelos la primera vez. Luego inicia la interfaz:

```bash
make install
make models
make web
```

Si ya tienes el entorno y los modelos, ejecuta solo `make web`. El comando
equivalente sin Make es:

```bash
.venv/bin/python -m streamlit run src/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Abre [la interfaz local](http://127.0.0.1:8501). Puedes consultar el último
corte de la simulación DFL o el benchmark SMAC desde los botones del chat.
Usa **Mostrar traza del agente** para ver la ruta, los nodos y los reintentos.
**Nueva conversación** limpia el historial del chat. Pulsa **Ctrl+C** en la
terminal de Streamlit para detener el servidor.

## Uso de la CLI

```text
$ .venv/bin/python -m src.app
Agente NEBULA/SMAC (LangGraph). Comandos: /salir, /reset, /trace
> ¿Qué hace el agregador Krum en NEBULA?
...
> /trace
Traza activada.
> Dame el estado del ticket TCK-0002
[ruta=ticket nodos=['route', 'ticket_lookup', 'draft', 'check', 'finalize'] llamadas_llm=4 reintentos=0]
El estado del ticket TCK-0002 es "investigating".
```

Comandos: `/salir` termina, `/reset` borra la memoria y `/trace` alterna la
impresión de la traza. También se puede activar con `AGENT_TRACE=1`.

## Video de demostración

[Ver video de demostración en Google Drive](https://drive.google.com/file/d/1Rz_VYwo-7VMsV44ZL-AhhTyxROVAiQ4R/view?usp=sharing)

El video `demo/nebula_smac.mp4` dura 3 min 22 s y muestra una ejecución
con Ollama de las cuatro rutas. La transcripción de consola completa está
en `demo/traza.txt`.


```bash
.venv/bin/python -m src.demo            # ejecuta faq, ticket, escalate y clarify
.venv/bin/python -m src.demo ticket     # ejecuta solo un caso
```

Cada caso imprime ruta, nodos visitados, llamadas al modelo, latencia y
respuesta final. El guion y el plan para la defensa oral de 10 minutos están en
`DEMO.md`.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

Son 23 pruebas. Cubren: prompts y few-shot (R1–R2), cadena paralela y router
(R4–R5), rutas y bucle de reintento del grafo (R5–R7), herramientas (R8),
esquemas Pydantic (R9) y memoria (R6).

## Consultar el escenario DFL en el chat

El botón **Consultar el último corte de la simulación DFL** abre el resumen
del escenario nebula_DFL_2026_11_27_04_41_10. También puedes preguntar
«¿Hay nodos lentos?», «¿Qué hallazgos existen?» o «¿Cómo sigue la simulación?».
El agente responde con los cortes históricos de las rondas 0 y 6 aportados
por el usuario e indica a qué ronda corresponde cada dato.

## Pregunta de demostración sobre un experimento de NEBULA

> ¿Cuáles fueron las métricas del benchmark SMAC de NEBULA?

Usa la CLI con la traza activada. La ruta esperada es `faq`. La respuesta
presenta p50, p95 y máximo con el alcance del benchmark. El agente lee la ficha directamente del RAG para responder esta consulta. La fuente del RAG es
`data/kb/benchmark_smac.md`. El caso adicional está en
`eval/rag_experiment_case.json`. Los resultados E1–E3 corresponden a los
16 casos originales.

## Experimentos y evaluación

- `eval/test_cases.json`: 16 casos, cuatro por ruta, con ruta esperada y
  cadenas que la respuesta debe contener.
- `eval/run_experiments.py`: ejecuta E1 (parámetros), E2 (prompting) y E3
  (cadena simple vs. grafo) y escribe `eval/results/e1.csv`, `e2.csv`, `e3.csv`,
  `summary.md` y `debug_case.json`.
- `eval/make_figures.py`: regenera `report/figures/*.pdf` y
  `report/experiments_tables.tex` desde los CSV.
- `eval/results/debug_case.json`: fallo documentado con entrada, traza, causa y corrección.

## Estructura

```text
agente_langgraph/
├── README.md
├── DEMO.md
├── AI_USAGE_LOG.md
├── Makefile
├── requirements.txt
├── data/
│   ├── kb/                    # Documentos Markdown para RAG
│   ├── tickets.json           # tickets sintéticos
│   └── escalations.jsonl      # escalaciones creadas por el agente
├── eval/
│   ├── test_cases.json        # 16 casos de prueba
│   ├── run_experiments.py     # E1-E3 + depuración
│   ├── make_figures.py        # figuras y tablas del informe
│   └── results/               # CSV y resumen generados
├── src/
│   ├── app.py                 # CLI (R13)
│   ├── streamlit_app.py       # Chat web
│   ├── chains.py              # cadenas LCEL, router, RAG (R3-R5)
│   ├── config.py              # modelos y parámetros por nodo (R10-R11)
│   ├── demo.py                # demo no interactiva
│   ├── graph.py               # StateGraph (R7)
│   ├── memory.py              # memoria conversacional (R6)
│   ├── prompts.py             # plantillas (R1-R2)
│   ├── schemas.py             # Pydantic (R9)
│   └── tools.py               # herramientas (R8)
└── tests/
```

## Solución de problemas

- **Ollama no responde:** verifique `ollama list` y que el servicio esté
  corriendo (`ollama serve`).
- **El router tarda demasiado:** `qwen3.5` puede generar tokens de razonamiento.
  El código ya pasa `reasoning=False` a `ChatOllama`; si usa otro modelo,
  revise esa opción. Las cadenas limitan cada generación a 256 tokens.
- **RAG sin embeddings:** si `embeddinggemma` no está disponible, `search_kb`
  cae automáticamente a una búsqueda léxica sobre los documentos.
- **Respuestas genéricas para tickets inexistentes:** es el comportamiento
  seguro esperado; el juez rechaza respuestas que inventen datos y el grafo
  reintenta hasta dos veces.

## Registro de uso de IA

Ver `AI_USAGE_LOG.md`. Todas las cifras de E1–E3
provienen de los CSV existentes en `eval/results/`, anteriores al límite de
256 tokens por inferencia. Los tickets son sintéticos. La base de conocimiento incluye los cortes históricos del escenario DFL compartidos para el chat.
