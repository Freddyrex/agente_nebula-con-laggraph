# Registro de uso de IA

Registro breve de las herramientas de IA usadas durante el desarrollo, lo que
produjeron y qué revisó o cambió el equipo. Las cifras de los experimentos
provienen de ejecuciones reales registradas en `eval/results/`; la base de
conocimiento y los tickets son datos sintéticos revisados por el equipo.

| Fecha | Herramienta | Qué produjo | Qué cambió el equipo |
|---|---|---|---|
| 2026-12-01 | opencode / agente de código | Andamiaje inicial del proyecto: `src/prompts.py`, `src/chains.py`, `src/tools.py`, `src/graph.py`, tests, evaluación e informe. | Revisión del dominio NEBULA/SMAC, ajuste de prompts y datos, ejecución de tests y primeras pruebas con Ollama. |
| 2026-12-02 | opencode / agente de código | Auditoría contra los requisitos R1–R13; memoria LangChain en `src/memory.py`; invocación de herramientas `@tool` desde el grafo; respaldo de salida estructurada en tiempo de ejecución; tests de prompts y memoria; demo `src/demo.py`. | Verificación de que cada requisito tuviera evidencia en código; ejecución de `pytest` (21 pruebas); prueba de extremo a extremo con los modelos de Ollama. |
| 2026-12-02 | opencode / agente de código | Reescritura de `report/debugging.md` con fallos reproducidos (Krum/FedAvg, TCK-9999, razonamiento de qwen3.5, salida estructurada) y actualización del informe y README. | Revisión de trazas y salidas; comprobación de que las tablas E1–E3 coinciden con `eval/results/*.csv`; ajuste de la redacción y del límite de páginas. |
| 2026-12-02 | Modelos abiertos vía Ollama (`qwen3.5:0.8b`, `qwen2.5-coder:1.5b`, `embeddinggemma`) | Respuestas del agente y embeddings para RAG durante las pruebas y los experimentos. | Los prompts, la selección de contexto y los parámetros de muestreo fueron definidos y revisados por el equipo; las salidas se validaron con el juez y con los casos de prueba. |

## Notas

- No se usaron APIs de pago para la inferencia del agente (R10).
- Las herramientas de IA se usaron como apoyo de programación y redacción; el
  equipo revisó y ejecutó el código, y puede explicar cada componente.
- Los datos de `data/tickets.json` y `data/kb/` son sintéticos.

## Verificación y entrega

El 2 de diciembre de 2026, Codex ejecutó las pruebas automatizadas, compiló y
revisó el informe IEEE, corrigió la descripción de las repeticiones de E1–E3,
acotó la generación a 256 tokens por inferencia, preparó la demo visual con
Ollama y añadió el plan de defensa. Las cifras de
E1–E3 se tomaron de los CSV existentes.

La narración del video se sintetizó con eSpeak NG a partir de un guion
preparado por Codex. Las respuestas y trazas se capturaron de cuatro
ejecuciones con Ollama.
