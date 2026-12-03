## Experimento documentado en el RAG · Benchmark SMAC de NEBULA

**Configuración:** 200 iteraciones sobre un escenario federado sintético de ocho nodos con FedAvg.

| Métrica de latencia | Resultado |
|---|---:|
| Mediana (p50) | 0,101 ms |
| Percentil 95 (p95) | 0,144 ms |
| Máximo | 0,313 ms |

Se cronometraron la construcción del contexto y la decisión determinista de SMAC. La prueba se ejecutó sin red ni llamadas a un modelo. El benchmark no midió accuracy, F1 ni duración del entrenamiento federado.

**Fuente:** scripts/benchmark_smac.py en NEBULA (revisión 89ef9f9), ejecutado localmente el 3 de diciembre de 2026 con 200 iteraciones.
