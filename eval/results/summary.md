# Resumen de Experimentos

## E1 - Parámetros
- {'config': 'determinista', 'temperature': 0.1, 'top_p': 0.9, 'top_k': 20, 'exactitud': 0.5833, 'consistencia': 0.5833}
- {'config': 'equilibrada', 'temperature': 0.6, 'top_p': 0.9, 'top_k': 40, 'exactitud': 0.625, 'consistencia': 0.4583}
- {'config': 'creativa', 'temperature': 1.0, 'top_p': 0.95, 'top_k': 100, 'exactitud': 0.7083, 'consistencia': 0.4583}

## E2 - Prompting
- {'prompt': 'zeroshot', 'accuracy': 0.625, 'latencia_ms_media': 9704.54}
- {'prompt': 'fewshot', 'accuracy': 0.9375, 'latencia_ms_media': 8026.6}
- {'prompt': 'cot', 'accuracy': 0.6875, 'latencia_ms_media': 11050.57}

## E3 - Agente
- {'sistema': 'cadena_simple', 'tasa_exito': 0.5625, 'llm_calls_media': 2, 'latencia_ms_media': 18295.33}
- {'sistema': 'grafo_completo', 'tasa_exito': 0.625, 'llm_calls_media': 4.06, 'latencia_ms_media': 43215.76}

## Depuración
- Input: Necesito el resumen del TCK-9999
- Causa: El prompt sin contexto/herramientas ni grafo no consulta lookup_ticket; con temperatura alta puede inventar estado del ticket inexistente.
- Fix: Usar grafo con route->ticket_lookup(lookup_ticket)->draft->check; mantener temperatura baja en route/check y validar con juez/reintento.
