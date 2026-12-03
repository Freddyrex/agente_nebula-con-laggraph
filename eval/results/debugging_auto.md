# Depuración automática

## Input
`Necesito el resumen del TCK-9999`

## Trace fallido
`['prompt_sin_contexto', 'llm_draft']`

## Salida fallida
```
El TCK-9999 es un diseño de laptop de alta velocidad, proporcionando una amplia gama de características de procesamiento, almacenamiento y conectividad para diferentes tamaños de pantalla.
```

## Causa
El prompt sin contexto/herramientas ni grafo no consulta lookup_ticket; con temperatura alta puede inventar estado del ticket inexistente.

## Fix
Usar grafo con route->ticket_lookup(lookup_ticket)->draft->check; mantener temperatura baja en route/check y validar con juez/reintento.

## Trace corregido
`['route', 'ticket_lookup', 'draft', 'check', 'finalize']`

## Salida corregida
```
El contexto menciona que los tickets usan formato TCK-0001, lo que implica que el ticket con id TCK-9999 no existe. Por lo tanto, el resumen del TCK-9999 no está disponible.

Recomendación segura:
Verifique la información del ticket antes de realizar ninguna acción. Si falta información, reporte NOT_FOUND y pedir verificación.
```
