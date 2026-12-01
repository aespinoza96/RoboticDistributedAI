# Plan: visión para el agente y decisiones más rápidas ante personas

Estado (2026-11-30): **implementado** (fases A, B y el script de la fase C). Falta correr la evaluación
(cuesta llamadas a la API) y probar el agente completo en Webots.

## Problema

- Hoy, ante una persona a menos de 2 m, el robot se detiene (bien) y espera hasta 90 s a que no haya
  nadie a menos de 3 m y a poder hacer un barrido de 180°. Si no se cumple, la tarea termina `detenida`.
- 90 s es mucho, y el robot no distingue casos: una persona de paso, una persona trabajando ahí o una
  detección falsa (en Webots: una "persona" en (0.96, −1.48), junto a una caja, lejos del peatón).
- El agente (Claude) recibe `persona_cerca` al instante, pero solo ve números (distancia, ángulo,
  posición), no lo que hay delante.

## Principio que no cambia

La IA **asesora y elige qué hacer**; **nunca** mueve el robot hacia una persona ni anula la parada.
La parada es local e inmediata. La IA solo puede: esperar, rodear con margen, pedir que el robot
vuelva a mirar, o cancelar e informar. Siempre pasa por la capa de seguridad del robot.

## Fase A: robot (controlador + puente), sin IA

1. **Fotos del barrido.** Durante el barrido de 180° (o a pedido) el robot guarda 3 fotos: +45°, 0° y
   −45°, con hora, ángulo y las detecciones de YOLO. Nuevo comando del puente
   `ver_camara(modo="actual" | "barrido" | "rafaga", n=4)`:
   - `actual`: 1 foto del frente.
   - `barrido`: gira +45° / −45° y vuelve (el mismo barrido de seguridad) y devuelve las 3 fotos.
   - `rafaga`: n fotos del frente cada 0.5 s, para ver si alguien se acerca o se aleja.
   Las fotos van en JPEG 640×480 (unos 414 tokens cada una para Claude).
2. **`reverificar_personas`.** Empieza el barrido de 180° ya, sin esperar a que la memoria quede libre.
   El robot solo sigue si **su cámara** no ve a nadie a menos de 3 m en todo el barrido. Así la IA puede
   acelerar la comprobación ante una detección dudosa, pero quien decide es el sensor del robot.
3. **Espera configurable.** `PERSONA_ESPERA_S` baja de 90 s a 30 s por defecto, y cada orden acepta
   `espera_persona_s`. Con el agente vigilando no hace falta esperar tanto a ciegas.
4. (Hecho) La memoria de personas solo se mantiene por el LiDAR 15 s después de la última vez que la
   cámara la vio (`PERSONA_RASTRO_MAX_S`), para que una detección falsa no bloquee para siempre.

## Fase B: servidor MCP y agente

1. **Herramienta `ver_camara`** en `agente/herramientas.py` y `agente/servidor_mcp.py`: devuelve las
   fotos como imágenes (contenido de imagen de MCP), cada una con su texto: "izquierda 45°, t=12.3 s,
   YOLO: persona 0.62 a 1.9 m". Antes de escribirla, comprobar en la documentación del SDK de MCP
   cómo devolver imágenes desde una herramienta.
2. **Herramienta `reverificar_personas`.**
3. **Prompt del agente**: al recibir `persona_cerca`, llamar a `ver_camara(modo="barrido")` y decidir en
   ese turno:
   - **Persona de paso** en el camino: `esperar_tarea` con una espera corta, o `rafaga` para ver si se aleja.
   - **Persona trabajando ahí** (quieta, de frente a una máquina): rodear con `ir_a_punto` por el lado
     libre, guardando al menos 3 m, o con `al_ver_persona="rodear"`.
   - **No se ve ninguna persona** en las fotos (detección falsa): `reverificar_personas`.
   - **No se puede pasar**: `parar` e informar al operador de qué vio y por qué.
   El informe final incluye lo que el agente vio en las fotos.
4. Tests con un puente falso que devuelve imágenes fijas (sin llamar a la API).

## Caso real: `sin_ruta` después de cruzarse con una persona (Webots, 2026-11-30)

`ir_a ENTREGA_3` desde ENTREGA_2: el robot se cruzó con el peatón en el pasillo del este, se detuvo,
hizo el barrido y siguió; poco después el planificador cambió de ruta (se dio la vuelta) y la tarea
terminó `sin_ruta` (`I 0.31 DI 0.31 F 0.89 ...`). Causa: el peatón quedó dibujado en el mapa como
obstáculo y cerró el único pasillo. Ya corregido en el robot (las personas no entran al mapa y la cámara
de profundidad borra lo que ya no ve), pero es justo el tipo de fallo en el que el agente aporta:

- Al recibir `sin_ruta`, el agente pide `ver_camara(barrido)` y el mapa (`volcar_mapa` resumido: qué celdas
  cerraron la ruta y desde cuándo). Si las fotos muestran el pasillo vacío donde el mapa dice "ocupado",
  el obstáculo era temporal.
- Nueva orden del robot **`olvidar_obstaculos_recientes(radio, segundos)`**: borra del mapa lo marcado en
  los últimos N segundos cerca del robot (no lo que se ve ahora: los sensores lo vuelven a marcar al
  instante si sigue ahí, y la capa de seguridad sigue mandando). Después el agente reintenta `ir_a`.
- Si las fotos muestran algo real (una caja nueva, una persona trabajando), el agente rodea con
  `ir_a_punto` o informa al operador, en vez de reintentar a ciegas.

## Fase C: evaluación (lo que vale para el curso)

Mismas órdenes y escenarios, con y sin `ver_camara`, varias repeticiones:

| Escenario | Qué se espera con visión |
|---|---|
| Peatón que cruza y se va | Espera corta y sigue |
| Peatón quieto en el pasillo | Rodea o informa sin agotar la espera |
| Detección falsa (objeto) | Reverifica y sigue en segundos |
| Sin personas | Igual que sin visión (no gasta fotos) |

Métricas: tiempo detenido por encuentro, tasa de éxito, paradas falsas, nunca avanzar a menos de 2 m
de una persona (debe ser 0 en ambos), tokens y coste por tarea, latencia de cada decisión del agente.

## Orden sugerido

A1 + A2 + A3 → B1 + B2 → B3 → C. Cada paso con sus tests; las pruebas en Webots, a mano.
