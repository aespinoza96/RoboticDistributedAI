"""Servidor MCP del MiR100: expone las herramientas del robot a cualquier cliente MCP
(Claude Code, Claude Desktop o el agente de la parte 3).

Requiere la simulacion corriendo en Webots (el controlador abre el puente en
127.0.0.1:5555, o en MIR_PUENTE_PUERTO).

    python3 agente/servidor_mcp.py          # transporte stdio
"""
import base64
import functools
import json
import os
import sys

import anyio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import herramientas  # noqa: E402
from mcp.server.mcpserver import Image, MCPServer  # noqa: E402

INSTRUCCIONES = """\
Controlas un robot movil MiR100 en una fabrica simulada (Webots).
Principios:
- Las herramientas de movimiento esperan a que la tarea termine y devuelven estado
  (exito / fallo / cancelada), motivo, detalle, contexto, eventos y una sugerencia.
- La capa de seguridad del robot siempre tiene la ultima palabra: si dice que no se
  puede, no insistas con la misma accion; cambia de estrategia o informa.
- Ante un fallo: escanear_entorno y, en vez de repetir lo mismo, rodea el obstaculo con
  ir_a_punto hacia el lado libre; despues reintenta ir_a. Si tras 3 intentos el robot
  no se acerca al destino, deten el robot y explica con claridad por que no se puede seguir.
- Nunca reanudes una tarea que un operador cancelo desde el teclado sin consultar.
- PRIORIDAD: si el robot ve una persona delante o a los lados a menos de 2 m se detiene solo al
  instante y retoma la tarea cuando no queda nadie a menos de 3 m y un escaneo de 180 grados lo
  confirma (si a los 30 s, o espera_persona_s, no se pudo, la tarea termina "detenida" con motivo
  "persona_sigue_cerca"). La herramienta en curso vuelve al instante con interrumpida_por
  "persona_cerca": informalo siempre.
- Vision para decidir rapido (no para moverte): ver_camara devuelve fotos de lo que ve el robot.
  Ante persona_cerca, mira (rafaga) si la persona se aleja (esperar_tarea), si no hay nadie en las
  fotos (reverificar_personas: el robot vuelve a mirar y solo sigue si su camara no ve a nadie) o si
  esta trabajando en el paso (rodear con ir_a_punto guardando 3 m). Ante sin_ruta, mira (barrido): si
  el paso que el mapa da por cerrado se ve libre, olvidar_obstaculos_recientes y reintenta ir_a.
  Nunca uses lo que veas para acercarte a una persona: la parada del robot siempre manda.
- Con una persona a menos de 3 m el robot solo acepta alejarse: girar en el sitio, o retroceder
  (avanzar con metros negativos) si todas las personas estan delante.
"""

servidor = MCPServer(name="mir100", title="Robot MiR100 (Webots)", instructions=INSTRUCCIONES)


async def _en_hilo(funcion, *args, **kwargs):
    # Las herramientas bloquean (sockets): se ejecutan en un hilo para no frenar el servidor
    # y permitir, por ejemplo, llamar a parar mientras ir_a sigue esperando.
    return await anyio.to_thread.run_sync(functools.partial(funcion, *args, **kwargs))


@servidor.tool()
async def estado_robot() -> dict:
    """Posicion, orientacion, modo, destino actual, lecturas del LiDAR, persona detectada,
    la tarea en curso y la ultima tarea terminada (con su motivo)."""
    return await _en_hilo(herramientas.estado_robot)


@servidor.tool()
async def listar_destinos() -> dict:
    """Destinos de entrega disponibles (ENTREGA_1, ENTREGA_2, ENTREGA_3) con su posicion
    y la distancia en linea recta desde el robot."""
    return await _en_hilo(herramientas.listar_destinos)


@servidor.tool()
async def escanear_entorno() -> dict:
    """Distancias del LiDAR por sector en metros (left, front_left, front, front_right,
    right, back; 0.0 = sin datos, se trata como bloqueado), si el frente esta libre, si
    puede girar a cada lado, el lado sugerido para evadir y si hay una persona."""
    return await _en_hilo(herramientas.escanear_entorno)


@servidor.tool()
async def distancia_por_ruta(destino: str) -> dict:
    """Cuantos metros de ruta faltan hasta un destino segun el mapa que el robot fue
    armando (A*, rodeando lo conocido), la distancia en linea recta y cuanto mapa conoce
    (m2). hay_ruta=false si con lo conocido no hay camino. No mueve el robot."""
    return await _en_hilo(herramientas.distancia_por_ruta, destino)


@servidor.tool()
async def ir_a(destino: str, esperar: bool = True, timeout_s: float = 300.0, velocidad: float | None = None,
               al_ver_persona: str | None = None, distancia_persona: float | None = None,
               interrumpir_con: list[str] | None = None, espera_persona_s: float | None = None) -> dict:
    """Navega a un destino de entrega ("ENTREGA_3", "entrega 3" o "3") planificando la ruta
    sobre el mapa que el robot va armando. Con esperar=true devuelve el resultado final:
    estado (exito / fallo / cancelada / detenida), motivo, detalle, contexto, eventos y
    sugerencia. velocidad: m/s maxima (0.05-0.60, defecto 0.45).
    Opciones (todas opcionales):
    - al_ver_persona: "continuar" (por defecto: mantiene la ruta y va despacio cerca),
      "rodear" (la persona es una zona de 1 m que la ruta evita), "detenerse" (la
      orden TERMINA en cuanto ve una persona a distancia_persona o menos: estado
      "detenida", motivo "persona_a_la_vista") o "esperar" (frena mientras haya una persona
      delante a distancia_persona o menos y sigue cuando se aparta).
    - distancia_persona: metros de holgura para "detenerse"/"esperar" (defecto 3).
    - interrumpir_con: eventos que cortan la ESPERA (no la tarea) para decidir en el medio,
      p. ej. ["persona_detectada", "obstaculo_alto"]: devuelve estado "en_curso" con
      interrumpida_por; despues parar, esperar_tarea u otra orden.
    - espera_persona_s: cuanto espera (5-300 s, defecto 30) a que no quede nadie a menos de 3 m
      tras una parada por persona, antes de terminar "detenida"."""
    return await _en_hilo(herramientas.ir_a, destino, esperar=esperar, timeout_s=timeout_s, velocidad=velocidad,
                          al_ver_persona=al_ver_persona, distancia_persona=distancia_persona, interrumpir_con=interrumpir_con,
                          espera_persona_s=espera_persona_s)


@servidor.tool()
async def ir_a_punto(x: float, y: float, esperar: bool = True, timeout_s: float = 180.0, velocidad: float | None = None,
                     al_ver_persona: str | None = None, distancia_persona: float | None = None,
                     interrumpir_con: list[str] | None = None, espera_persona_s: float | None = None) -> dict:
    """Navega a un punto (x, y) en metros, en las coordenadas del mundo de estado_robot y
    listar_destinos. Sirve como punto intermedio para rodear o para explorar. Mismo
    resultado y opciones que ir_a.
    Opciones (todas opcionales):
    - al_ver_persona: "continuar" (por defecto: mantiene la ruta y va despacio cerca),
      "rodear" (la persona es una zona de 1 m que la ruta evita), "detenerse" (la
      orden TERMINA en cuanto ve una persona a distancia_persona o menos: estado
      "detenida", motivo "persona_a_la_vista") o "esperar" (frena mientras haya una persona
      delante a distancia_persona o menos y sigue cuando se aparta).
    - distancia_persona: metros de holgura para "detenerse"/"esperar" (defecto 3).
    - interrumpir_con: eventos que cortan la ESPERA (no la tarea) para decidir en el medio,
      p. ej. ["persona_detectada", "obstaculo_alto"]: devuelve estado "en_curso" con
      interrumpida_por; despues parar, esperar_tarea u otra orden."""
    return await _en_hilo(herramientas.ir_a_punto, x, y, esperar=esperar, timeout_s=timeout_s, velocidad=velocidad,
                          al_ver_persona=al_ver_persona, distancia_persona=distancia_persona, interrumpir_con=interrumpir_con,
                          espera_persona_s=espera_persona_s)


@servidor.tool()
async def girar(grados: float, esperar: bool = True, al_ver_persona: str | None = None,
                distancia_persona: float | None = None, interrumpir_con: list[str] | None = None) -> dict:
    """Gira en el lugar. Positivo = izquierda, negativo = derecha, maximo 180 en valor
    absoluto. Para BUSCAR a alguien: girar con al_ver_persona="detenerse" para que pare
    mirando a la primera persona que vea. Cancela la tarea en curso.
    Opciones (todas opcionales):
    - al_ver_persona: "continuar" (por defecto: mantiene la ruta y va despacio cerca),
      "rodear" (la persona es una zona de 1 m que la ruta evita), "detenerse" (la
      orden TERMINA en cuanto ve una persona a distancia_persona o menos: estado
      "detenida", motivo "persona_a_la_vista") o "esperar" (frena mientras haya una persona
      delante a distancia_persona o menos y sigue cuando se aparta).
    - distancia_persona: metros de holgura para "detenerse"/"esperar" (defecto 3).
    - interrumpir_con: eventos que cortan la ESPERA (no la tarea) para decidir en el medio,
      p. ej. ["persona_detectada", "obstaculo_alto"]: devuelve estado "en_curso" con
      interrumpida_por; despues parar, esperar_tarea u otra orden."""
    return await _en_hilo(herramientas.girar, grados, esperar=esperar, al_ver_persona=al_ver_persona,
                          distancia_persona=distancia_persona, interrumpir_con=interrumpir_con)


@servidor.tool()
async def avanzar(metros: float, esperar: bool = True, al_ver_persona: str | None = None,
                  distancia_persona: float | None = None, interrumpir_con: list[str] | None = None) -> dict:
    """Avanza en linea recta; negativo = retroceder. Maximo 1.0 m en valor absoluto. Util
    para salir de un atasco. Cancela la tarea en curso.
    Opciones (todas opcionales):
    - al_ver_persona: "continuar" (por defecto: mantiene la ruta y va despacio cerca),
      "rodear" (la persona es una zona de 1 m que la ruta evita), "detenerse" (la
      orden TERMINA en cuanto ve una persona a distancia_persona o menos: estado
      "detenida", motivo "persona_a_la_vista") o "esperar" (frena mientras haya una persona
      delante a distancia_persona o menos y sigue cuando se aparta).
    - distancia_persona: metros de holgura para "detenerse"/"esperar" (defecto 3).
    - interrumpir_con: eventos que cortan la ESPERA (no la tarea) para decidir en el medio,
      p. ej. ["persona_detectada", "obstaculo_alto"]: devuelve estado "en_curso" con
      interrumpida_por; despues parar, esperar_tarea u otra orden."""
    return await _en_hilo(herramientas.avanzar, metros, esperar=esperar, al_ver_persona=al_ver_persona,
                          distancia_persona=distancia_persona, interrumpir_con=interrumpir_con)


@servidor.tool()
async def parar() -> dict:
    """Detiene el robot y cancela la tarea en curso."""
    return await _en_hilo(herramientas.parar)


@servidor.tool()
async def esperar_tarea(tarea_id: int, timeout_s: float = 120.0, interrumpir_con: list[str] | None = None) -> dict:
    """Espera el final de una tarea lanzada con esperar=false (o cuya espera se agoto)
    y devuelve su resultado."""
    return await _en_hilo(herramientas.esperar_tarea, tarea_id, timeout_s=timeout_s, interrumpir_con=interrumpir_con)


def _fotos_como_contenido(resultado):
    """Resultado de ver_camara -> texto (sin las imagenes) + una imagen por foto, para que el modelo las vea."""
    if "error" in resultado:
        return [json.dumps(resultado, ensure_ascii=False)]
    fotos = resultado.get("fotos", [])
    resumen = {k: v for k, v in resultado.items() if k != "fotos"}
    resumen["fotos"] = [{k: v for k, v in f.items() if k != "jpeg_base64"} for f in fotos]
    contenido = [json.dumps(resumen, ensure_ascii=False)]
    for indice, foto in enumerate(fotos, 1):
        contenido.append("Foto {}: {} | t={} s | pose {} | personas detectadas: {}".format(
            indice, foto.get("etiqueta"), foto.get("t"), foto.get("pose"),
            json.dumps(foto.get("personas", []), ensure_ascii=False)))
        contenido.append(Image(data=base64.b64decode(foto["jpeg_base64"]), format="jpeg"))
    return contenido


@servidor.tool()
async def ver_camara(modo: str = "actual", n: int = 4, intervalo_s: float = 0.5) -> list[str | Image]:
    """Fotos de lo que ve la camara del robot (90 grados, al frente), con la hora, la pose y las
    personas que detecto YOLO en cada una. Para DECIDIR, no para moverte: la seguridad del robot manda.
    - modo="actual": 1 foto del frente.
    - modo="rafaga": n fotos del frente (max 8) cada intervalo_s, sin moverse: ver si alguien se
      acerca, se aleja o esta quieto.
    - modo="barrido": el robot gira a +45 y -45 grados y vuelve (3 fotos: izquierda, derecha, frente)
      cubriendo 180 grados. Con una tarea en marcha no gira: devuelve las fotos del ultimo escaneo de
      seguridad por personas (si hubo) y una actual.
    Cada foto son ~400 tokens: pide solo las que necesites."""
    resultado = await _en_hilo(herramientas.ver_camara, modo=modo, n=n, intervalo_s=intervalo_s)
    return _fotos_como_contenido(resultado)


@servidor.tool()
async def reverificar_personas() -> dict:
    """Durante una parada por persona: el robot olvida lo que su camara no confirmo en el ultimo
    segundo y hace YA el escaneo de 180 grados. Sigue solo si su camara no ve a nadie a menos de 3 m;
    si ve a alguien, sigue esperando. Usalo cuando en las fotos no hay ninguna persona (deteccion
    falsa) o la persona ya se fue. El resultado llega con esperar_tarea (persona_se_aparto o
    persona_durante_escaneo)."""
    return await _en_hilo(herramientas.reverificar_personas)


@servidor.tool()
async def olvidar_obstaculos_recientes(radio_m: float = 3.0, segundos: float = 120.0) -> dict:
    """Borra del mapa los obstaculos marcados en los ultimos 'segundos' a menos de radio_m del robot
    (una persona o una caja que ya no estan). No borra paredes ni lo marcado antes; lo que siga ahi
    lo vuelven a marcar los sensores al instante. Usalo tras sin_ruta si las fotos muestran libre el
    paso que el mapa da por cerrado, y despues reintenta ir_a."""
    return await _en_hilo(herramientas.olvidar_obstaculos_recientes, radio_m=radio_m, segundos=segundos)


if __name__ == "__main__":
    servidor.run()
