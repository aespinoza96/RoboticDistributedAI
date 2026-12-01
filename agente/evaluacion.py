"""Evaluacion del agente CON y SIN vision (fase C de docs/plan-vision-agente.md).

Corre las mismas ordenes varias veces con cada variante, alternandolas, y cada prueba empieza
igual: el robot vuelve a su pose de salida con el mapa y la memoria vacios (reiniciar_robot).
Mientras corre, escucha los eventos del robot para medir paradas por personas y tiempos.

    .venv/bin/python agente/evaluacion.py --repeticiones 3
    .venv/bin/python agente/evaluacion.py --ordenes "Vaya al punto de entrega 3" --variantes con sin

COSTE: cada prueba es una mision completa del agente (llamadas reales a la API de Claude). Con los
valores por defecto son 2 ordenes x 2 variantes x 3 repeticiones = 12 misiones. El script dice
cuantas va a correr y pide confirmacion (o --si).

El peaton de mir100_solo_pedestrian.wbt sigue su ronda entre pruebas (no se reinicia): cada prueba
se lo cruza en un punto distinto de su ronda. Por eso conviene varias repeticiones y alternar variantes.

Resultado: agente/registros/evaluacion_<fecha>/ con resultados.csv, resultados.json y un resumen.
"""
import argparse
import asyncio
import csv
import datetime
import json
import os
import statistics
import sys
import threading
import time

DIRECTORIO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIRECTORIO)

import agente  # noqa: E402
import herramientas  # noqa: E402
from robot_cliente import RobotCliente, RobotError  # noqa: E402

ORDENES_POR_DEFECTO = ["Vaya al punto de entrega 1", "Vaya al punto de entrega 3"]


class Escucha:
    """Guarda en segundo plano todos los eventos del robot (con su tiempo simulado)."""

    def __init__(self):
        self.eventos = []
        self._parar = threading.Event()
        self._hilo = threading.Thread(target=self._bucle, daemon=True)

    def __enter__(self):
        self._hilo.start()
        return self

    def __exit__(self, *exc):
        self._parar.set()
        self._hilo.join(timeout=3)

    def _bucle(self):
        try:
            with RobotCliente() as robot:
                while not self._parar.is_set():
                    evento = robot.esperar_evento(timeout=0.5)
                    if evento is not None:
                        self.eventos.append(evento)
        except RobotError as error:
            self.eventos.append({"evento": "error_escucha", "t": None, "datos": {"detalle": str(error)}})


def metricas_de_eventos(eventos):
    """Paradas por personas, tiempo detenido por ellas, fallos por motivo y duracion simulada."""
    paradas, detenido, abierta = 0, 0.0, None
    holguras, motivos, tiempos = [], {}, []
    for evento in eventos:
        nombre, t, datos = evento.get("evento"), evento.get("t"), evento.get("datos", {})
        if t is not None:
            tiempos.append(t)
        if nombre == "persona_cerca":
            paradas += 1
            abierta = t if abierta is None else abierta
            if "holgura" in datos:
                holguras.append(datos["holgura"])
        elif nombre in ("persona_se_aparto", "tarea_terminada") and abierta is not None and t is not None:
            detenido += t - abierta
            abierta = None
        if nombre == "tarea_terminada":
            motivo = datos.get("motivo")
            motivos[motivo] = motivos.get(motivo, 0) + 1
    return {"paradas_persona": paradas, "tiempo_detenido_personas_s": round(detenido, 1),
            "holgura_minima_en_parada_m": min(holguras) if holguras else None,
            "tareas_por_motivo": motivos,
            "duracion_simulada_s": round(max(tiempos) - min(tiempos), 1) if len(tiempos) > 1 else None}


def llamadas_por_herramienta(bitacora):
    cuenta = {}
    for entrada in bitacora:
        if entrada.get("tipo") == "llamada":
            cuenta[entrada["herramienta"]] = cuenta.get(entrada["herramienta"], 0) + 1
    return cuenta


async def una_prueba(orden, con_vision, opciones):
    reinicio = herramientas.reiniciar_robot()
    if "error" in reinicio:
        raise RobotError(reinicio["error"])
    await asyncio.sleep(2.0)                                  # que el robot se asiente y vea alrededor
    inicio = time.monotonic()
    with Escucha() as escucha:
        mision = await agente.ejecutar(orden, opciones.max_pasos, opciones.max_movimientos, opciones.minutos,
                                       opciones.esfuerzo, opciones.max_sin_progreso, con_vision=con_vision)
        await asyncio.sleep(1.0)
    bitacora = agente.guardar(mision)
    llamadas = llamadas_por_herramienta(mision.bitacora)
    return {"orden": orden, "variante": "con" if con_vision else "sin", "resultado": mision.reporte["resultado"],
            "motivo": mision.reporte.get("motivo"), "tiempo_real_s": round(time.monotonic() - inicio, 1),
            "movimientos": mision.movimientos, "llamadas_vision": sum(llamadas.get(h, 0) for h in agente.HERRAMIENTAS_DE_VISION),
            "llamadas": llamadas, "tokens_entrada": mision.tokens.get("input_tokens", 0),
            "tokens_salida": mision.tokens.get("output_tokens", 0),
            "tokens_cache_leidos": mision.tokens.get("cache_read_input_tokens", 0),
            **metricas_de_eventos(escucha.eventos), "bitacora": bitacora}


def resumen(filas):
    lineas = []
    for orden in dict.fromkeys(f["orden"] for f in filas):
        for variante in ("con", "sin"):
            grupo = [f for f in filas if f["orden"] == orden and f["variante"] == variante]
            if not grupo:
                continue
            exitos = sum(f["resultado"] == "exito" for f in grupo)
            media = lambda clave: statistics.mean(f[clave] for f in grupo if f[clave] is not None) \
                if any(f[clave] is not None for f in grupo) else float("nan")  # noqa: E731
            lineas.append("{:32s} {:3s} vision | exito {}/{} | tiempo sim {:6.1f} s | detenido por personas {:5.1f} s | "
                          "paradas {:.1f} | tokens entrada {:8.0f} | llamadas vision {:.1f}".format(
                              orden[:32], variante, exitos, len(grupo), media("duracion_simulada_s"),
                              media("tiempo_detenido_personas_s"), media("paradas_persona"), media("tokens_entrada"),
                              media("llamadas_vision")))
    return "\n".join(lineas)


def main():
    agente.cargar_env()
    parser = argparse.ArgumentParser(description="Evaluacion del agente con y sin vision")
    parser.add_argument("--ordenes", nargs="+", default=ORDENES_POR_DEFECTO)
    parser.add_argument("--variantes", nargs="+", choices=["con", "sin"], default=["con", "sin"])
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--esfuerzo", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--minutos", type=float, default=10.0)
    parser.add_argument("--max-pasos", type=int, default=40)
    parser.add_argument("--max-movimientos", type=int, default=20)
    parser.add_argument("--max-sin-progreso", type=int, default=3)
    parser.add_argument("--si", action="store_true", help="No pedir confirmacion")
    opciones = parser.parse_args()

    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        print("Falta ANTHROPIC_API_KEY (en el entorno o en el .env de la raiz del repo).")
        return 1
    plan = [(orden, variante == "con") for _ in range(opciones.repeticiones) for orden in opciones.ordenes
            for variante in opciones.variantes]
    print("Se van a correr {} misiones del agente (llamadas reales a la API, con coste).".format(len(plan)))
    if not opciones.si and input("Continuar? [s/N] ").strip().lower() not in ("s", "si", "y", "yes"):
        return 1

    carpeta = os.path.join(DIRECTORIO, "registros", datetime.datetime.now().strftime("evaluacion_%Y%m%d_%H%M%S"))
    os.makedirs(carpeta, exist_ok=True)
    filas = []
    for indice, (orden, con_vision) in enumerate(plan, 1):
        print("\n=== Prueba {}/{}: {} | {} vision ===".format(indice, len(plan), orden, "con" if con_vision else "sin"))
        try:
            fila = asyncio.run(una_prueba(orden, con_vision, opciones))
        except RobotError as error:
            print("Sin robot: {}".format(error))
            break
        filas.append(fila)
        with open(os.path.join(carpeta, "resultados.json"), "w", encoding="utf-8") as archivo:
            json.dump(filas, archivo, ensure_ascii=False, indent=2)
    herramientas.parar()
    if not filas:
        return 1
    columnas = [c for c in filas[0] if c not in ("llamadas", "tareas_por_motivo")]
    with open(os.path.join(carpeta, "resultados.csv"), "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(filas)
    texto = resumen(filas)
    with open(os.path.join(carpeta, "resumen.txt"), "w", encoding="utf-8") as archivo:
        archivo.write(texto + "\n")
    print("\n" + texto + "\nResultados en {}".format(carpeta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
