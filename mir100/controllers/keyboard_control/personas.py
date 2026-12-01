"""Ubicar personas detectadas por YOLO en el marco del robot.

El recuadro de YOLO da la DIRECCION (columna del centro en la imagen de la camara).
La DISTANCIA sale, en este orden, de los puntos de la camara de profundidad (hasta
1.95 m) o del LiDAR (las piernas cortan su plano) que caen dentro del ancho angular
del recuadro; si no hay, se estima por la altura del recuadro con una persona de
ALTURA_PERSONA metros (camara pinhole), acotada al alcance de la camara. Esa ultima
estimacion es aproximada: un recuadro cortado o una persona sentada la exageran.

Con eso el controlador decide (VigilanciaPersonas + EscaneoPersonas): detenerse al instante
si hay una persona delante o a los lados a menos de 2 m, y seguir solo cuando nadie queda a
menos de 3 m y un escaneo de 180 grados lo confirma. Sin dependencias de Webots.
"""
import math

import numpy as np

import lidar

POSICION_CAMARA_X = 0.4376   # m: bodySlot (0.037646) + JetBotRaspberryPiCamera (0.4), mirando al frente
ALTURA_PERSONA = 1.7         # m, para estimar la distancia por el tamano del recuadro
ALCANCE_CAMARA = 10.0        # m (far de la camara en el mundo)
# Persona DETRAS de un obstaculo (una cinta, una mesa): el primer eco del LiDAR en su direccion es el
# obstaculo, no sus piernas, y la pondria mas cerca de lo que esta. Si el LiDAR da menos que esto por la
# distancia estimada por la altura del recuadro (y el recuadro no esta cortado por el borde de la imagen),
# se usa la estimacion por altura. Medido en Webots: el peaton a ~4 m detras de la cinta de y -1.05
# aparecia "a 2 m", sobre la cinta, y paraba al robot sin motivo.
FACTOR_OCLUSION = 0.6
MARGEN_BORDE_PX = 3          # recuadro a menos de esto del borde superior o inferior = persona cortada


def _distancia_en_recuadro(puntos_xy, a_izq, a_der):
    if puntos_xy is None or not len(puntos_xy[0]):
        return None
    xs = np.asarray(puntos_xy[0], dtype=float) - POSICION_CAMARA_X
    ys = np.asarray(puntos_xy[1], dtype=float)
    angulos = np.arctan2(ys, xs)
    dentro = (xs > 0.05) & (angulos <= a_izq) & (angulos >= a_der)
    if np.count_nonzero(dentro) < 3:
        return None
    return float(np.percentile(np.hypot(xs[dentro], ys[dentro]), 20))


def ubicar(caja, ancho, alto, fov, puntos_xy=None, puntos_lidar=None):
    """caja = (x1, y1, x2, y2) en pixeles. puntos_xy = (xs, ys) de obstaculos de la
    profundidad en el marco del robot, o None. Devuelve un dict con x, y (marco del
    robot), distancia (desde la camara), holgura (al borde del robot), angulo
    (grados, + = izquierda) y fuente: "profundidad", "lidar", "tamano_tras_obstaculo" (el LiDAR
    choca con algo delante de la persona) o "tamano_aproximado" (sin profundidad ni LiDAR).
    Las dos "tamano_*" son estimaciones: solo cuentan mientras la camara las ve."""
    x1, y1, x2, y2 = [float(v) for v in caja]
    focal = (ancho / 2.0) / math.tan(fov / 2.0)
    centro = (ancho - 1) / 2.0
    angulo = math.atan2(-((x1 + x2) / 2.0 - centro), focal)
    a_izq = math.atan2(-(x1 - centro), focal)
    a_der = math.atan2(-(x2 - centro), focal)

    por_tamano = min(ALCANCE_CAMARA, focal * ALTURA_PERSONA / max(1.0, y2 - y1))
    distancia, fuente = _distancia_en_recuadro(puntos_xy, a_izq, a_der), "profundidad"
    if distancia is None:
        distancia, fuente = _distancia_en_recuadro(puntos_lidar, a_izq, a_der), "lidar"
    # Vale para la profundidad y para el LiDAR: lo primero que miden dentro del recuadro puede ser una
    # mesa o una cinta DELANTE de la persona (en Webots: el peaton a ~8 m detras de una mesa salia "a
    # 1.6 m" por las patas de la mesa en la profundidad, y el robot no podia ni girar).
    recuadro_entero = y1 > MARGEN_BORDE_PX and y2 < alto - 1 - MARGEN_BORDE_PX
    if distancia is not None and recuadro_entero and distancia < FACTOR_OCLUSION * por_tamano:
        distancia, fuente = por_tamano, "tamano_tras_obstaculo"
    if distancia is None:
        distancia, fuente = por_tamano, "tamano_aproximado"

    px = POSICION_CAMARA_X + distancia * math.cos(angulo)
    py = distancia * math.sin(angulo)
    holgura = math.hypot(max(abs(px) - lidar.MEDIO_LARGO, 0.0), max(abs(py) - lidar.MEDIO_ANCHO, 0.0))
    return {"x": px, "y": py, "distancia": distancia, "holgura": holgura,
            "angulo": math.degrees(angulo), "fuente": fuente}



def _mas_cercana(personas):
    return min(personas, key=lambda p: p["holgura"]) if personas else None


class VigilanciaPersonas:
    """Regla de seguridad ante personas (sin Webots, para poder probarla).

    - Parada: una persona DELANTE o A LOS LADOS (|angulo| <= angulo_grados) a menos de
      distancia_parada_m de holgura detiene al robot al instante, sin esperar ninguna orden.
    - Zona libre: la parada se levanta cuando NADIE (en cualquier direccion) queda a menos de
      distancia_libre_m durante libre_s seguidos. Despues el controlador hace un escaneo de
      180 grados (EscaneoPersonas) antes de seguir; si ahi aparece alguien, reactivar().

    Una distancia estimada solo por el tamano del recuadro ("tamano_aproximado" o
    "tamano_tras_obstaculo") es poco fiable: cuenta mientras se ve (visto_hace <= max_visto_tamano_s),
    no desde la memoria.
    """

    def __init__(self, distancia_parada_m, angulo_grados, distancia_libre_m, libre_s, max_visto_tamano_s=0.5):
        self.distancia_parada_m = distancia_parada_m
        self.angulo_grados = angulo_grados
        self.distancia_libre_m = distancia_libre_m
        self.libre_s = libre_s
        self.max_visto_tamano_s = max_visto_tamano_s
        self.ocupada = False          # True desde la parada hasta que la zona libre lleva libre_s sin nadie
        self.ultima_presencia = None  # ultimo instante con alguien a menos de distancia_libre_m

    def _fiable(self, p):
        return not str(p.get("fuente", "")).startswith("tamano") or p.get("visto_hace", 0.0) <= self.max_visto_tamano_s

    def en_zona(self, personas):
        """Personas que provocan la parada: delante o a los lados, a menos de distancia_parada_m."""
        return [p for p in personas if p["holgura"] < self.distancia_parada_m
                and abs(p["angulo"]) <= self.angulo_grados and self._fiable(p)]

    def cerca(self, personas):
        """Personas que impiden seguir: a menos de distancia_libre_m, en cualquier direccion."""
        return [p for p in personas if p["holgura"] < self.distancia_libre_m and self._fiable(p)]

    def reactivar(self, t):
        """Alguien aparecio durante el escaneo: la zona vuelve a estar ocupada."""
        self.ocupada = True
        self.ultima_presencia = t

    def actualizar(self, personas, t):
        """Devuelve (accion, persona mas cercana relevante).

        accion = "detener" al entrar alguien en la zona de parada (una vez por encuentro),
        "libre" cuando nadie queda a menos de distancia_libre_m durante libre_s, o None.
        """
        dentro = self.en_zona(personas)
        cerca = self.cerca(personas)
        if cerca:
            self.ultima_presencia = t
        if dentro and not self.ocupada:
            self.ocupada = True
            self.ultima_presencia = t
            return "detener", _mas_cercana(dentro)
        if self.ocupada and not cerca and t - self.ultima_presencia >= self.libre_s:
            self.ocupada = False
            return "libre", None
        return None, _mas_cercana(dentro or cerca)


def maniobra_que_aleja(tipo, objetivo, personas_cerca):
    """Durante una parada por persona, una maniobra se permite si no acerca el robot a nadie:
    - "girar" en el sitio: el centro no se mueve (las esquinas barren ~0.1 m, muy por debajo de los 2 m);
    - "avanzar" hacia ATRAS (objetivo < 0) si todas las personas cercanas estan por delante
      (|angulo| < 90 grados): retroceder las aleja. Con alguien detras, no.
    Avanzar hacia delante nunca. Devuelve (permitida, motivo)."""
    if tipo == "girar":
        return True, "girar en el sitio no acerca el robot a nadie"
    if tipo == "avanzar" and objetivo < 0:
        detras = [p for p in personas_cerca if abs(p["angulo"]) >= 90.0]
        if detras:
            return False, "hay una persona detras (angulo {:.0f}): retroceder la acercaria".format(detras[0]["angulo"])
        return True, "retroceder aleja el robot de las personas, que estan delante"
    return False, "avanzar hacia delante no se permite con una persona cerca"


class EscaneoPersonas:
    """Escaneo de 180 grados antes de seguir: girar en el sitio por objetivos acumulados (grados,
    + = izquierda) y volver al rumbo inicial. Con la camara de 90 grados, mirar a +45 y a -45 cubre
    de -90 a +90 (delante y los dos lados). paso() recibe lo girado desde la llamada anterior (rad)
    y devuelve la velocidad de giro, o None al terminar."""

    def __init__(self, objetivos_grados=(45.0, -45.0, 0.0), omega_max=0.30, omega_min=0.08, tolerancia_grados=2.0):
        self.objetivos = [math.radians(g) for g in objetivos_grados]
        self.omega_max = omega_max
        self.omega_min = omega_min
        self.tolerancia = math.radians(tolerancia_grados)
        self.indice = 0
        self.girado = 0.0

    @property
    def terminado(self):
        return self.indice >= len(self.objetivos)

    def paso(self, delta_rad):
        self.girado += delta_rad
        while not self.terminado and abs(self.objetivos[self.indice] - self.girado) < self.tolerancia:
            self.indice += 1
        if self.terminado:
            return None
        resto = self.objetivos[self.indice] - self.girado
        return math.copysign(min(self.omega_max, max(self.omega_min, abs(resto) * 1.5)), resto)
