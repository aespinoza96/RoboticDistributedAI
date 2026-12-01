"""Mapa de ocupacion 2D del MiR100 (log-odds), portado de DistributedAI/Proyecto/mir100/mapping.py.

Dos capas en el mismo marco del mundo:
- LiDAR: cada rayo marca libre el espacio que atraviesa y ocupada la celda donde
  impacta. Un rayo sin eco limpia hasta MAX_RANGO_LIBRE.
- Alto (camara de profundidad): solo impactos. Va aparte porque los rayos del LiDAR
  pasan por DEBAJO de una mesa y, en la misma capa, borrarian la tabla del mapa.

Ocupado = ocupado en cualquiera de las dos. Las celdas desconocidas se planifican
como libres (optimista): el robot va hacia lo que no conoce y replanifica al verlo.

Memoria espacial: guardar() / cargar() conservan las dos capas entre ejecuciones, asi
el robot arranca conociendo las paredes que ya vio (antes el mapa empezaba vacio).

Pose = (x, y, yaw) en el mundo (Z arriba), yaw en rad. Sin dependencias de Webots.
"""
import math
import os

import numpy as np

import lidar

X_MIN, Y_MIN = -10.0, -7.0        # arena de 19 x 13 m centrada en el origen, con margen
ANCHO, ALTO = 20.0, 14.0
RESOLUCION = 0.1                  # m por celda
MAX_RANGO_LIBRE = 6.0             # hasta donde un rayo limpia espacio libre
MAX_RANGO_IMPACTO = 4.0           # impactos mas lejanos no marcan ocupado: de lejos los rayos son
                                  # escasos y sus puntos sueltos, inflados, cerraban pasillos que existen

LOG_ODDS_IMPACTO = 0.85
LOG_ODDS_LIBRE = -0.4
LOG_ODDS_MIN, LOG_ODDS_MAX = -4.0, 4.0
UMBRAL_OCUPADO = 0.6
LOG_ODDS_ALTO = 0.35              # la profundidad da muchos puntos por celda: sube de a poco
UMBRAL_ALTO = 0.6                 # ~2 lecturas para marcar una celda alta
LOG_ODDS_ALTO_LIBRE = 0.35        # la profundidad ve a traves de la celda: baja lo mismo que sube
DESPEJE_ALTO_MIN_M = 1.0          # m desde la camara: mas cerca, su campo vertical no llega a 1 m de altura
                                  # (una mesa pegada al robot no se ve), asi que ahi no se borra nada
BINS_DESPEJE = 60                 # direcciones (~2 grados) en las que se mide hasta donde se ve libre


def desplazamientos_disco(radio_celdas):
    return [(df, dc) for df in range(-radio_celdas, radio_celdas + 1)
            for dc in range(-radio_celdas, radio_celdas + 1) if df * df + dc * dc <= radio_celdas * radio_celdas]


def dilatar(mascara, radio_celdas):
    """Engorda las celdas True con un disco (sin scipy)."""
    if radio_celdas <= 0:
        return mascara.copy()
    filas, columnas = mascara.shape
    resultado = np.zeros_like(mascara)
    for df, dc in desplazamientos_disco(radio_celdas):
        origen_f = slice(max(0, -df), min(filas, filas - df))
        destino_f = slice(max(0, df), min(filas, filas + df))
        origen_c = slice(max(0, -dc), min(columnas, columnas - dc))
        destino_c = slice(max(0, dc), min(columnas, columnas + dc))
        resultado[destino_f, destino_c] |= mascara[origen_f, origen_c]
    return resultado


def fuera_de_zonas(xs, ys, excluir):
    """Mascara de los puntos (mundo) que NO caen en ningun disco (x, y, radio) de excluir."""
    dejar = np.ones(len(xs), dtype=bool)
    for ex, ey, radio in excluir or ():
        dejar &= np.hypot(xs - ex, ys - ey) > radio
    return dejar


def robot_a_mundo(pose, x, y):
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return px + c * x - s * y, py + s * x + c * y


class Mapa:
    def __init__(self, x_min=X_MIN, y_min=Y_MIN, ancho=ANCHO, alto=ALTO, resolucion=RESOLUCION):
        self.x_min, self.y_min, self.resolucion = x_min, y_min, resolucion
        self.columnas = int(round(ancho / resolucion))
        self.filas = int(round(alto / resolucion))
        self.log_odds = np.zeros((self.filas, self.columnas), dtype=np.float32)
        self.alto = np.zeros((self.filas, self.columnas), dtype=np.float32)
        # Instante (simulado) en que cada celda paso a ocupada; -inf = desde siempre o libre. Permite
        # olvidar_recientes(): borrar lo marcado hace poco (una persona, una caja de paso) sin tocar paredes.
        self.ocupado_desde = np.full((self.filas, self.columnas), -np.inf)

    def celda(self, x, y):
        return int(math.floor((y - self.y_min) / self.resolucion)), int(math.floor((x - self.x_min) / self.resolucion))

    def centro(self, fila, columna):
        return self.x_min + (columna + 0.5) * self.resolucion, self.y_min + (fila + 0.5) * self.resolucion

    def dentro(self, fila, columna):
        return 0 <= fila < self.filas and 0 <= columna < self.columnas

    def ocupado(self):
        return (self.log_odds > UMBRAL_OCUPADO) | (self.alto > UMBRAL_ALTO)

    def conocido(self):
        return (self.log_odds != 0.0) | (self.alto > 0.0)

    def _celdas_unicas(self, xs, ys):
        columnas = np.floor((xs - self.x_min) / self.resolucion).astype(np.int64)
        filas = np.floor((ys - self.y_min) / self.resolucion).astype(np.int64)
        validas = (filas >= 0) & (filas < self.filas) & (columnas >= 0) & (columnas < self.columnas)
        return np.unique(filas[validas] * self.columnas + columnas[validas])

    def _anotar_tiempos(self, t, antes):
        ahora = self.ocupado()
        self.ocupado_desde[ahora & ~antes] = t
        self.ocupado_desde[~ahora] = -np.inf

    def olvidar_recientes(self, x, y, radio, desde_t):
        """Borra (vuelve a desconocido) las celdas a menos de radio de (x, y) que pasaron a ocupadas en
        o despues de desde_t. Lo que siga ahi lo vuelven a marcar los sensores en la siguiente lectura."""
        filas = (np.arange(self.filas) + 0.5) * self.resolucion + self.y_min
        columnas = (np.arange(self.columnas) + 0.5) * self.resolucion + self.x_min
        cerca = np.hypot(columnas[None, :] - x, filas[:, None] - y) <= radio
        olvidar = cerca & self.ocupado() & (self.ocupado_desde >= desde_t)
        self.log_odds[olvidar] = 0.0
        self.alto[olvidar] = 0.0
        self.ocupado_desde[olvidar] = -np.inf
        return int(np.count_nonzero(olvidar))

    def actualizar_lidar(self, pose, rangos, primer_angulo, posicion_sensor, rango_maximo, fov_grados=lidar.FOV_GRADOS,
                         excluir=None, t=None):
        """excluir = [(x, y, radio)] en el mundo: impactos ahi no marcan ocupado (personas: si no, al
        caminar dejan un rastro de "obstaculos" que cierra pasillos; el espacio libre si se marca)."""
        r = np.asarray(rangos, dtype=np.float64)
        total = len(r)
        if total < 2:
            return
        antes = self.ocupado() if t is not None else None
        angulos = np.radians(primer_angulo + np.arange(total) * fov_grados / (total - 1))
        sin_eco = np.isposinf(r)
        usar = sin_eco | (np.isfinite(r) & (r > lidar.RANGO_MINIMO_VALIDO))
        r, angulos, sin_eco = r[usar], angulos[usar], sin_eco[usar]
        eco = ~sin_eco & (r < rango_maximo * 0.999)
        largo_libre = np.minimum(np.where(eco, r, MAX_RANGO_LIBRE), MAX_RANGO_LIBRE)
        impacto = eco & (r <= MAX_RANGO_IMPACTO)

        ox, oy = robot_a_mundo(pose, *posicion_sensor)
        direccion = pose[2] + angulos
        dx, dy = np.cos(direccion), np.sin(direccion)

        distancias = np.arange(0.0, MAX_RANGO_LIBRE, self.resolucion * 0.5)
        mascara = distancias[None, :] < (largo_libre[:, None] - self.resolucion)
        libres = self._celdas_unicas((ox + dx[:, None] * distancias[None, :])[mascara],
                                     (oy + dy[:, None] * distancias[None, :])[mascara])
        ix, iy = ox + dx[impacto] * r[impacto], oy + dy[impacto] * r[impacto]
        if excluir:
            dejar = fuera_de_zonas(ix, iy, excluir)
            ix, iy = ix[dejar], iy[dejar]
        impactos = self._celdas_unicas(ix, iy)
        libres = np.setdiff1d(libres, impactos, assume_unique=True)

        plano = self.log_odds.reshape(-1)
        plano[libres] += LOG_ODDS_LIBRE
        plano[impactos] += LOG_ODDS_IMPACTO
        np.clip(self.log_odds, LOG_ODDS_MIN, LOG_ODDS_MAX, out=self.log_odds)
        if t is not None:
            self._anotar_tiempos(t, antes)

    def actualizar_alto(self, pose, xs_robot, ys_robot, excluir=None, despejar=None, t=None):
        """Puntos de obstaculo de la camara de profundidad, en el marco del robot. excluir como en
        actualizar_lidar. despejar = (x_camara, fov_rad, rango_max) de esa misma lectura: borra lo
        que la camara ve libre (ver _despejar_alto). Sin el, la capa no se borraria nunca."""
        antes = self.ocupado() if t is not None else None
        if despejar is not None:
            self._despejar_alto(pose, np.asarray(xs_robot, dtype=float), np.asarray(ys_robot, dtype=float), *despejar)
        if len(xs_robot) == 0:
            if t is not None:
                self._anotar_tiempos(t, antes)
            return
        c, s = math.cos(pose[2]), math.sin(pose[2])
        xs = pose[0] + c * np.asarray(xs_robot) - s * np.asarray(ys_robot)
        ys = pose[1] + s * np.asarray(xs_robot) + c * np.asarray(ys_robot)
        if excluir:
            dejar = fuera_de_zonas(xs, ys, excluir)
            xs, ys = xs[dejar], ys[dejar]
        plano = self.alto.reshape(-1)
        plano[self._celdas_unicas(xs, ys)] += LOG_ODDS_ALTO
        np.clip(self.alto, 0.0, LOG_ODDS_MAX, out=self.alto)
        if t is not None:
            self._anotar_tiempos(t, antes)

    def guardar(self, ruta):
        """Guarda el mapa (memoria espacial) en un .npz. Escritura atomica: un corte no deja un archivo roto."""
        temporal = ruta + ".tmp"
        with open(temporal, "wb") as archivo:
            np.savez(archivo, log_odds=self.log_odds, alto=self.alto,
                     origen=np.array([self.x_min, self.y_min]), resolucion=self.resolucion)
        os.replace(temporal, ruta)

    def cargar(self, ruta):
        """Carga un mapa guardado con guardar(). ValueError si su geometria no es la de este mapa."""
        with np.load(ruta) as datos:
            origen = datos["origen"]
            misma_geometria = (datos["log_odds"].shape == self.log_odds.shape and datos["alto"].shape == self.alto.shape
                               and np.allclose(origen, [self.x_min, self.y_min])
                               and math.isclose(float(datos["resolucion"]), self.resolucion))
            if not misma_geometria:
                raise ValueError("el mapa guardado tiene otro origen, tamano o resolucion")
            self.log_odds[...] = datos["log_odds"]
            self.alto[...] = datos["alto"]
            self.ocupado_desde[...] = -np.inf

    def _despejar_alto(self, pose, xs_robot, ys_robot, x_camara, fov, rango_maximo):
        """En cada direccion de la camara, las celdas entre DESPEJE_ALTO_MIN_M y el primer obstaculo
        que ve (o su alcance si no ve ninguno) estan libres: baja su valor "alto". Asi un obstaculo
        alto que se fue (una persona, una caja movida) deja de cerrar pasillos; lo que la camara
        sigue viendo, y lo que esta detras, no se toca."""
        limite = np.full(BINS_DESPEJE, rango_maximo * 0.95)
        if len(xs_robot):
            angulos = np.arctan2(ys_robot, xs_robot - x_camara)
            distancias = np.hypot(xs_robot - x_camara, ys_robot)
            indices = np.floor((angulos + fov / 2.0) / fov * BINS_DESPEJE).astype(np.int64)
            dentro = (indices >= 0) & (indices < BINS_DESPEJE)
            np.minimum.at(limite, indices[dentro], distancias[dentro])
        centros = -fov / 2.0 + (np.arange(BINS_DESPEJE) + 0.5) * fov / BINS_DESPEJE
        pasos = np.arange(DESPEJE_ALTO_MIN_M, rango_maximo, self.resolucion * 0.5)
        mascara = pasos[None, :] < (limite[:, None] - 1.5 * self.resolucion)
        if not mascara.any():
            return
        rx = (x_camara + np.cos(centros)[:, None] * pasos[None, :])[mascara]
        ry = (np.sin(centros)[:, None] * pasos[None, :])[mascara]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        celdas = self._celdas_unicas(pose[0] + c * rx - s * ry, pose[1] + s * rx + c * ry)
        plano = self.alto.reshape(-1)
        plano[celdas] -= LOG_ODDS_ALTO_LIBRE
        np.clip(self.alto, 0.0, LOG_ODDS_MAX, out=self.alto)
