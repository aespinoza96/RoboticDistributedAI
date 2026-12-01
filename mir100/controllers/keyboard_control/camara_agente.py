"""Fotos de la camara para el agente (orden ver_camara del puente). Sin dependencias de Webots.

Modos:
- "actual": una foto del frente, ya.
- "rafaga": n fotos del frente cada intervalo_s (tiempo simulado), sin moverse: sirve para ver si
  alguien se acerca o se aleja.
- "barrido": gira en el sitio a +45, -45 y vuelve al rumbo (personas.EscaneoPersonas) y toma una foto
  en cada punto. Con la camara de 90 grados cubre de -90 a +90 (delante y los dos lados).

El controlador llama a paso() en cada paso de simulacion con el tiempo y lo girado, aplica el giro
que devuelve (pasando siempre por la capa de seguridad) y, si paso() pide una foto, la toma.
"""
import personas

MODOS = ("actual", "rafaga", "barrido")
RAFAGA_MAX = 8
BARRIDO_OBJETIVOS = (45.0, -45.0, 0.0)
BARRIDO_ETIQUETAS = ("izquierda 45 grados", "derecha 45 grados", "frente")
TIEMPO_MAXIMO_S = 30.0     # simulado: si no termina (giro bloqueado), se devuelve lo que haya


class TrabajoCamara:
    def __init__(self, modo, t, n=4, intervalo_s=0.5, omega=0.30):
        if modo not in MODOS:
            raise ValueError("modo debe ser uno de: {}".format(", ".join(MODOS)))
        self.modo = modo
        self.inicio = t
        self.n = 1 if modo == "actual" else max(1, min(RAFAGA_MAX, int(n)))
        self.intervalo = max(0.2, min(2.0, float(intervalo_s)))
        self.proxima = t
        self.fotos_pedidas = 0
        self.escaneo = personas.EscaneoPersonas(BARRIDO_OBJETIVOS, omega) if modo == "barrido" else None
        self.terminado = False
        self.incompleto = False

    @property
    def mueve_el_robot(self):
        return self.modo == "barrido"

    def paso(self, t, giro_delta=0.0):
        """Devuelve (omega, etiqueta): giro a aplicar (0 si no gira) y la etiqueta de la foto a tomar
        en este paso (o None). Marca terminado cuando ya no hay nada que hacer."""
        if self.terminado:
            return 0.0, None
        if t - self.inicio > TIEMPO_MAXIMO_S:
            self.terminado, self.incompleto = True, True
            return 0.0, None
        if self.escaneo is None:
            if t + 1e-9 < self.proxima:
                return 0.0, None
            self.fotos_pedidas += 1
            self.proxima = t + self.intervalo
            if self.fotos_pedidas >= self.n:
                self.terminado = True
            etiqueta = "frente" if self.modo == "actual" else "frente, foto {} de {}".format(self.fotos_pedidas, self.n)
            return 0.0, etiqueta
        antes = self.escaneo.indice
        omega = self.escaneo.paso(giro_delta)
        etiqueta = BARRIDO_ETIQUETAS[antes] if self.escaneo.indice > antes else None
        if omega is None:
            self.terminado = True
            return 0.0, etiqueta
        return omega, etiqueta
