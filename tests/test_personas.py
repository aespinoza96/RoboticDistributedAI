"""Tests de la ubicacion de personas y de la zona que el planificador rodea, sin Webots."""
import math
import os
import sys
import unittest

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "mir100", "controllers", "keyboard_control"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mapa  # noqa: E402
import personas  # noqa: E402
import planificador  # noqa: E402
from test_planificador import simular  # noqa: E402

ANCHO, ALTO, FOV = 640, 480, 1.5708


def caja_para(angulo_grados, distancia, ancho_m=0.5, alto_m=personas.ALTURA_PERSONA):
    """Recuadro de una persona a cierta direccion y distancia de la camara."""
    f = (ANCHO / 2.0) / math.tan(FOV / 2.0)
    cx = (ANCHO - 1) / 2.0 - f * math.tan(math.radians(angulo_grados))
    medio_ancho = f * ancho_m / 2.0 / distancia
    medio_alto = f * alto_m / 2.0 / distancia
    return (cx - medio_ancho, ALTO / 2.0 - medio_alto, cx + medio_ancho, ALTO / 2.0 + medio_alto)


def puntos_persona(angulo_grados, distancia, n=40):
    a = math.radians(angulo_grados)
    xs = personas.POSICION_CAMARA_X + distancia * math.cos(a) + np.random.default_rng(0).normal(0, 0.01, n)
    ys = distancia * math.sin(a) + np.linspace(-0.2, 0.2, n)
    return xs, ys


class TestUbicar(unittest.TestCase):
    def test_persona_al_frente_con_profundidad(self):
        p = personas.ubicar(caja_para(0, 1.0), ANCHO, ALTO, FOV, puntos_persona(0, 1.0))
        self.assertEqual(p["fuente"], "profundidad")
        self.assertAlmostEqual(p["distancia"], 1.0, delta=0.15)
        self.assertAlmostEqual(p["angulo"], 0.0, delta=1.0)
        self.assertAlmostEqual(p["holgura"], personas.POSICION_CAMARA_X + p["distancia"] - 0.445, delta=0.05)

    def test_persona_a_la_izquierda(self):
        p = personas.ubicar(caja_para(30, 1.5), ANCHO, ALTO, FOV, puntos_persona(30, 1.5))
        self.assertAlmostEqual(p["angulo"], 30.0, delta=2.0)
        self.assertGreater(p["y"], 0.5)

    def test_sin_profundidad_estima_por_tamano(self):
        p = personas.ubicar(caja_para(-20, 4.0), ANCHO, ALTO, FOV, None)
        self.assertEqual(p["fuente"], "tamano_aproximado")
        self.assertAlmostEqual(p["distancia"], 4.0, delta=0.1)
        self.assertAlmostEqual(p["angulo"], -20.0, delta=1.0)

    def test_persona_detras_de_una_cinta_no_se_pone_sobre_la_cinta(self):
        # Caso de Webots: el peaton a 4 m detras de una cinta a 2 m; el LiDAR solo ve la cinta.
        cinta = (np.full(60, personas.POSICION_CAMARA_X + 2.0), np.linspace(-1.5, 1.5, 60))
        p = personas.ubicar(caja_para(0, 4.0), ANCHO, ALTO, FOV, None, cinta)
        self.assertEqual(p["fuente"], "tamano_tras_obstaculo")
        self.assertAlmostEqual(p["distancia"], 4.0, delta=0.1)

    def test_persona_detras_de_una_mesa_en_la_profundidad(self):
        # Caso de Webots: el peaton a 8 m; la profundidad dentro de su recuadro ve las patas de una mesa a 1.6 m.
        patas = (np.full(300, personas.POSICION_CAMARA_X + 1.6), np.linspace(-0.5, 0.5, 300))
        p = personas.ubicar(caja_para(0, 8.0), ANCHO, ALTO, FOV, patas)
        self.assertEqual(p["fuente"], "tamano_tras_obstaculo")
        self.assertAlmostEqual(p["distancia"], 8.0, delta=0.2)

    def test_persona_cerca_entera_en_la_profundidad_sigue_mandando(self):
        p = personas.ubicar(caja_para(0, 1.5), ANCHO, ALTO, FOV, puntos_persona(0, 1.5))
        self.assertEqual(p["fuente"], "profundidad")

    def test_las_piernas_en_el_lidar_siguen_mandando(self):
        p = personas.ubicar(caja_para(0, 3.0), ANCHO, ALTO, FOV, None, puntos_persona(0, 2.9))
        self.assertEqual(p["fuente"], "lidar")
        self.assertAlmostEqual(p["distancia"], 2.9, delta=0.15)

    def test_recuadro_cortado_no_se_cambia_por_el_tamano(self):
        # De cerca la camara solo ve parte del cuerpo: el recuadro toca el borde y la altura no sirve.
        x1, y1, x2, y2 = caja_para(0, 4.0)
        cortada = (x1, y1, x2, ALTO - 1)
        cinta = (np.full(300, personas.POSICION_CAMARA_X + 1.2), np.linspace(-1.5, 1.5, 300))
        p = personas.ubicar(cortada, ANCHO, ALTO, FOV, None, cinta)
        self.assertEqual(p["fuente"], "lidar")
        self.assertAlmostEqual(p["distancia"], 1.2, delta=0.15)

    def test_estimacion_tras_obstaculo_solo_cuenta_mientras_se_ve(self):
        v = personas.VigilanciaPersonas(2.0, 120.0, 3.0, 2.0)
        lejos = {"holgura": 1.0, "angulo": 0.0, "fuente": "tamano_tras_obstaculo", "visto_hace": 3.0}
        self.assertEqual(v.en_zona([lejos]), [])

    def test_puntos_fuera_del_recuadro_se_ignoran(self):
        # Hay una pared a la derecha (puntos), pero la persona esta a la izquierda: no se usa la pared.
        pared = (np.full(30, 1.2), np.linspace(-1.5, -1.0, 30))
        p = personas.ubicar(caja_para(25, 3.0), ANCHO, ALTO, FOV, pared)
        self.assertEqual(p["fuente"], "tamano_aproximado")


class TestZonas(unittest.TestCase):
    def test_la_ruta_rodea_a_la_persona(self):
        m = mapa.Mapa()
        nav = planificador.Navegador(m, 0.3, 0.3)
        nav.iniciar((5.0, 0.0))
        nav.fijar_zonas([(2.5, 0.0, 1.0)])               # PERSONA_ZONA_RADIO del controlador
        resultado, _, recorrido = simular(nav, (0.0, 0.0, 0.0))
        self.assertEqual(resultado, planificador.LLEGO)
        self.assertTrue(all(math.hypot(x - 2.5, y) > 0.8 for x, y in recorrido))

    def test_persona_nueva_fuerza_replanificar(self):
        m = mapa.Mapa()
        nav = planificador.Navegador(m, 0.3, 0.3)
        nav.iniciar((5.0, 0.0))
        simular(nav, (0.0, 0.0, 0.0), pasos=3)
        self.assertIsNotNone(nav.ruta_celdas)
        nav.fijar_zonas([(2.5, 0.0, 0.8)])
        self.assertIsNone(nav.ruta_celdas)
        nav.fijar_zonas([(2.6, 0.05, 0.8)])        # casi la misma: no replanifica de nuevo
        simular(nav, (0.0, 0.0, 0.0), pasos=1)
        antes = nav.replanificaciones
        nav.fijar_zonas([(2.6, 0.05, 0.8)])
        simular(nav, (0.0, 0.0, 0.0), pasos=1)
        self.assertEqual(nav.replanificaciones, antes)




def persona(holgura, angulo=0.0, fuente="lidar", visto_hace=0.0):
    return {"holgura": holgura, "angulo": angulo, "fuente": fuente, "visto_hace": visto_hace,
            "x_mundo": 0.0, "y_mundo": 0.0}


class TestVigilanciaPersonas(unittest.TestCase):
    """Regla: parada inmediata a 2 m delante o a los lados; seguir solo sin nadie a 3 m (luego escaneo)."""

    def setUp(self):
        self.v = personas.VigilanciaPersonas(2.0, 120.0, 3.0, 2.0)

    def test_se_detiene_al_instante_a_2_m_delante_y_a_los_lados(self):
        for angulo in (0.0, 60.0, -100.0):
            v = personas.VigilanciaPersonas(2.0, 120.0, 3.0, 2.0)
            accion, cercana = v.actualizar([persona(1.9, angulo)], 0.0)
            self.assertEqual(accion, "detener", angulo)
            self.assertEqual(cercana["holgura"], 1.9)

    def test_no_se_detiene_a_mas_de_2_m_ni_detras(self):
        self.assertEqual(self.v.actualizar([persona(2.5, 0.0), persona(1.0, 170.0)], 0.0)[0], None)
        self.assertFalse(self.v.ocupada)

    def test_una_sola_parada_por_encuentro(self):
        self.assertEqual(self.v.actualizar([persona(1.5)], 0.0)[0], "detener")
        self.assertIsNone(self.v.actualizar([persona(1.0)], 0.5)[0])

    def test_no_sigue_con_alguien_entre_2_y_3_m_en_cualquier_direccion(self):
        # Antes fallaba asi: la persona camino a otro punto cercano y el robot creyo que se habia ido.
        self.v.actualizar([persona(1.0, 59.0)], 0.0)
        for t, holgura, angulo in ((1.0, 1.1, 20.0), (3.0, 2.5, 0.0), (6.0, 2.9, 170.0)):
            self.assertIsNone(self.v.actualizar([persona(holgura, angulo)], t)[0])
            self.assertTrue(self.v.ocupada)

    def test_libre_cuando_se_aleja_a_3_m_durante_el_tiempo_libre(self):
        self.v.actualizar([persona(1.5)], 0.0)
        self.assertIsNone(self.v.actualizar([persona(3.2)], 1.0)[0])      # recien salio: aun no
        self.assertEqual(self.v.actualizar([persona(3.2)], 3.1)[0], "libre")
        self.assertFalse(self.v.ocupada)

    def test_libre_cuando_ya_no_esta(self):
        self.v.actualizar([persona(1.5)], 0.0)
        self.assertIsNone(self.v.actualizar([], 1.5)[0])
        self.assertEqual(self.v.actualizar([], 2.0)[0], "libre")

    def test_reactivar_si_aparece_durante_el_escaneo(self):
        self.v.actualizar([persona(1.5)], 0.0)
        self.assertEqual(self.v.actualizar([], 2.5)[0], "libre")
        self.v.reactivar(3.0)                                            # alguien a 2.8 m en el escaneo
        self.assertTrue(self.v.ocupada)
        self.assertIsNone(self.v.actualizar([], 4.0)[0])
        self.assertEqual(self.v.actualizar([], 5.1)[0], "libre")

    def test_distancia_por_tamano_solo_cuenta_mientras_se_ve(self):
        self.assertIsNone(self.v.actualizar([persona(1.0, fuente="tamano_aproximado", visto_hace=2.0)], 0.0)[0])
        self.assertEqual(self.v.actualizar([persona(1.0, fuente="tamano_aproximado", visto_hace=0.2)], 0.0)[0], "detener")


class TestManiobraQueAleja(unittest.TestCase):
    def test_girar_siempre(self):
        self.assertTrue(personas.maniobra_que_aleja("girar", 1.0, [persona(1.0, 0.0)])[0])

    def test_retroceder_con_la_persona_delante(self):
        self.assertTrue(personas.maniobra_que_aleja("avanzar", -0.5, [persona(1.5, 20.0), persona(2.5, -60.0)])[0])

    def test_no_retroceder_con_alguien_detras(self):
        permitida, motivo = personas.maniobra_que_aleja("avanzar", -0.5, [persona(1.5, 10.0), persona(2.0, 150.0)])
        self.assertFalse(permitida)
        self.assertIn("detras", motivo)

    def test_nunca_hacia_delante(self):
        self.assertFalse(personas.maniobra_que_aleja("avanzar", 0.5, [])[0])


class TestEscaneoPersonas(unittest.TestCase):
    def girar(self, escaneo, dt=0.032, max_pasos=5000):
        """Integra el giro pedido como lo haria el robot; devuelve los angulos extremos y el final."""
        angulo, extremos, omega = 0.0, [0.0, 0.0], 0.0
        for _ in range(max_pasos):
            omega = escaneo.paso(omega * dt)
            if omega is None:
                return extremos, angulo, True
            angulo += omega * dt
            extremos = [min(extremos[0], angulo), max(extremos[1], angulo)]
        return extremos, angulo, False

    def test_mira_a_45_y_a_menos_45_y_vuelve_al_rumbo(self):
        (minimo, maximo), final, terminado = self.girar(personas.EscaneoPersonas((45.0, -45.0, 0.0), 0.30))
        self.assertTrue(terminado)
        self.assertAlmostEqual(math.degrees(maximo), 45.0, delta=2.5)
        self.assertAlmostEqual(math.degrees(minimo), -45.0, delta=2.5)
        self.assertAlmostEqual(math.degrees(final), 0.0, delta=2.5)

    def test_no_supera_la_velocidad_de_giro(self):
        e = personas.EscaneoPersonas((45.0, -45.0, 0.0), 0.30)
        self.assertLessEqual(abs(e.paso(0.0)), 0.30)
        self.assertGreater(e.paso(0.0), 0.0)                           # primero a la izquierda

    def test_si_no_gira_no_termina(self):
        e = personas.EscaneoPersonas()
        for _ in range(100):
            self.assertIsNotNone(e.paso(0.0))                          # bloqueado: sigue pidiendo giro
        self.assertFalse(e.terminado)


if __name__ == "__main__":
    unittest.main()
