"""Tests de las fotos para el agente (camara_agente) y del olvido de obstaculos recientes, sin Webots."""
import math
import os
import sys
import unittest

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "mir100", "controllers", "keyboard_control"))

import camara_agente  # noqa: E402
import mapa  # noqa: E402


def ejecutar(trabajo, dt=0.032, pasos=3000):
    """Corre el trabajo como el controlador: integra el giro y junta las etiquetas de foto."""
    t, angulo, omega, fotos, angulos = 0.0, 0.0, 0.0, [], []
    for _ in range(pasos):
        omega, etiqueta = trabajo.paso(t, omega * dt)
        if etiqueta:
            fotos.append(etiqueta)
            angulos.append(math.degrees(angulo))
        if trabajo.terminado:
            break
        angulo += omega * dt
        t += dt
    return fotos, angulos, t


class TestCamaraAgente(unittest.TestCase):
    def test_actual_una_foto_ya_sin_girar(self):
        trabajo = camara_agente.TrabajoCamara("actual", 0.0)
        omega, etiqueta = trabajo.paso(0.0)
        self.assertEqual((omega, etiqueta), (0.0, "frente"))
        self.assertTrue(trabajo.terminado)
        self.assertFalse(trabajo.mueve_el_robot)

    def test_rafaga_n_fotos_espaciadas(self):
        fotos, _, t = ejecutar(camara_agente.TrabajoCamara("rafaga", 0.0, n=4, intervalo_s=0.5))
        self.assertEqual(len(fotos), 4)
        self.assertAlmostEqual(t, 1.5, delta=0.05)

    def test_rafaga_limitada(self):
        fotos, _, _ = ejecutar(camara_agente.TrabajoCamara("rafaga", 0.0, n=50, intervalo_s=0.2))
        self.assertEqual(len(fotos), camara_agente.RAFAGA_MAX)

    def test_barrido_fotos_a_45_menos_45_y_frente(self):
        fotos, angulos, _ = ejecutar(camara_agente.TrabajoCamara("barrido", 0.0))
        self.assertEqual(fotos, list(camara_agente.BARRIDO_ETIQUETAS))
        for medido, esperado in zip(angulos, (45.0, -45.0, 0.0)):
            self.assertAlmostEqual(medido, esperado, delta=2.5)

    def test_barrido_bloqueado_termina_incompleto(self):
        trabajo = camara_agente.TrabajoCamara("barrido", 0.0)
        t = 0.0
        while not trabajo.terminado:
            trabajo.paso(t, 0.0)                     # la seguridad no deja girar
            t += 0.5
        self.assertTrue(trabajo.incompleto)

    def test_modo_invalido(self):
        with self.assertRaises(ValueError):
            camara_agente.TrabajoCamara("video", 0.0)


class TestOlvidarRecientes(unittest.TestCase):
    def test_olvida_lo_reciente_y_cerca_pero_no_lo_viejo(self):
        m = mapa.Mapa()
        pared, persona, lejos = m.celda(1.0, 0.0), m.celda(1.0, 1.0), m.celda(6.0, 0.0)
        antes = m.ocupado()
        for celda in (pared, lejos):
            m.log_odds[celda] = 3.0
        m._anotar_tiempos(10.0, antes)              # pared y celda lejana: vistas en t=10
        antes = m.ocupado()
        m.log_odds[persona] = 3.0
        m._anotar_tiempos(100.0, antes)             # rastro de una persona: t=100
        olvidadas = m.olvidar_recientes(0.0, 0.0, 3.0, desde_t=90.0)
        self.assertEqual(olvidadas, 1)
        self.assertFalse(m.ocupado()[persona])
        self.assertTrue(m.ocupado()[pared])
        self.assertTrue(m.ocupado()[lejos])

    def test_actualizar_lidar_anota_cuando_se_ocupo(self):
        m = mapa.Mapa()
        rayos = 541
        rangos = [2.0] * rayos
        for _ in range(2):
            m.actualizar_lidar((0.0, 0.0, 0.0), rangos, -90.0, (0.43, 0.24), 30.0, t=50.0)
        ocupadas = m.ocupado()
        self.assertTrue(ocupadas.any())
        self.assertTrue(np.all(m.ocupado_desde[ocupadas] == 50.0))
        self.assertTrue(np.all(np.isneginf(m.ocupado_desde[~ocupadas])))


if __name__ == "__main__":
    unittest.main()
