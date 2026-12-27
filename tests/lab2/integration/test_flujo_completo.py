import numpy as np
import pytest

from psi_lab.lab2 import catalogo, desplazar, estimar_desplazamiento, inyectar
from psi_lab.lab2.sintetico import disco, haz_sintetico, jaccard, primario_sintetico, recta, ruido

FORMA = (128, 128)
SIGMA_HAZ = 2.1
PUNTUALES = [(40.3, 85.6, 90.0), (88.7, 40.2, 15.0)]
DISCO = (80.0, 90.0, 12.0, 12.0)
RECTA = (60.0, np.deg2rad(115.0), 6.5)


@pytest.fixture(scope="module")
def escena():
    generador = np.random.default_rng(2027)
    haz = haz_sintetico(FORMA, sigma=SIGMA_HAZ, radio_lobulo=13.0, amp_lobulo=0.1)
    primario = primario_sintetico(FORMA, sigma=60.0)
    extendida = disco(FORMA, *DISCO, SIGMA_HAZ)
    cielo = extendida.copy()
    for y, x, flujo in PUNTUALES:
        cielo = inyectar(cielo, haz, primario, y, x, flujo)
    imagen = cielo + ruido(FORMA, 1.0, SIGMA_HAZ, generador) + recta(FORMA, *RECTA)
    compactas, mascara = catalogo(imagen, haz, primario)
    return {"haz": haz, "primario": primario, "extendida": extendida, "cielo": cielo,
            "imagen": imagen, "compactas": compactas, "mascara": mascara, "generador": generador}


def test_devuelve_las_dos_puntuales(escena):
    compactas = escena["compactas"]
    assert compactas.shape == (2, 3)
    assert compactas.dtype.kind == "f"
    for fila, (y, x, flujo) in zip(compactas, PUNTUALES):
        assert np.hypot(fila[0] - y, fila[1] - x) <= 1.0
        assert abs(fila[2] - flujo) / flujo <= 0.25


def test_mascara_cubre_el_disco(escena):
    mascara = escena["mascara"]
    assert mascara.dtype == bool and mascara.shape == FORMA
    verdad = escena["extendida"] >= 3.0
    assert jaccard(mascara, verdad) >= 0.60
    assert mascara[int(DISCO[0]), int(DISCO[1])]


def test_mascara_no_cubre_las_puntuales_ni_la_recta(escena):
    mascara = escena["mascara"]
    for y, x, _ in PUNTUALES:
        assert not mascara[int(np.rint(y)), int(np.rint(x))]
    y_grilla, x_grilla = np.mgrid[0 : FORMA[0], 0 : FORMA[1]]
    rho, theta, _ = RECTA
    sobre_recta = np.abs(x_grilla * np.cos(theta) + y_grilla * np.sin(theta) - rho) <= 0.75
    lejos_del_disco = np.hypot(y_grilla - DISCO[0], x_grilla - DISCO[1]) > DISCO[2] + 8
    assert not np.any(mascara & sobre_recta & lejos_del_disco)


def test_segunda_epoca(escena):
    dy, dx = 0.4, -0.7
    ep2 = (desplazar(escena["cielo"], dy, dx, "bilineal")
           + ruido(FORMA, 1.0, SIGMA_HAZ, escena["generador"]) + recta(FORMA, *RECTA))
    estimado = estimar_desplazamiento(escena["imagen"], ep2)
    assert np.hypot(estimado[0] - dy, estimado[1] - dx) <= 0.30
