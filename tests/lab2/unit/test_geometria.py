import numpy as np
import pytest

from psi_lab.lab2 import desplazar, estimar_desplazamiento


@pytest.fixture
def imagen():
    return np.random.default_rng(7).normal(size=(20, 24))


@pytest.mark.parametrize("dy, dx", [(2, 0), (0, -3), (1, 4), (-2, -1)])
def test_vecino_entero_es_corrimiento_sin_envoltura(imagen, dy, dx):
    salida = desplazar(imagen, dy, dx, "vecino")
    esperado = np.zeros_like(imagen)
    filas, columnas = imagen.shape
    filas_destino = slice(max(dy, 0), filas + min(dy, 0))
    columnas_destino = slice(max(dx, 0), columnas + min(dx, 0))
    filas_origen = slice(max(-dy, 0), filas + min(-dy, 0))
    columnas_origen = slice(max(-dx, 0), columnas + min(-dx, 0))
    esperado[filas_destino, columnas_destino] = imagen[filas_origen, columnas_origen]
    np.testing.assert_array_equal(salida, esperado)


def test_el_borde_que_entra_es_cero(imagen):
    salida = desplazar(imagen, 3, -2, "bilineal")
    assert np.all(salida[:3, :] == 0.0)
    assert np.all(salida[:, -2:] == 0.0)


@pytest.mark.parametrize("dy, dx", [(0.3, -0.7), (1.5, 0.25), (-2.4, 3.6)])
def test_bilineal_reproduce_una_rampa_lineal(dy, dx):
    y_grilla, x_grilla = np.mgrid[0:30, 0:30].astype(float)
    rampa = 2.0 * y_grilla - 0.5 * x_grilla + 3.0
    salida = desplazar(rampa, dy, dx, "bilineal")
    esperado = 2.0 * (y_grilla - dy) - 0.5 * (x_grilla - dx) + 3.0
    np.testing.assert_allclose(salida[5:-5, 5:-5], esperado[5:-5, 5:-5], atol=1e-9)


def test_convencion_del_contenido():
    imagen_punto = np.zeros((11, 11))
    imagen_punto[5, 5] = 1.0
    salida = desplazar(imagen_punto, 1, 2, "vecino")
    assert salida[6, 7] == 1.0


def test_desplazamiento_cero_no_cambia(imagen):
    for metodo in ("vecino", "bilineal"):
        np.testing.assert_allclose(desplazar(imagen, 0, 0, metodo), imagen)


def _estructura(forma=(80, 80)):
    y_grilla, x_grilla = np.mgrid[0 : forma[0], 0 : forma[1]]
    brillante = 50.0 * np.exp(-((y_grilla - 37.0) ** 2 + (x_grilla - 44.0) ** 2) / (2 * 2.2**2))
    disco = 5.0 * (((y_grilla - 55.0) ** 2 + (x_grilla - 25.0) ** 2) < 64)
    return brillante + disco


@pytest.mark.parametrize("dy, dx", [(0.4, -0.7), (-1.3, 0.5), (2.6, 1.8)])
def test_estimar_recupera_un_desplazamiento_fraccionario(dy, dx):
    referencia = _estructura()
    estimado = estimar_desplazamiento(referencia, desplazar(referencia, dy, dx, "bilineal"))
    assert np.hypot(estimado[0] - dy, estimado[1] - dx) <= 0.30


def test_estimar_con_ruido_independiente():
    generador = np.random.default_rng(8)
    referencia = _estructura()
    dy, dx = 0.45, -0.65
    epoca_1 = referencia + generador.normal(0, 0.5, referencia.shape)
    epoca_2 = desplazar(referencia, dy, dx, "bilineal") + generador.normal(0, 0.5, referencia.shape)
    estimado = estimar_desplazamiento(epoca_1, epoca_2)
    assert np.hypot(estimado[0] - dy, estimado[1] - dx) <= 0.30


def test_estimar_ignora_una_recta_que_no_se_mueve():
    generador = np.random.default_rng(9)
    referencia = _estructura((96, 96))
    y_grilla, x_grilla = np.mgrid[0:96, 0:96]
    recta = 6.0 * (np.abs(x_grilla * np.cos(1.9) + y_grilla * np.sin(1.9) - 30.0) <= 0.75)
    dy, dx = 0.4, -0.7
    epoca_1 = referencia + recta + generador.normal(0, 0.5, referencia.shape)
    epoca_2 = desplazar(referencia, dy, dx, "bilineal") + recta + generador.normal(0, 0.5, referencia.shape)
    estimado = estimar_desplazamiento(epoca_1, epoca_2)
    assert np.hypot(estimado[0] - dy, estimado[1] - dx) <= 0.30


@pytest.mark.parametrize(
    ("funcion", "args"),
    [
        (desplazar, (np.ones((5, 5)), 1, 1, "cubico")),
        (desplazar, (np.ones((5, 5)), np.nan, 1, "vecino")),
        (desplazar, (np.ones(5), 1, 1, "vecino")),
        (estimar_desplazamiento, (np.ones((5, 5)), np.ones((5, 6)))),
        (estimar_desplazamiento, (np.zeros((8, 8)), np.zeros((8, 8)))),
    ],
)
def test_geometria_rechaza_entradas_invalidas(funcion, args):
    with pytest.raises(ValueError):
        funcion(*args)
