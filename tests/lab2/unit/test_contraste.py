import numpy as np
import pytest

from psi_lab.lab2 import estiramiento

MODOS = ("lineal", "gamma", "log", "ecualizacion")


@pytest.fixture
def imagen():
    generador = np.random.default_rng(1)
    return generador.normal(0.0, 1.0, (40, 50)) + 5.0 * np.eye(40, 50)


def test_lineal_manda_minimo_a_0_y_maximo_a_1(imagen):
    salida = estiramiento(imagen, "lineal")
    assert salida[np.unravel_index(np.argmin(imagen), imagen.shape)] == pytest.approx(0.0)
    assert salida[np.unravel_index(np.argmax(imagen), imagen.shape)] == pytest.approx(1.0)


def test_gamma_uno_coincide_con_lineal(imagen):
    np.testing.assert_allclose(estiramiento(imagen, "gamma", gamma=1.0),
                               estiramiento(imagen, "lineal"))


@pytest.mark.parametrize("modo", MODOS)
def test_imagen_constante_sigue_constante(modo):
    salida = estiramiento(np.full((8, 9), 3.7), modo)
    assert salida.shape == (8, 9)
    assert np.all(salida == salida.flat[0])


@pytest.mark.parametrize("modo", MODOS)
def test_salida_en_cero_uno(imagen, modo):
    salida = estiramiento(imagen, modo, gamma=0.5)
    assert salida.min() >= 0.0 and salida.max() <= 1.0


def test_log_acepta_minimo_negativo(imagen):
    salida = estiramiento(imagen - 10.0, "log")
    assert np.all(np.isfinite(salida))
    assert salida.min() == pytest.approx(0.0) and salida.max() == pytest.approx(1.0)


def test_ecualizacion_de_rampa_creciente():
    rampa = np.linspace(-3.0, 8.0, 1000).reshape(20, 50)
    salida = estiramiento(rampa, "ecualizacion").ravel()
    assert np.all(np.diff(salida) >= 0.0)
    assert salida.min() >= 0.0 and salida.max() <= 1.0


@pytest.mark.parametrize(
    ("img", "modo", "gamma"),
    [
        (np.ones((4, 4)), "cubico", 1.0),
        (np.ones((4, 4)), "gamma", 0.0),
        (np.ones((4, 4)), "gamma", -1.0),
        (np.ones(4), "lineal", 1.0),
        (np.array([[1.0, np.nan]]), "lineal", 1.0),
        (np.zeros((0, 3)), "lineal", 1.0),
    ],
)
def test_estiramiento_rechaza_entradas_invalidas(img, modo, gamma):
    with pytest.raises(ValueError):
        estiramiento(img, modo, gamma)
