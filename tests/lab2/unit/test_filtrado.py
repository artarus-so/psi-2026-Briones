import numpy as np
import pytest

from psi_lab.lab2 import convolucion, kernel_gaussiano, kernel_promedio, mediana


@pytest.fixture
def imagen():
    return np.random.default_rng(2).normal(size=(30, 34))


def test_impulso_central_no_cambia_la_imagen(imagen):
    impulso = np.zeros((5, 5))
    impulso[2, 2] = 1.0
    np.testing.assert_allclose(convolucion(imagen, impulso), imagen)


@pytest.mark.parametrize("dy, dx", [(1, 0), (0, 2), (-2, 1), (2, -2)])
def test_impulso_desplazado_desplaza_la_imagen(imagen, dy, dx):
    impulso = np.zeros((5, 5))
    impulso[2 + dy, 2 + dx] = 1.0
    salida = convolucion(imagen, impulso)
    esperado = np.roll(imagen, (dy, dx), axis=(0, 1))
    np.testing.assert_allclose(salida[3:-3, 3:-3], esperado[3:-3, 3:-3])


@pytest.mark.parametrize("n", [3, 5, 9])
def test_nucleos_suman_uno(n):
    assert kernel_gaussiano(1.3, n).sum() == pytest.approx(1.0)
    assert kernel_promedio(n).sum() == pytest.approx(1.0)
    assert kernel_gaussiano(1.3, n).shape == (n, n)


def test_gaussiano_simetrico_con_maximo_central():
    nucleo = kernel_gaussiano(1.0, 7)
    np.testing.assert_allclose(nucleo, nucleo.T)
    np.testing.assert_allclose(nucleo, nucleo[::-1, ::-1])
    assert np.argmax(nucleo) == nucleo.size // 2


def test_convolucion_mismo_tamano_y_conserva_suma_lejos_del_borde():
    img = np.zeros((40, 40))
    img[20, 20] = 7.0
    salida = convolucion(img, kernel_gaussiano(1.5, 7))
    assert salida.shape == img.shape
    assert salida.sum() == pytest.approx(7.0)


def test_convolucion_voltea_el_nucleo():
    img = np.zeros((9, 9))
    img[4, 4] = 1.0
    nucleo = np.zeros((3, 3))
    nucleo[0, 2] = 1.0
    salida = convolucion(img, nucleo)
    assert salida[3, 5] == pytest.approx(1.0)


def test_mediana_quita_un_pixel_aislado():
    img = np.ones((15, 15))
    img[7, 7] = 100.0
    np.testing.assert_allclose(mediana(img, 3), np.ones((15, 15)))


def test_mediana_conserva_constante_y_forma(imagen):
    assert mediana(imagen, 5).shape == imagen.shape
    np.testing.assert_allclose(mediana(np.full((6, 6), 2.5), 3), 2.5)


@pytest.mark.parametrize(
    ("funcion", "args"),
    [
        (convolucion, (np.ones((5, 5)), np.ones((2, 3)))),
        (convolucion, (np.ones(5), np.ones((3, 3)))),
        (convolucion, (np.array([[np.inf]]), np.ones((1, 1)))),
        (kernel_gaussiano, (0.0, 3)),
        (kernel_gaussiano, (1.0, 4)),
        (kernel_promedio, (0,)),
        (kernel_promedio, (2.5,)),
        (mediana, (np.ones((5, 5)), 2)),
    ],
)
def test_filtrado_rechaza_entradas_invalidas(funcion, args):
    with pytest.raises(ValueError):
        funcion(*args)
