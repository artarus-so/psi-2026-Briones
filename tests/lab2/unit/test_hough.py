import numpy as np
import pytest

from psi_lab.lab2 import hough


def _pico_hough(acumulador, rhos, angulos):
    fila, columna = np.unravel_index(np.argmax(acumulador), acumulador.shape)
    return 0.5 * (rhos[fila] + rhos[fila + 1]), angulos[columna]


def _recta(forma, rho, theta, semiancho=0.5):
    y_grilla, x_grilla = np.mgrid[0 : forma[0], 0 : forma[1]]
    return np.abs(x_grilla * np.cos(theta) + y_grilla * np.sin(theta) - rho) <= semiancho


def test_formas_y_rangos():
    mascara = np.zeros((30, 40), dtype=bool)
    acumulador, rhos, angulos = hough(mascara, n_angulos=90)
    diagonal = np.hypot(30, 40)
    assert acumulador.shape == (len(rhos) - 1, 90)
    assert rhos[0] == pytest.approx(-diagonal) and rhos[-1] == pytest.approx(diagonal)
    assert angulos[0] == 0.0 and angulos[-1] < np.pi
    assert acumulador.sum() == 0


@pytest.mark.parametrize("theta_grados, rho", [(0, 20.0), (30, 35.0), (90, 12.0),
                                                (107, 40.0), (150, -20.0)])
def test_pico_en_el_angulo_de_la_normal(theta_grados, rho):
    theta = np.deg2rad(theta_grados)
    mascara = _recta((80, 80), rho, theta)
    acumulador, rhos, angulos = hough(mascara, n_angulos=180)
    _, theta_pico = _pico_hough(acumulador, rhos, angulos)
    paso = angulos[1] - angulos[0]
    diferencia = abs((theta_pico - theta + np.pi / 2) % np.pi - np.pi / 2)
    assert diferencia <= paso + 1e-9


def test_rho_del_pico():
    theta = np.deg2rad(60)
    mascara = _recta((100, 100), 45.0, theta)
    acumulador, rhos, angulos = hough(mascara)
    rho_pico, _ = _pico_hough(acumulador, rhos, angulos)
    assert rho_pico == pytest.approx(45.0, abs=1.5)


def test_cada_pixel_vota_una_vez_por_angulo():
    mascara = np.zeros((10, 10), dtype=bool)
    mascara[3, 4] = mascara[7, 1] = True
    acumulador, _, _ = hough(mascara, n_angulos=36)
    assert np.all(acumulador.sum(axis=0) == 2)


@pytest.mark.parametrize(
    ("mascara", "n_angulos"),
    [(np.ones((5, 5)), 180), (np.ones(5, dtype=bool), 180), (np.ones((5, 5), dtype=bool), 0)],
)
def test_hough_rechaza_entradas_invalidas(mascara, n_angulos):
    with pytest.raises(ValueError):
        hough(mascara, n_angulos)
