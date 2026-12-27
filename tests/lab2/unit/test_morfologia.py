import numpy as np
import pytest

from psi_lab.lab2 import apertura, cierre, dilatacion, elemento_disco, erosion, sobel
from psi_lab.lab2.morfologia import etiquetar


def _disco(forma, y_centro, x_centro, radio):
    y_grilla, x_grilla = np.mgrid[0 : forma[0], 0 : forma[1]]
    return (y_grilla - y_centro) ** 2 + (x_grilla - x_centro) ** 2 <= radio**2


def test_escalon_vertical_tiene_gx_mayor_que_gy():
    escalon = np.zeros((20, 20))
    escalon[:, 10:] = 1.0
    magnitud, angulo = sobel(escalon)
    fila = magnitud[10]
    assert fila.max() > 0
    columna_borde = int(np.argmax(fila))
    gradiente_x = magnitud[10, columna_borde] * np.cos(angulo[10, columna_borde])
    gradiente_y = magnitud[10, columna_borde] * np.sin(angulo[10, columna_borde])
    assert abs(gradiente_x) > abs(gradiente_y)
    assert abs(angulo[10, columna_borde]) < 1e-9


def test_escalon_horizontal_apunta_en_y():
    escalon = np.zeros((20, 20))
    escalon[10:, :] = 1.0
    magnitud, angulo = sobel(escalon)
    fila_borde = int(np.argmax(magnitud[:, 10]))
    assert angulo[fila_borde, 10] == pytest.approx(np.pi / 2)


def test_sobel_cero_en_imagen_constante():
    magnitud, _ = sobel(np.full((10, 10), 4.0))
    np.testing.assert_allclose(magnitud, 0.0, atol=1e-12)


def test_elemento_disco():
    elemento = elemento_disco(2)
    assert elemento.dtype == bool and elemento.shape == (5, 5)
    assert elemento[2, 2] and elemento[0, 2] and not elemento[0, 0]
    assert elemento_disco(0).shape == (1, 1)


def test_apertura_contenida_en_la_mascara():
    generador = np.random.default_rng(10)
    mascara = generador.random((40, 40)) > 0.4
    abierta = apertura(mascara, elemento_disco(1))
    assert np.all(abierta <= mascara)


def test_cierre_contiene_la_mascara():
    generador = np.random.default_rng(11)
    mascara = generador.random((40, 40)) > 0.6
    assert np.all(cierre(mascara, elemento_disco(1)) >= mascara)


def test_erosion_achica_un_disco_y_no_lo_traslada():
    forma = (61, 61)
    mascara = _disco(forma, 28, 33, 12)
    erosionado = erosion(mascara, elemento_disco(3))
    assert erosionado.sum() < mascara.sum()
    assert np.all(erosionado <= mascara)
    filas, columnas = np.nonzero(erosionado)
    assert filas.mean() == pytest.approx(28.0, abs=1e-9)
    assert columnas.mean() == pytest.approx(33.0, abs=1e-9)
    np.testing.assert_array_equal(erosionado, _disco(forma, 28, 33, 9))


def test_dilatacion_agranda_un_disco_sin_trasladarlo():
    forma = (61, 61)
    mascara = _disco(forma, 30, 30, 8)
    dilatado = dilatacion(mascara, elemento_disco(2))
    assert np.all(dilatado >= mascara)
    filas, columnas = np.nonzero(dilatado)
    assert (filas.mean(), columnas.mean()) == pytest.approx((30.0, 30.0))


def test_apertura_borra_lo_mas_angosto_que_el_elemento():
    mascara = _disco((50, 50), 25, 25, 10)
    mascara[5, :] = True
    abierta = apertura(mascara, elemento_disco(1))
    assert not abierta[5].any()
    assert abierta[25, 25]


def test_etiquetar_cuenta_componentes():
    mascara = np.zeros((20, 20), dtype=bool)
    mascara[2:5, 2:5] = True
    mascara[10:12, 10:15] = True
    mascara[15, 15] = True
    mascara[16, 16] = True
    _, componentes_8 = etiquetar(mascara, 8)
    _, componentes_4 = etiquetar(mascara, 4)
    assert componentes_8 == 3 and componentes_4 == 4


@pytest.mark.parametrize(
    ("funcion", "args"),
    [
        (sobel, (np.ones(5),)),
        (elemento_disco, (-1,)),
        (erosion, (np.ones((5, 5)), np.ones((3, 3), dtype=bool))),
        (dilatacion, (np.ones((5, 5), dtype=bool), np.ones((2, 3), dtype=bool))),
        (apertura, (np.ones(5, dtype=bool), np.ones((3, 3), dtype=bool))),
        (cierre, (np.ones((5, 5), dtype=bool), np.ones((3, 3)))),
    ],
)
def test_morfologia_rechaza_entradas_invalidas(funcion, args):
    with pytest.raises(ValueError):
        funcion(*args)
