import numpy as np
import pytest

from psi_lab.lab2 import binarizar, sigma_mad, umbral_otsu


def test_sigma_mad_de_ruido_normal_estandar():
    ruido = np.random.default_rng(3).normal(size=(200, 200))
    assert sigma_mad(ruido) == pytest.approx(1.0, abs=0.03)


def test_sigma_mad_es_robusto_a_fuentes():
    img = np.random.default_rng(4).normal(size=(100, 100))
    img[40:45, 40:45] += 500.0
    assert sigma_mad(img) == pytest.approx(1.0, abs=0.05)


def test_sigma_mad_respeta_la_mascara():
    img = np.random.default_rng(5).normal(size=(100, 100))
    img[:, 50:] *= 10.0
    mascara = np.zeros(img.shape, dtype=bool)
    mascara[:, :50] = True
    assert sigma_mad(img, mascara) == pytest.approx(1.0, abs=0.05)
    assert sigma_mad(img, ~mascara) == pytest.approx(10.0, rel=0.05)


def test_otsu_cae_entre_dos_mesetas_y_binarizar_las_separa():
    img = np.full((40, 40), 2.0)
    img[:, 25:] = 9.0
    umbral = umbral_otsu(img)
    assert 2.0 < umbral < 9.0
    binaria = binarizar(img, umbral)
    assert binaria.dtype == bool
    assert np.array_equal(binaria, img == 9.0)


def test_otsu_con_ruido_sigue_entre_mesetas():
    generador = np.random.default_rng(6)
    img = np.where(np.arange(60)[None, :] < 20, 0.0, 10.0) + generador.normal(0, 0.5, (50, 60))
    assert 2.0 < umbral_otsu(img) < 8.0


def test_binarizar_incluye_el_umbral():
    img = np.array([[0.0, 1.0, 2.0]])
    assert binarizar(img, 1.0).tolist() == [[False, True, True]]


@pytest.mark.parametrize(
    ("funcion", "args"),
    [
        (sigma_mad, (np.array([]),)),
        (sigma_mad, (np.array([1.0, np.nan]),)),
        (sigma_mad, (np.ones((3, 3)), np.zeros((3, 3), dtype=bool))),
        (sigma_mad, (np.ones((3, 3)), np.ones((2, 2), dtype=bool))),
        (sigma_mad, (np.ones((3, 3)), np.ones((3, 3)))),
        (umbral_otsu, (np.array([]),)),
        (binarizar, (np.ones((3, 3)), np.nan)),
        (binarizar, (np.ones((3, 3)), "1")),
    ],
)
def test_umbral_rechaza_entradas_invalidas(funcion, args):
    with pytest.raises(ValueError):
        funcion(*args)
