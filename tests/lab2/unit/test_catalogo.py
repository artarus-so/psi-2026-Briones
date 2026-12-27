import numpy as np
import pytest

from psi_lab.lab2 import cargar, catalogo, inyectar
from psi_lab.lab2.catalogo import detectar_recta, estimar_ruido, medir_haz
from psi_lab.lab2.sintetico import haz_sintetico, primario_sintetico, recta, ruido

FORMA = (96, 96)


@pytest.fixture
def haz():
    return haz_sintetico(FORMA, sigma=2.1, radio_lobulo=12.0, amp_lobulo=0.1)


@pytest.fixture
def primario():
    return primario_sintetico(FORMA, sigma=40.0)


def test_inyectar_pico_es_flujo_por_p(haz, primario):
    base = np.zeros(FORMA)
    salida = inyectar(base, haz, primario, 30, 60, 10.0)
    assert salida[30, 60] == pytest.approx(10.0 * primario[30, 60], rel=1e-6)
    assert np.argmax(salida) == np.ravel_multi_index((30, 60), FORMA)
    assert np.all(base == 0.0)


def test_inyectar_es_lineal_en_el_flujo(haz, primario):
    con_flujo_3 = inyectar(np.zeros(FORMA), haz, primario, 40, 41, 3.0)
    con_flujo_6 = inyectar(np.zeros(FORMA), haz, primario, 40, 41, 6.0)
    np.testing.assert_allclose(con_flujo_6, 2.0 * con_flujo_3, atol=1e-12)


def test_medir_haz(haz):
    medida = medir_haz(haz)
    assert medida["centro"] == (48, 48)
    assert medida["fwhm"] == pytest.approx(2.3548 * 2.1, rel=0.08)


def test_catalogo_sin_fuentes_tiene_forma_0_3(haz, primario):
    imagen = ruido(FORMA, 1.0, 2.1, np.random.default_rng(12))
    compactas, mascara = catalogo(imagen, haz, primario)
    assert compactas.shape == (0, 3)
    assert mascara.shape == FORMA and mascara.dtype == bool


def test_catalogo_una_fuente(haz, primario):
    generador = np.random.default_rng(13)
    imagen = inyectar(ruido(FORMA, 1.0, 2.1, generador), haz, primario, 52.3, 40.6, 30.0)
    compactas, mascara = catalogo(imagen, haz, primario)
    assert compactas.shape == (1, 3)
    y, x, flujo = compactas[0]
    assert np.hypot(y - 52.3, x - 40.6) <= 1.0
    assert abs(flujo - 30.0) / 30.0 <= 0.25
    assert not mascara[52, 41]


def test_catalogo_ordenado_por_flujo(haz, primario):
    generador = np.random.default_rng(14)
    imagen = ruido(FORMA, 1.0, 2.1, generador)
    for y, x, flujo in [(25, 25, 12.0), (70, 30, 40.0), (48, 70, 20.0)]:
        imagen = inyectar(imagen, haz, primario, y, x, flujo)
    compactas, _ = catalogo(imagen, haz, primario)
    assert compactas.shape == (3, 3)
    assert np.all(np.diff(compactas[:, 2]) <= 0)


def test_estimar_ruido_ignora_fuentes(haz, primario):
    generador = np.random.default_rng(15)
    imagen = inyectar(1.5 * ruido(FORMA, 1.0, 2.1, generador), haz, primario, 48, 48, 200.0)
    _, sigma, region = estimar_ruido(imagen, 2.3548 * 2.1)
    assert sigma == pytest.approx(1.5, rel=0.15)
    assert not region[48, 48]


def test_detectar_recta_encuentra_el_angulo():
    generador = np.random.default_rng(16)
    theta = np.deg2rad(62.0)
    imagen = ruido(FORMA, 1.0, 2.1, generador) + recta(FORMA, 50.0, theta, 6.5)
    hallada = detectar_recta(imagen, 1.0, 2.3548 * 2.1)
    assert hallada is not None
    assert abs(np.rad2deg(hallada["theta"]) - 62.0) < 2.0


def test_detectar_recta_sin_recta():
    imagen = ruido(FORMA, 1.0, 2.1, np.random.default_rng(17))
    assert detectar_recta(imagen, 1.0, 2.3548 * 2.1) is None


def test_cargar_lee_los_seis_fits(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    nombres = ("campo_a", "campo_a_ep2", "campo_b", "campo_b_ep2", "haz", "haz_primario")
    for valor, nombre in enumerate(nombres):
        fits.PrimaryHDU(np.full((4, 5), float(valor))).writeto(tmp_path / f"{nombre}.fits")
    datos = cargar(tmp_path)
    assert set(datos) == set(nombres)
    for valor, nombre in enumerate(nombres):
        assert datos[nombre].dtype == np.float32
        assert datos[nombre].shape == (4, 5)
        assert datos[nombre][0, 0] == valor


@pytest.mark.parametrize(
    ("y", "x", "flujo"), [(-1, 10, 5.0), (10, 200, 5.0), (10, 10, np.nan)],
)
def test_inyectar_rechaza_entradas_invalidas(haz, primario, y, x, flujo):
    with pytest.raises(ValueError):
        inyectar(np.zeros(FORMA), haz, primario, y, x, flujo)


def test_catalogo_rechaza_entradas_invalidas(haz, primario):
    imagen = np.zeros(FORMA)
    with pytest.raises(ValueError):
        catalogo(imagen[0], haz, primario)
    with pytest.raises(ValueError):
        catalogo(np.full(FORMA, np.nan), haz, primario)
    with pytest.raises(ValueError):
        catalogo(imagen, -haz, primario)
    with pytest.raises(ValueError):
        catalogo(imagen, haz, primario[:10])


def test_cargar_sin_archivos(tmp_path):
    with pytest.raises(FileNotFoundError):
        cargar(tmp_path)
