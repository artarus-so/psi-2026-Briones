import numpy as np

from psi_lab.lab2.entradas import real_finito


def _valores(img):
    try:
        valores = np.asarray(img, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("img debe ser un arreglo numérico.") from error
    if valores.size == 0 or not np.all(np.isfinite(valores)):
        raise ValueError("img debe ser un arreglo no vacío de valores finitos.")
    return valores


def sigma_mad(img, mascara=None):
    """1.4826 * mediana(|x - mediana(x)|).
    Si mascara es un arreglo booleano, solo entran los pixeles True.
    El factor 1.4826 deja el estimador en la escala de sigma para ruido normal."""
    valores = _valores(img)
    if mascara is not None:
        mascara = np.asarray(mascara)
        if mascara.dtype != bool or mascara.shape != valores.shape or not mascara.any():
            raise ValueError("mascara debe ser booleana, de la forma de img y con algún True.")
        valores = valores[mascara]
    return float(1.4826 * np.median(np.abs(valores - np.median(valores))))


def umbral_otsu(img):
    """Umbral de Otsu: el que maximiza la varianza entre clases del histograma."""
    conteos, bordes = np.histogram(_valores(img), bins=256)
    centros = 0.5 * (bordes[:-1] + bordes[1:])
    probabilidad = conteos / conteos.sum()
    peso_fondo = np.cumsum(probabilidad)[:-1]
    media_acumulada = np.cumsum(probabilidad * centros)[:-1]
    media_total = np.sum(probabilidad * centros)
    varianza_entre = ((media_total * peso_fondo - media_acumulada) ** 2
                      / (peso_fondo * (1.0 - peso_fondo) + 1e-12))
    empatados = np.flatnonzero(varianza_entre == varianza_entre.max())
    return float(0.5 * (bordes[empatados[0] + 1] + bordes[empatados[-1] + 1]))


def binarizar(img, umbral):
    """Devuelve img >= umbral, booleano."""
    return _valores(img) >= real_finito(umbral, "umbral")
