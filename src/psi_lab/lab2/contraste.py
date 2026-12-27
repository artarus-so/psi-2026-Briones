import numpy as np

from psi_lab.lab2.entradas import imagen_2d, opcion, real_finito


def estiramiento(img, modo, gamma=1.0):
    """modo en {'lineal', 'gamma', 'log', 'ecualizacion'}.
    Devuelve una imagen en [0, 1], para visualizar. No es fotometrica.
    lineal: (img - min) / (max - min).
    gamma: lineal ** gamma.
    log: log1p(img - min) / log1p(max - min). El minimo puede ser negativo.
    ecualizacion: ecualizacion de histograma con 256 bins.
    Ningun modo conserva cocientes de flujo: el flujo se mide en la imagen original."""
    img = imagen_2d(img)
    opcion(modo, ("lineal", "gamma", "log", "ecualizacion"), "modo")
    real_finito(gamma, "gamma", 0, estricto=True)
    minimo, maximo = img.min(), img.max()
    if maximo == minimo:
        return np.zeros(img.shape)
    if modo == "lineal":
        return (img - minimo) / (maximo - minimo)
    if modo == "gamma":
        return ((img - minimo) / (maximo - minimo)) ** gamma
    if modo == "log":
        return np.log1p(img - minimo) / np.log1p(maximo - minimo)
    conteos, bordes = np.histogram(img, bins=256, range=(minimo, maximo))
    acumulado = np.cumsum(conteos)
    acumulado = (acumulado - acumulado[0]) / (acumulado[-1] - acumulado[0])
    bin_de_cada_pixel = np.clip(np.searchsorted(bordes, img, side="right") - 1, 0, 255)
    return acumulado[bin_de_cada_pixel]
