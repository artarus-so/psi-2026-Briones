import numpy as np

from psi_lab.lab2.entradas import entero_positivo, mascara_2d


def hough(mascara, n_angulos=180):
    """Transformada de Hough para rectas.
    theta en [0, pi), rho = x*cos(theta) + y*sin(theta),
    con rho en [-d, d] y d la diagonal de la mascara.
    Devuelve (acumulador, rhos, angulos).
    acumulador tiene forma (len(rhos) - 1, n_angulos): un bin de rho por cada par de
    rhos consecutivos.
    theta es el angulo de la normal a la recta, no el de su direccion."""
    mascara = mascara_2d(mascara)
    n_angulos = entero_positivo(n_angulos, "n_angulos")
    ys, xs = np.nonzero(mascara)
    angulos = np.linspace(0.0, np.pi, n_angulos, endpoint=False)
    diagonal = float(np.hypot(*np.shape(mascara)))
    n_bins = int(np.ceil(2 * diagonal))
    rhos = np.linspace(-diagonal, diagonal, n_bins + 1)
    rho_de_cada_voto = xs[:, None] * np.cos(angulos) + ys[:, None] * np.sin(angulos)
    bin_rho = np.clip(np.searchsorted(rhos, rho_de_cada_voto, side="right") - 1, 0, n_bins - 1)
    bin_angulo = np.broadcast_to(np.arange(n_angulos), bin_rho.shape)
    acumulador = np.zeros((n_bins, n_angulos), dtype=int)
    np.add.at(acumulador, (bin_rho.ravel(), bin_angulo.ravel()), 1)
    return acumulador, rhos, angulos
