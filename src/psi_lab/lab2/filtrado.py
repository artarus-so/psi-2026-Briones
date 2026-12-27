import numpy as np

from psi_lab.lab2.entradas import entero_impar, imagen_2d, real_finito


def convolucion(img, kernel):
    """Convolucion lineal 2D, mismo tamano que img, borde reflejado.
    kernel de tamano impar."""
    img = imagen_2d(img)
    kernel = imagen_2d(kernel, "kernel")
    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("kernel debe tener lados impares.")
    mitad_y, mitad_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    con_borde = np.pad(img, ((mitad_y, mitad_y), (mitad_x, mitad_x)), mode="reflect")
    filas, columnas = img.shape
    salida = np.zeros(img.shape)
    for fila in range(kernel.shape[0]):
        for columna in range(kernel.shape[1]):
            dy, dx = fila - mitad_y, columna - mitad_x
            salida += kernel[fila, columna] * con_borde[mitad_y - dy : mitad_y - dy + filas,
                                                        mitad_x - dx : mitad_x - dx + columnas]
    return salida


def kernel_gaussiano(sigma, n):
    """Nucleo gaussiano n x n, n impar, suma 1."""
    real_finito(sigma, "sigma", 0, estricto=True)
    n = entero_impar(n)
    mitad = n // 2
    y_grilla, x_grilla = np.mgrid[-mitad : mitad + 1, -mitad : mitad + 1]
    nucleo = np.exp(-(y_grilla**2 + x_grilla**2) / (2.0 * sigma**2))
    return nucleo / nucleo.sum()


def kernel_promedio(n):
    """Nucleo de promedio n x n, n impar, suma 1."""
    n = entero_impar(n)
    return np.full((n, n), 1.0 / (n * n))


def mediana(img, n):
    """Filtro de mediana con ventana n x n, n impar, borde reflejado."""
    img = imagen_2d(img)
    n = entero_impar(n)
    con_borde = np.pad(img, n // 2, mode="reflect")
    ventanas = np.lib.stride_tricks.sliding_window_view(con_borde, (n, n))
    return np.median(ventanas, axis=(2, 3))
