import numpy as np

from psi_lab.lab2.entradas import elemento, imagen_2d, mascara_2d, real_finito
from psi_lab.lab2.filtrado import convolucion

GX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
GY = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float)


def sobel(img):
    """Magnitud y angulo (radianes, atan2) del gradiente.
    Gx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    Gy = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]"""
    img = imagen_2d(img)
    gradiente_x = convolucion(img, GX[::-1, ::-1])
    gradiente_y = convolucion(img, GY[::-1, ::-1])
    return np.hypot(gradiente_x, gradiente_y), np.arctan2(gradiente_y, gradiente_x)


def elemento_disco(radio):
    """Disco booleano, distancia euclidiana <= radio."""
    real_finito(radio, "radio", 0)
    radio_entero = int(radio)
    y_grilla, x_grilla = np.mgrid[-radio_entero : radio_entero + 1,
                                  -radio_entero : radio_entero + 1]
    return y_grilla**2 + x_grilla**2 <= radio**2


def _trasladar(mascara, dy, dx, relleno):
    filas, columnas = mascara.shape
    salida = np.full(mascara.shape, relleno)
    salida[max(0, -dy) : filas - max(0, dy), max(0, -dx) : columnas - max(0, dx)] = \
        mascara[max(0, dy) : filas - max(0, -dy), max(0, dx) : columnas - max(0, -dx)]
    return salida


def _desplazamientos(ee):
    fila_centro, columna_centro = ee.shape[0] // 2, ee.shape[1] // 2
    return [(fila - fila_centro, columna - columna_centro) for fila, columna in np.argwhere(ee)]


def erosion(mascara, ee):
    """Morfologia binaria. mascara y ee booleanos. ee es el elemento estructurante."""
    mascara, ee = mascara_2d(mascara), elemento(ee)
    salida = np.ones(mascara.shape, dtype=bool)
    for dy, dx in _desplazamientos(ee):
        salida &= _trasladar(mascara, dy, dx, True)
    return salida


def dilatacion(mascara, ee):
    """Morfologia binaria. mascara y ee booleanos. ee es el elemento estructurante."""
    mascara, ee = mascara_2d(mascara), elemento(ee)
    salida = np.zeros(mascara.shape, dtype=bool)
    for dy, dx in _desplazamientos(ee):
        salida |= _trasladar(mascara, -dy, -dx, False)
    return salida


def apertura(mascara, ee):
    """Morfologia binaria. mascara y ee booleanos. ee es el elemento estructurante."""
    return dilatacion(erosion(mascara, ee), ee)


def cierre(mascara, ee):
    """Morfologia binaria. mascara y ee booleanos. ee es el elemento estructurante."""
    return erosion(dilatacion(mascara, ee), ee)


def etiquetar(mascara, conectividad=8):
    filas, columnas = mascara.shape
    sin_etiqueta = mascara.size + 1
    numeros = np.arange(1, mascara.size + 1).reshape(mascara.shape)
    etiquetas = np.where(mascara, numeros, sin_etiqueta)
    vecinos = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if conectividad == 8:
        vecinos += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    while True:
        con_borde = np.pad(etiquetas, 1, constant_values=sin_etiqueta)
        menor = etiquetas.copy()
        for dy, dx in vecinos:
            menor = np.minimum(menor, con_borde[1 + dy : 1 + dy + filas, 1 + dx : 1 + dx + columnas])
        menor = np.where(mascara, menor, sin_etiqueta)
        if np.array_equal(menor, etiquetas):
            break
        etiquetas = menor
    distintas = np.unique(etiquetas[mascara])
    salida = np.zeros(mascara.shape, dtype=int)
    salida[mascara] = np.searchsorted(distintas, etiquetas[mascara]) + 1
    return salida, int(distintas.size)
