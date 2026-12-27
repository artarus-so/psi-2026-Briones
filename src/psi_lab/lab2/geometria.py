import numpy as np

from psi_lab.lab2.entradas import imagen_2d, opcion, real_finito
from psi_lab.lab2.umbral import sigma_mad


def _leer(img, y, x):
    filas, columnas = img.shape
    y = y.astype(int)
    x = x.astype(int)
    dentro = (y >= 0) & (y < filas) & (x >= 0) & (x < columnas)
    salida = np.zeros(y.shape, dtype=float)
    salida[dentro] = img[y[dentro], x[dentro]]
    return salida


def desplazar(img, dy, dx, metodo):
    """metodo en {'vecino', 'bilineal'}.
    El contenido se mueve +(dy, dx) pixeles: la salida en (y, x) muestra
    la entrada en (y - dy, x - dx). dy y dx pueden ser fraccionarios.
    Fuera del borde, el valor es 0."""
    img = imagen_2d(img)
    dy, dx = real_finito(dy, "dy"), real_finito(dx, "dx")
    opcion(metodo, ("vecino", "bilineal"), "metodo")
    y_salida, x_salida = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    y_origen = y_salida - dy
    x_origen = x_salida - dx
    if metodo == "vecino":
        return _leer(img, np.floor(y_origen + 0.5), np.floor(x_origen + 0.5))

    y_abajo = np.floor(y_origen)
    x_abajo = np.floor(x_origen)
    peso_y = y_origen - y_abajo
    peso_x = x_origen - x_abajo
    return (
        (1 - peso_y) * (1 - peso_x) * _leer(img, y_abajo, x_abajo)
        + peso_y * (1 - peso_x) * _leer(img, y_abajo + 1, x_abajo)
        + (1 - peso_y) * peso_x * _leer(img, y_abajo, x_abajo + 1)
        + peso_y * peso_x * _leer(img, y_abajo + 1, x_abajo + 1)
    )


def desplazar_fourier(img, dy, dx):
    img = np.asarray(img, dtype=float)
    filas, columnas = img.shape
    con_ceros = np.zeros((2 * filas, 2 * columnas))
    con_ceros[:filas, :columnas] = img
    frecuencia_y = np.fft.fftfreq(2 * filas)[:, None]
    frecuencia_x = np.fft.fftfreq(2 * columnas)[None, :]
    fase = np.exp(-2j * np.pi * (frecuencia_y * dy + frecuencia_x * dx))
    salida = np.fft.ifft2(np.fft.fft2(con_ceros) * fase).real
    return salida[:filas, :columnas]


def _correlacionar(referencia, imagen):
    forma = (2 * referencia.shape[0], 2 * referencia.shape[1])
    espectro = np.conj(np.fft.fft2(referencia, s=forma)) * np.fft.fft2(imagen, s=forma)
    correlacion = np.fft.ifft2(espectro).real
    fila_pico, columna_pico = np.unravel_index(np.argmax(correlacion), forma)
    if fila_pico >= forma[0] // 2:
        dy = fila_pico - forma[0]
    else:
        dy = fila_pico
    if columna_pico >= forma[1] // 2:
        dx = columna_pico - forma[1]
    else:
        dx = columna_pico
    pasos = np.arange(-1.5, 1.51, 0.02)
    candidatos_y, candidatos_x = dy + pasos, dx + pasos
    indice_y = np.fft.fftfreq(forma[0]) * forma[0]
    indice_x = np.fft.fftfreq(forma[1]) * forma[1]
    correlacion_fina = (np.exp(2j * np.pi * np.outer(candidatos_y, indice_y) / forma[0])
                        @ espectro
                        @ np.exp(2j * np.pi * np.outer(indice_x, candidatos_x) / forma[1])).real
    mejor_y, mejor_x = np.unravel_index(np.argmax(correlacion_fina), correlacion_fina.shape)
    return float(candidatos_y[mejor_y]), float(candidatos_x[mejor_x])


def _apertura_gris(img):
    cruz = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
    filas, columnas = img.shape

    def vecinos(arreglo):
        con_borde = np.pad(arreglo, 1, mode="edge")
        return [con_borde[1 + dy : 1 + dy + filas, 1 + dx : 1 + dx + columnas] for dy, dx in cruz]

    erosionada = np.min(vecinos(img), axis=0)
    return np.max(vecinos(erosionada), axis=0)


def _significativo(img):
    centrada = img - np.median(img)
    return np.where(centrada >= 3.0 * sigma_mad(centrada), centrada, 0.0)


def estimar_desplazamiento(referencia, imagen):
    """(dy, dx) tal que el contenido de `imagen` es el de `referencia`
    desplazado en +(dy, dx). Misma convencion que desplazar.
    Precision subpixel."""
    referencia = imagen_2d(referencia, "referencia")
    imagen = imagen_2d(imagen, "imagen")
    if referencia.shape != imagen.shape:
        raise ValueError("referencia e imagen deben tener la misma forma.")
    referencia = _significativo(_apertura_gris(referencia))
    imagen = _significativo(_apertura_gris(imagen))
    if not referencia.any() or not imagen.any():
        raise ValueError("las imágenes no tienen estructura que correlacionar.")
    return _correlacionar(referencia, imagen)
