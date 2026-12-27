from pathlib import Path

import numpy as np
from astropy.io import fits

NOMBRES = ("campo_a", "campo_a_ep2", "campo_b", "campo_b_ep2", "haz", "haz_primario")


def cargar(directorio):
    """Lee los seis FITS. Devuelve un diccionario de arreglos float32:
    campo_a, campo_a_ep2, campo_b, campo_b_ep2, haz, haz_primario."""
    datos = {}
    for nombre in NOMBRES:
        ruta = Path(directorio) / f"{nombre}.fits"
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontró {ruta}.")
        with fits.open(ruta) as archivo_fits:
            datos[nombre] = np.asarray(archivo_fits[0].data, dtype=np.float32)
    return datos
