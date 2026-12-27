from numbers import Integral, Real

import numpy as np


def imagen_2d(img, nombre="img"):
    try:
        arreglo = np.asarray(img, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{nombre} debe ser un arreglo numérico.") from error
    if arreglo.ndim != 2 or arreglo.size == 0:
        raise ValueError(f"{nombre} debe ser un arreglo 2D no vacío.")
    if not np.all(np.isfinite(arreglo)):
        raise ValueError(f"{nombre} debe contener valores finitos.")
    return arreglo


def mascara_2d(mascara, nombre="mascara"):
    arreglo = np.asarray(mascara)
    if arreglo.dtype != bool or arreglo.ndim != 2 or arreglo.size == 0:
        raise ValueError(f"{nombre} debe ser un arreglo booleano 2D no vacío.")
    return arreglo


def elemento(ee):
    ee = mascara_2d(ee, "ee")
    if ee.shape[0] % 2 == 0 or ee.shape[1] % 2 == 0:
        raise ValueError("ee debe tener lados impares.")
    return ee


def entero_impar(n, nombre="n"):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1 or n % 2 == 0:
        raise ValueError(f"{nombre} debe ser un entero positivo impar.")
    return int(n)


def entero_positivo(n, nombre):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError(f"{nombre} debe ser un entero positivo.")
    return int(n)


def real_finito(valor, nombre, minimo=None, estricto=False):
    if isinstance(valor, bool) or not isinstance(valor, Real) or not np.isfinite(valor):
        raise ValueError(f"{nombre} debe ser un número real finito.")
    if minimo is not None and (valor < minimo or (estricto and valor == minimo)):
        if estricto:
            signo = ">"
        else:
            signo = ">="
        raise ValueError(f"{nombre} debe ser {signo} {minimo}.")
    return float(valor)


def opcion(valor, opciones, nombre):
    if valor not in opciones:
        raise ValueError(f"{nombre} debe ser uno de {opciones}.")
    return valor
