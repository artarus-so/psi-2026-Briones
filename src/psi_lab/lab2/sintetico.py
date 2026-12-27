import numpy as np

from psi_lab.lab2.catalogo import inyectar
from psi_lab.lab2.filtrado import convolucion
from psi_lab.lab2.geometria import desplazar
from psi_lab.lab2.umbral import binarizar


def _gaussiana(forma, y_centro, x_centro, sigma):
    y_grilla, x_grilla = np.mgrid[0 : forma[0], 0 : forma[1]]
    return np.exp(-((y_grilla - y_centro) ** 2 + (x_grilla - x_centro) ** 2) / (2.0 * sigma**2))


def haz_sintetico(forma=(256, 256), sigma=2.12, radio_lobulo=13.9, amp_lobulo=0.12,
                  angulo=1.04):
    y_centro, x_centro = forma[0] // 2, forma[1] // 2
    haz = _gaussiana(forma, y_centro, x_centro, sigma)
    for numero_lobulo in range(4):
        angulo_lobulo = angulo + numero_lobulo * np.pi / 2
        haz += amp_lobulo * _gaussiana(forma, y_centro + radio_lobulo * np.sin(angulo_lobulo),
                                       x_centro + radio_lobulo * np.cos(angulo_lobulo), sigma)
    return haz / haz[y_centro, x_centro]


def primario_sintetico(forma=(256, 256), sigma=72.0):
    return _gaussiana(forma, forma[0] // 2, forma[1] // 2, sigma)


def disco(forma, y_centro, x_centro, radio, amplitud, sigma_haz):
    y_grilla, x_grilla = np.mgrid[0 : forma[0], 0 : forma[1]]
    plano = amplitud * ((y_grilla - y_centro) ** 2 + (x_grilla - x_centro) ** 2 <= radio**2)
    mitad = int(np.ceil(4 * sigma_haz))
    y_nucleo, x_nucleo = np.mgrid[-mitad : mitad + 1, -mitad : mitad + 1]
    nucleo = np.exp(-(y_nucleo**2 + x_nucleo**2) / (2.0 * sigma_haz**2))
    return convolucion(plano, nucleo / nucleo.sum())


def recta(forma, rho, theta, amplitud, semiancho=0.75):
    y_grilla, x_grilla = np.mgrid[0 : forma[0], 0 : forma[1]]
    distancia = x_grilla * np.cos(theta) + y_grilla * np.sin(theta) - rho
    return amplitud * (np.abs(distancia) <= semiancho)


def ruido(forma, sigma, sigma_haz, generador):
    blanco = generador.normal(size=forma)
    gaussiana_centrada = _gaussiana(forma, forma[0] // 2, forma[1] // 2, sigma_haz)
    filtro = np.fft.fft2(np.fft.ifftshift(gaussiana_centrada))
    correlacionado = np.fft.ifft2(np.fft.fft2(blanco) * filtro).real
    return sigma * correlacionado / correlacionado.std()


def jaccard(mascara_a, mascara_b):
    mascara_a = np.asarray(mascara_a, dtype=bool)
    mascara_b = np.asarray(mascara_b, dtype=bool)
    union = np.sum(mascara_a | mascara_b)
    if union:
        return float(np.sum(mascara_a & mascara_b) / union)
    else:
        return 1.0


def evaluar(compactas, mascara, fuentes, extendida, sigma, primario, k_corte=8.0):
    exigidas = [(y, x, flujo) for y, x, flujo in fuentes
                if flujo * primario[int(np.rint(y)), int(np.rint(x))] >= k_corte * sigma]
    filas_usadas = set()
    errores_flujo = []
    encontradas = 0
    for y, x, flujo in exigidas:
        mejor = None
        for fila, (y_fila, x_fila, flujo_fila) in enumerate(compactas):
            distancia = np.hypot(y_fila - y, x_fila - x)
            if (fila not in filas_usadas and distancia <= 1.0
                    and (mejor is None or distancia < mejor[1])):
                mejor = (fila, distancia, flujo_fila)
        if mejor is not None:
            filas_usadas.add(mejor[0])
            errores_flujo.append(abs(mejor[2] - flujo) / flujo)
            if errores_flujo[-1] <= 0.25:
                encontradas += 1
    sobrantes = len(compactas) - len(filas_usadas)
    mascara_verdadera = binarizar(extendida, 3.0 * sigma)
    iou = jaccard(mascara, mascara_verdadera)
    if errores_flujo:
        error_max = max(errores_flujo)
    else:
        error_max = 0.0
    return {
        "c1": encontradas == len(exigidas),
        "c2": sobrantes == 0,
        "c3": iou >= 0.60,
        "n_verdad": len(exigidas),
        "encontradas": encontradas,
        "sobrantes": sobrantes,
        "error_max": error_max,
        "iou": iou,
    }


def par_oculto(semilla, forma=(256, 256)):
    generador = np.random.default_rng(semilla)
    sigma_haz = generador.uniform(1.6, 3.2)
    radio_lobulo = generador.uniform(4.5, 7.5) * sigma_haz
    amp_lobulo = generador.uniform(0.03, 0.2)
    haz = haz_sintetico(forma, sigma_haz, radio_lobulo, amp_lobulo,
                        generador.uniform(0, np.pi / 2))
    sigma_primario = generador.uniform(50, 110)
    primario = primario_sintetico(forma, sigma_primario)
    fwhm = 2.3548 * sigma_haz

    y_disco, x_disco = generador.uniform(60, 196, 2)
    radio_disco = generador.uniform(8, 15)
    discos = [(y_disco, x_disco, radio_disco, generador.uniform(8, 15))]
    fuentes = []
    n_fuentes = generador.integers(5, 10)
    for _ in range(2000):
        if len(fuentes) == n_fuentes:
            break
        y, x = generador.uniform(12, forma[0] - 12), generador.uniform(12, forma[1] - 12)
        if np.hypot(y - y_disco, x - x_disco) < radio_disco + 2.5 * fwhm:
            continue
        if any(np.hypot(y - y_otra, x - x_otra) < 3 * fwhm for y_otra, x_otra, _ in fuentes):
            continue
        primario_local = primario[int(y), int(x)]
        if primario_local < 0.15:
            continue
        if not fuentes:
            pico = 80.0
        else:
            pico = generador.uniform(8.5, 30)
        fuentes.append((y, x, pico / primario_local))

    theta = generador.uniform(0, np.pi)
    y_cruzada, x_cruzada, _ = fuentes[generador.integers(1, len(fuentes))]
    rho = x_cruzada * np.cos(theta) + y_cruzada * np.sin(theta) + generador.uniform(-1, 1)
    linea = recta(forma, rho, theta, generador.uniform(5, 8))

    extendida = sum((disco(forma, *parametros, sigma_haz) for parametros in discos),
                    np.zeros(forma))
    cielo = extendida.copy()
    for y, x, flujo in fuentes:
        cielo = inyectar(cielo, haz, primario, y, x, flujo)
    dy, dx = generador.uniform(-1, 1, 2)
    imagen = cielo + ruido(forma, 1.0, sigma_haz, generador) + linea
    ep2 = (desplazar(cielo, dy, dx, "bilineal") + ruido(forma, 1.0, sigma_haz, generador)
           + linea)
    return {"imagen": imagen, "ep2": ep2, "haz": haz, "haz_primario": primario,
            "fuentes": fuentes, "extendida": extendida, "desplazamiento": (dy, dx),
            "sigma_haz": sigma_haz, "radio_lobulo": radio_lobulo, "amp_lobulo": amp_lobulo,
            "sigma_primario": sigma_primario, "theta": theta}
