import numpy as np

from psi_lab.lab2.entradas import imagen_2d, real_finito
from psi_lab.lab2.geometria import desplazar, desplazar_fourier
from psi_lab.lab2.hough import hough
from psi_lab.lab2.morfologia import apertura, dilatacion, elemento_disco, etiquetar
from psi_lab.lab2.umbral import binarizar, sigma_mad

K_DETECCION = 5.0
RAZON_EXTENDIDA = 3.0
RAZON_RUIDO = 2.0
K_MASCARA = 3.0
VOTOS_MINIMOS = 30
TAM_AJUSTE = 64


def _validar(imagen, haz, haz_primario):
    imagen = imagen_2d(imagen, "imagen")
    haz = imagen_2d(haz, "haz")
    haz_primario = imagen_2d(haz_primario, "haz_primario")
    if haz.max() <= 0:
        raise ValueError("haz debe tener un pico positivo.")
    if haz_primario.shape != imagen.shape or haz_primario.max() <= 0:
        raise ValueError("haz_primario debe tener la forma de imagen y un máximo positivo.")
    return imagen, haz, haz_primario


def medir_haz(haz):
    haz = np.asarray(haz, dtype=float)
    y_pico, x_pico = np.unravel_index(np.argmax(haz), haz.shape)
    pico = haz[y_pico, x_pico]
    etiquetas, _ = etiquetar(haz >= 0.5 * pico)
    area_media = int(np.sum(etiquetas == etiquetas[y_pico, x_pico]))
    y_grilla, x_grilla = np.indices(haz.shape)
    distancia_al_pico = np.hypot(y_grilla - y_pico, x_grilla - x_pico)
    radio = distancia_al_pico[np.abs(haz) > 1e-3 * pico].max()
    return {"centro": (int(y_pico), int(x_pico)), "area_media": area_media,
            "fwhm": float(2.0 * np.sqrt(area_media / np.pi)), "radio": float(radio)}


def radio_estructurante(fwhm):
    return max(1.0, np.floor(fwhm / 4.0 + 0.5))


def haz_en(haz, forma, y, x, centro):
    y_entero, x_entero = int(np.floor(y)), int(np.floor(x))
    haz_movido = desplazar_fourier(haz, y - y_entero, x - x_entero)
    corrimiento_y, corrimiento_x = y_entero - centro[0], x_entero - centro[1]
    y_ini, y_fin = max(0, corrimiento_y), min(forma[0], haz.shape[0] + corrimiento_y)
    x_ini, x_fin = max(0, corrimiento_x), min(forma[1], haz.shape[1] + corrimiento_x)
    salida = np.zeros(forma)
    if y_ini < y_fin and x_ini < x_fin:
        salida[y_ini:y_fin, x_ini:x_fin] = haz_movido[
            y_ini - corrimiento_y : y_fin - corrimiento_y,
            x_ini - corrimiento_x : x_fin - corrimiento_x]
    return salida


def primario_en(haz_primario, y, x):
    primario = np.asarray(haz_primario, dtype=float)
    y_ini, x_ini = int(y), int(x)
    y_sig = min(y_ini + 1, primario.shape[0] - 1)
    x_sig = min(x_ini + 1, primario.shape[1] - 1)
    peso_y, peso_x = y - y_ini, x - x_ini
    return float((1 - peso_y) * (1 - peso_x) * primario[y_ini, x_ini]
                 + peso_y * (1 - peso_x) * primario[y_sig, x_ini]
                 + (1 - peso_y) * peso_x * primario[y_ini, x_sig]
                 + peso_y * peso_x * primario[y_sig, x_sig])


def inyectar(imagen, haz, haz_primario, y, x, flujo):
    """Devuelve una copia de `imagen` con una fuente puntual agregada.
    flujo es intrinseco. El pico agregado, si el haz cabe en la imagen,
    es flujo * P en (y, x). No modifica `imagen`."""
    imagen, haz, haz_primario = _validar(imagen, haz, haz_primario)
    real_finito(flujo, "flujo")
    if not (0 <= real_finito(y, "y") <= imagen.shape[0] - 1
            and 0 <= real_finito(x, "x") <= imagen.shape[1] - 1):
        raise ValueError("(y, x) debe estar dentro de la imagen.")
    centro = np.unravel_index(np.argmax(haz), haz.shape)
    pico = flujo * primario_en(haz_primario, y, x)
    return imagen + pico * haz_en(haz, imagen.shape, y, x, centro)


def estimar_ruido(imagen, fwhm):
    imagen = np.asarray(imagen, dtype=float)
    region = np.ones(imagen.shape, dtype=bool)
    elemento = elemento_disco(fwhm)
    for _ in range(20):
        mediana = np.median(imagen[region])
        fuera = np.abs(imagen - mediana) > 3.0 * sigma_mad(imagen, region)
        nueva_region = ~dilatacion(fuera, elemento)
        if np.array_equal(nueva_region, region):
            break
        region = nueva_region
    return float(np.median(imagen[region])), sigma_mad(imagen, region), region


def _distancia(forma, rho, theta):
    y_grilla, x_grilla = np.indices(forma)
    return x_grilla * np.cos(theta) + y_grilla * np.sin(theta) - rho


def _ajustar_recta(ys, xs):
    y_medio, x_medio = ys.mean(), xs.mean()
    _, vectores = np.linalg.eigh(np.cov(np.vstack([xs - x_medio, ys - y_medio])))
    theta = float(np.arctan2(vectores[1, 0], vectores[0, 0]) % np.pi)
    return float(x_medio * np.cos(theta) + y_medio * np.sin(theta)), theta


def detectar_recta(imagen, sigma, fwhm):
    radio = radio_estructurante(fwhm)
    sobre_umbral = binarizar(imagen, 3.0 * sigma)
    angosto = sobre_umbral & ~apertura(sobre_umbral, elemento_disco(radio))
    acumulador, rhos, angulos = hough(angosto)
    if acumulador.max() < VOTOS_MINIMOS:
        return None
    fila, columna = np.unravel_index(np.argmax(acumulador), acumulador.shape)
    rho, theta = 0.5 * (rhos[fila] + rhos[fila + 1]), float(angulos[columna])
    return {"rho": rho, "theta": theta, "votos": int(acumulador.max()),
            "acumulador": acumulador, "rhos": rhos, "angulos": angulos, "angosto": angosto,
            "radio_ee": radio}


def _valor_ajustado(imagen, y, x, vecinos_y, vecinos_x):
    valores = imagen[vecinos_y, vecinos_x]
    dy, dx = vecinos_y - y, vecinos_x - x
    diseno = np.column_stack([np.ones(dy.size), dy, dx, dy * dy, dx * dx, dy * dx])
    if np.all(valores > 0):
        return np.exp(np.linalg.lstsq(diseno, np.log(valores), rcond=None)[0][0])
    return np.linalg.lstsq(diseno, valores, rcond=None)[0][0]


def restar_recta(imagen, recta, lejos=3.5):
    coseno, seno = np.cos(recta["theta"]), np.sin(recta["theta"])
    fondo = 0.5 * (desplazar(imagen, -lejos * seno, -lejos * coseno, "bilineal")
                   + desplazar(imagen, lejos * seno, lejos * coseno, "bilineal"))
    exceso = imagen - fondo
    distancia = _distancia(imagen.shape, recta["rho"], recta["theta"])
    amplitud = float(np.median(exceso[np.abs(distancia) <= 0.5]))
    for _ in range(3):
        ys, xs = np.nonzero((np.abs(distancia) <= 1.0) & (exceso > 0.5 * amplitud))
        recta["rho"], recta["theta"] = _ajustar_recta(ys, xs)
        distancia = _distancia(imagen.shape, recta["rho"], recta["theta"])

    cerca = np.abs(distancia) <= 2.0
    orden = np.argsort(np.abs(distancia[cerca]))
    distancias = np.abs(distancia[cerca])[orden]
    alto = (exceso[cerca] > 0.5 * amplitud)[orden]
    aciertos = np.cumsum(alto) + np.sum(~alto) - np.cumsum(~alto)
    mejor = int(np.argmax(aciertos))
    siguiente = distancias[min(mejor + 1, distancias.size - 1)]
    semiancho = float(0.5 * (distancias[mejor] + siguiente))
    recta["semiancho"] = semiancho
    en_recta = np.abs(distancia) <= semiancho - 0.05
    recta["amplitud"] = float(np.median(exceso[en_recta]))
    fuera = np.abs(distancia) > semiancho + 0.05
    for y, x in zip(*np.nonzero(~en_recta & ~fuera)):
        y_ini, x_ini = max(0, y - 3), max(0, x - 3)
        vecinos_y, vecinos_x = np.nonzero(fuera[y_ini : y + 4, x_ini : x + 4])
        if vecinos_y.size < 8:
            continue
        esperado = _valor_ajustado(imagen, y, x, vecinos_y + y_ini, vecinos_x + x_ini)
        en_recta[y, x] = imagen[y, x] - esperado > 0.5 * recta["amplitud"]
    return imagen - recta["amplitud"] * en_recta, en_recta


def espectro_ruido(imagen, region, tam):
    suma = np.zeros((tam, tam))
    n_teselas = 0
    for y in range(0, imagen.shape[0] - tam + 1, tam // 4):
        for x in range(0, imagen.shape[1] - tam + 1, tam // 4):
            dentro = region[y : y + tam, x : x + tam]
            if dentro.mean() >= 0.9:
                tesela = np.where(dentro, imagen[y : y + tam, x : x + tam], 0.0)
                suma += np.abs(np.fft.fft2(tesela)) ** 2 / dentro.mean()
                n_teselas += 1
    if n_teselas < 3:
        return np.ones((tam, tam))
    return suma / n_teselas + 1e-6 * suma.max() / n_teselas


class Ajustador:
    def __init__(self, haz, centro, espectro, tam):
        self.tam = tam
        self.espectro = espectro
        y_centro, x_centro = centro
        y_ini, y_fin = max(0, y_centro - tam), min(haz.shape[0], y_centro + tam)
        x_ini, x_fin = max(0, x_centro - tam), min(haz.shape[1], x_centro + tam)
        self.haz_centrado = np.zeros((2 * tam, 2 * tam))
        self.haz_centrado[y_ini - y_centro + tam : y_fin - y_centro + tam,
                          x_ini - x_centro + tam : x_fin - x_centro + tam] = haz[y_ini:y_fin,
                                                                                 x_ini:x_fin]
        self.modelos = {}

    def modelo(self, fraccion_y, fraccion_x):
        clave = (round(fraccion_y, 4), round(fraccion_x, 4))
        if clave not in self.modelos:
            tam, mitad = self.tam, self.tam // 2
            movido = haz_en(self.haz_centrado, self.haz_centrado.shape,
                            tam + fraccion_y, tam + fraccion_x, (tam, tam))
            self.modelos[clave] = movido[tam - mitad : tam + mitad, tam - mitad : tam + mitad]
        return self.modelos[clave]

    def ajustar(self, residuo, y, x):
        mitad = self.tam // 2
        filas, columnas = residuo.shape
        y_ini, y_fin = max(0, y - mitad), min(filas, y + mitad)
        x_ini, x_fin = max(0, x - mitad), min(columnas, x + mitad)
        recorte = np.zeros((self.tam, self.tam))
        dentro = np.zeros((self.tam, self.tam), dtype=bool)
        destino = (slice(y_ini - y + mitad, y_fin - y + mitad),
                   slice(x_ini - x + mitad, x_fin - x + mitad))
        recorte[destino] = residuo[y_ini:y_fin, x_ini:x_fin]
        dentro[destino] = True
        espectro_recorte = np.fft.fft2(recorte)

        def evaluar(fraccion_y, fraccion_x):
            espectro_modelo = np.fft.fft2(self.modelo(fraccion_y, fraccion_x) * dentro)
            proyeccion = np.sum(np.conj(espectro_modelo) * espectro_recorte / self.espectro).real
            norma = np.sum(np.abs(espectro_modelo) ** 2 / self.espectro)
            return proyeccion * abs(proyeccion) / norma, proyeccion / norma

        fraccion_y, fraccion_x = 0.0, 0.0
        for paso in (0.2, 0.05):
            opciones = [(fraccion_y + i * paso, fraccion_x + j * paso)
                        for i in range(-2, 3) for j in range(-2, 3)]
            fraccion_y, fraccion_x = max(opciones, key=lambda opcion: evaluar(*opcion)[0])
        return y + fraccion_y, x + fraccion_x, float(evaluar(fraccion_y, fraccion_x)[1])


def _area_media(residuo, y, x, radio):
    radio = int(np.ceil(radio))
    y_ini, x_ini = max(0, y - radio), max(0, x - radio)
    ventana = residuo[y_ini : y + radio + 1, x_ini : x + radio + 1] >= 0.5 * residuo[y, x]
    etiquetas, _ = etiquetar(ventana)
    region = etiquetas == etiquetas[y - y_ini, x - x_ini]
    region_completa = np.zeros(residuo.shape, dtype=bool)
    region_completa[y_ini : y + radio + 1, x_ini : x + radio + 1] = region
    return int(region.sum()), region_completa


def analizar(imagen, haz, haz_primario, k=K_DETECCION):
    imagen = np.asarray(imagen, dtype=float)
    haz = np.asarray(haz, dtype=float)
    medida_haz = medir_haz(haz)
    fwhm, centro = medida_haz["fwhm"], medida_haz["centro"]

    fondo, sigma, region_ruido = estimar_ruido(imagen, fwhm)
    residuo = imagen - fondo
    recta = detectar_recta(residuo, sigma, fwhm)
    en_recta = np.zeros(imagen.shape, dtype=bool)
    if recta is not None:
        residuo, en_recta = restar_recta(residuo, recta)
    tam = max(TAM_AJUSTE, 2 * int(np.ceil(medida_haz["radio"])) + 2)
    espectro = espectro_ruido(residuo, region_ruido & ~en_recta, tam)
    ajustador = Ajustador(haz, centro, espectro, tam)

    extendida = np.zeros(imagen.shape, dtype=bool)
    bloqueados = np.zeros(imagen.shape, dtype=bool)
    componentes = []
    descriptores = []
    for _ in range(2000):
        candidatos = np.where(bloqueados | extendida, -np.inf, residuo)
        y, x = np.unravel_index(np.argmax(candidatos), candidatos.shape)
        pico = candidatos[y, x]
        if pico < k * sigma:
            break
        area, region_media = _area_media(residuo, y, x, 3.0 * fwhm)
        cociente = area / medida_haz["area_media"]
        if cociente > RAZON_EXTENDIDA:
            descriptores.append((int(y), int(x), float(pico), cociente, "extendida"))
            extendida |= region_media
            continue
        if cociente > RAZON_RUIDO:
            descriptores.append((int(y), int(x), float(pico), cociente, "ruido"))
            bloqueados |= region_media
            continue
        y_fuente, x_fuente, amplitud = ajustador.ajustar(residuo, y, x)
        if amplitud <= 0:
            bloqueados[y, x] = True
            continue
        descriptores.append((int(y), int(x), float(pico), cociente, "compacta"))
        residuo = residuo - amplitud * haz_en(haz, imagen.shape, y_fuente, x_fuente, centro)
        componentes.append((y_fuente, x_fuente, amplitud))
        if residuo[y, x] >= pico:
            bloqueados[y, x] = True

    filas_catalogo = []
    for y_fuente, x_fuente, amplitud in componentes:
        primario = primario_en(haz_primario, y_fuente, x_fuente)
        if amplitud >= k * sigma and primario > 0:
            filas_catalogo.append((y_fuente, x_fuente, amplitud / primario))
    filas_catalogo.sort(key=lambda fila: -fila[2])
    compactas = np.array(filas_catalogo, dtype=float).reshape(-1, 3)

    sobre_umbral = residuo >= K_MASCARA * sigma
    etiquetas, _ = etiquetar(sobre_umbral)
    elegidas = np.unique(etiquetas[extendida & sobre_umbral])
    mascara = np.isin(etiquetas, elegidas[elegidas > 0])

    return {"compactas": compactas, "mascara": mascara,
            "fondo": fondo, "sigma": sigma, "region_ruido": region_ruido, "haz": medida_haz,
            "recta": recta, "en_recta": en_recta, "extendida_semilla": extendida,
            "descriptores": descriptores}


def catalogo(imagen, haz, haz_primario):
    """Devuelve (compactas, mascara).
    compactas: arreglo float (N, 3) con columnas y, x, flujo intrinseco,
    ordenado por flujo decreciente. N puede ser 0, y entonces la forma es (0, 3).
    mascara: booleano, misma forma que imagen, True en la emision extendida.
    Coordenadas en pixeles, eje 0 = y, eje 1 = x."""
    resultado = analizar(*_validar(imagen, haz, haz_primario))
    return resultado["compactas"], resultado["mascara"]
