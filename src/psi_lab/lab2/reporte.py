import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from psi_lab.lab2.catalogo import (
    K_DETECCION,
    K_MASCARA,
    RAZON_EXTENDIDA,
    RAZON_RUIDO,
    TAM_AJUSTE,
    VOTOS_MINIMOS,
    analizar,
    inyectar,
    medir_haz,
    radio_estructurante,
)
from psi_lab.lab2.contraste import estiramiento
from psi_lab.lab2.filtrado import (
    convolucion,
    kernel_gaussiano,
    kernel_promedio,
    mediana,
)
from psi_lab.lab2.geometria import _correlacionar, desplazar, estimar_desplazamiento
from psi_lab.lab2.hough import hough
from psi_lab.lab2.morfologia import apertura, dilatacion, elemento_disco, sobel
from psi_lab.lab2.sintetico import evaluar, par_oculto, ruido
from psi_lab.lab2.umbral import umbral_otsu

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 150,
                     "savefig.bbox": "tight"})

CAMPOS = ("campo_a", "campo_b")
ETIQUETA = {"campo_a": "Campo A", "campo_b": "Campo B"}


def _con_coma(valor, decimales=2):
    return f"{valor:.{decimales}f}".replace(".", ",")


def _guardar_tabla(ruta, columnas, filas, decimales=3):
    def formatear(valor):
        if not isinstance(valor, (float, np.floating)):
            return str(valor)
        if abs(valor) < 0.5 * 10.0**-decimales:
            valor = 0.0
        return f"{valor:.{decimales}f}"

    with open(f"{ruta}.csv", "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo, lineterminator="\n")
        escritor.writerow(columnas)
        escritor.writerows([formatear(valor) for valor in fila] for fila in filas)


def _para_ver(imagen):
    return np.arcsinh(np.asarray(imagen) / 2.0)


def _gaussiana(sigma):
    y_grilla, x_grilla = np.mgrid[0:65, 0:65]
    return np.exp(-((y_grilla - 32) ** 2 + (x_grilla - 32) ** 2) / (2 * sigma**2))


def tabla_filtros(salida, sigma=2.0):
    original = _gaussiana(sigma)
    filas = [("original", "-", original.max(), original.sum(), 1.0)]
    for n in (3, 7):
        filtradas = {
            f"gaussiano (σ = {_con_coma(n / 4)})": convolucion(original, kernel_gaussiano(n / 4, n)),
            "promedio": convolucion(original, kernel_promedio(n)),
            "mediana": mediana(original, n),
        }
        for nombre, filtrada in filtradas.items():
            filas.append((nombre, n, filtrada.max(), filtrada.sum(),
                          filtrada.sum() / original.sum()))
    _guardar_tabla(Path(salida) / "tabla_filtros",
                   ["filtro", "n", "pico", "suma", "suma/suma0"], filas)


def tabla_desplazar(salida, sigma):
    original = _gaussiana(sigma)
    filas = [("original", "-", original.max(), original.sum(), 1.0)]
    for dy, dx in ((0.5, 0.0), (0.5, 0.5)):
        for metodo in ("vecino", "bilineal"):
            desplazada = desplazar(original, dy, dx, metodo)
            filas.append((metodo, f"({_con_coma(dy, 1)}; {_con_coma(dx, 1)})",
                          desplazada.max(), desplazada.sum(),
                          desplazada.sum() / original.sum()))
    _guardar_tabla(Path(salida) / "tabla_desplazar",
                   ["método", "(dy; dx)", "pico", "suma", "suma/suma0"], filas)


def figura_haz(salida, haz, primario, medida_haz):
    y_centro, x_centro = medida_haz["centro"]
    medio_lado = 24
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    recorte = haz[y_centro - medio_lado : y_centro + medio_lado + 1,
                  x_centro - medio_lado : x_centro + medio_lado + 1]
    extension = (x_centro - medio_lado - 0.5, x_centro + medio_lado + 0.5,
                 y_centro + medio_lado + 0.5, y_centro - medio_lado - 0.5)
    dibujo = ejes[0].imshow(np.arcsinh(recorte / 0.02), cmap="magma", extent=extension)
    ejes[0].contour(np.arange(x_centro - medio_lado, x_centro + medio_lado + 1),
                    np.arange(y_centro - medio_lado, y_centro + medio_lado + 1), recorte,
                    levels=[0.5], colors="cyan", linewidths=0.8)
    ejes[0].set_title(f"haz, asinh(H/0,02); contorno 0,5: FWHM {_con_coma(medida_haz['fwhm'])} px")
    fig.colorbar(dibujo, ax=ejes[0], fraction=0.046)
    dibujo = ejes[1].imshow(primario, cmap="viridis", vmin=0, vmax=1)
    ejes[1].set_title(f"haz primario: {_con_coma(primario.min(), 3)} a "
                      f"{_con_coma(primario.max(), 3)}")
    fig.colorbar(dibujo, ax=ejes[1], fraction=0.046)
    for eje in ejes:
        eje.set_xlabel("x [px]")
        eje.set_ylabel("y [px]")
    fig.savefig(Path(salida) / "fig_haz.png")
    plt.close(fig)


def figura_histogramas(salida, datos, resultados):
    fig, ejes = plt.subplots(2, 2, figsize=(7.2, 6.0), gridspec_kw={"width_ratios": [1.6, 1]})
    filas = []
    for fila_figura, campo in enumerate(CAMPOS):
        imagen, resultado = datos[campo], resultados[campo]
        fondo, sigma, region = resultado["fondo"], resultado["sigma"], resultado["region_ruido"]
        otsu = umbral_otsu(imagen)
        umbral_k = fondo + K_DETECCION * sigma
        filas.append((ETIQUETA[campo], fondo, sigma, region.mean(), otsu, umbral_k))
        eje = ejes[fila_figura, 0]
        eje.hist(imagen.ravel(), bins=300, range=(imagen.min(), 30.0), color="0.4", log=True)
        eje.axvline(otsu, color="tab:red", label=f"Otsu = {_con_coma(otsu)}")
        eje.axvline(umbral_k, color="tab:blue",
                    label=f"fondo + {K_DETECCION:g}σ = {_con_coma(umbral_k)}")
        eje.axvspan(fondo - sigma, fondo + sigma, color="tab:green", alpha=0.2,
                    label=f"fondo ± σ (σ = {_con_coma(sigma, 3)})")
        eje.set_xlabel("intensidad [Jy/beam]")
        eje.set_ylabel("píxeles")
        eje.set_title(f"{ETIQUETA[campo]}: {int((imagen > 30).sum())} píxeles sobre 30 Jy/beam "
                      "fuera del eje")
        eje.legend(fontsize=7)
        eje = ejes[fila_figura, 1]
        eje.imshow(_para_ver(imagen), cmap="gray")
        eje.imshow(np.where(region, np.nan, 1.0), cmap="autumn", alpha=0.45, vmin=0, vmax=1)
        eje.set_title(f"región de σ ({100 * region.mean():.0f} %), sin color")
        eje.set_xticks([])
        eje.set_yticks([])
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig_histogramas.png")
    plt.close(fig)
    _guardar_tabla(Path(salida) / "tabla_ruido",
                   ["campo", "fondo", "σ", "fracción en la región", "Otsu",
                    f"fondo + {K_DETECCION:g}σ"], filas)


def figura_estiramientos(salida, imagen, compactas):
    (y1, x1), (y2, x2) = [(int(np.rint(fila[0])), int(np.rint(fila[1])))
                          for fila in compactas[:2]]
    filas = [("original (Jy/beam)", imagen[y1, x1], imagen[y2, x2],
              imagen[y1, x1] / imagen[y2, x2])]
    estiradas = {}
    for nombre, modo, gamma in (("lineal", "lineal", 1.0), ("gamma 0,5", "gamma", 0.5),
                                ("log", "log", 1.0), ("ecualización", "ecualizacion", 1.0)):
        estirada = estiramiento(imagen, modo, gamma)
        estiradas[nombre] = estirada
        filas.append((nombre, estirada[y1, x1], estirada[y2, x2],
                      estirada[y1, x1] / estirada[y2, x2]))
    _guardar_tabla(Path(salida) / "tabla_cocientes",
                   ["imagen", "pico 1", "pico 2", "cociente"], filas)
    fig, ejes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    for eje, nombre in zip(ejes, ("lineal", "log", "ecualización")):
        eje.imshow(estiradas[nombre], cmap="gray", vmin=0, vmax=1)
        eje.set_title(nombre)
        eje.plot([x1, x2], [y1, y2], "o", mfc="none", mec="tab:red", ms=9)
        eje.set_xticks([])
        eje.set_yticks([])
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig_estiramientos.png")
    plt.close(fig)


def _posiciones_vacias(resultado, n, fwhm, generador):
    ocupado = resultado["en_recta"] | resultado["mascara"] | resultado["extendida_semilla"]
    prohibido = dilatacion(ocupado, elemento_disco(2 * fwhm))
    libres = resultado["region_ruido"] & ~prohibido
    margen = int(np.ceil(3 * fwhm))
    libres[:margen] = libres[-margen:] = False
    libres[:, :margen] = libres[:, -margen:] = False
    ys, xs = np.nonzero(libres)
    elegidas = []
    for _ in range(5000):
        sorteado = generador.integers(ys.size)
        y = ys[sorteado] + generador.uniform(-0.5, 0.5)
        x = xs[sorteado] + generador.uniform(-0.5, 0.5)
        if any(np.hypot(y - fila[0], x - fila[1]) < 4 * fwhm for fila in resultado["compactas"]):
            continue
        if any(np.hypot(y - y_otra, x - x_otra) < 6 * fwhm for y_otra, x_otra in elegidas):
            continue
        elegidas.append((y, x))
        if len(elegidas) == n:
            break
    return elegidas


def _emparejar(filas, y, x, radio=1.0):
    distancias = [np.hypot(fila[0] - y, fila[1] - x) for fila in filas]
    if distancias and min(distancias) <= radio:
        return int(np.argmin(distancias))
    return None


def curva_inyeccion(datos, campo, resultado, niveles, umbrales_k, repeticiones, generador):
    imagen, haz, primario = datos[campo], datos["haz"], datos["haz_primario"]
    curva = {k: {"nivel": [], "detectadas": [], "total": [], "falsas": 0}
             for k in umbrales_k}
    for nivel in niveles:
        detectadas = dict.fromkeys(umbrales_k, 0)
        total = dict.fromkeys(umbrales_k, 0)
        for _ in range(repeticiones):
            con_fuentes, inyectadas = imagen, []
            for y, x in _posiciones_vacias(resultado, 6, resultado["haz"]["fwhm"], generador):
                flujo = nivel * resultado["sigma"] / primario[int(np.rint(y)), int(np.rint(x))]
                con_fuentes = inyectar(con_fuentes, haz, primario, y, x, flujo)
                inyectadas.append((y, x, flujo))
            for k in umbrales_k:
                filas = list(analizar(con_fuentes, haz, primario, k=k)["compactas"])
                filas_usadas = set()
                for y, x, flujo in inyectadas:
                    fila = _emparejar(filas, y, x)
                    if fila is not None:
                        filas_usadas.add(fila)
                        detectadas[k] += 1
                    total[k] += 1
                curva[k]["falsas"] += sum(
                    1 for numero, fila in enumerate(filas)
                    if numero not in filas_usadas
                    and _emparejar(resultado["compactas"], fila[0], fila[1]) is None)
        for k in umbrales_k:
            curva[k]["nivel"].append(float(nivel))
            curva[k]["detectadas"].append(detectadas[k])
            curva[k]["total"].append(total[k])
    return curva


def figura_inyeccion(salida, curvas):
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    filas = []
    for eje, (campo, curvas_campo) in zip(ejes, curvas.items()):
        for k, curva in curvas_campo.items():
            if k == "Otsu":
                nombre = f"Otsu (K = {_con_coma(curva['k'], 1)})"
                estilo = ":^"
            elif k == K_DETECCION:
                nombre = f"K = {k:g}"
                estilo = "-o"
            else:
                nombre = f"K = {k:g}"
                estilo = "--."
            fraccion = np.array(curva["detectadas"]) / np.array(curva["total"])
            eje.plot(curva["nivel"], fraccion, estilo, label=nombre, ms=4)
            for nivel, detectadas, total in zip(curva["nivel"], curva["detectadas"],
                                                curva["total"]):
                filas.append((ETIQUETA[campo], nombre, nivel, detectadas, total,
                              detectadas / total))
        eje.axvline(8.0, color="0.5", lw=0.8, ls=":")
        eje.text(8.1, 0.05, "corte 8σ", fontsize=7, color="0.4")
        eje.set_xlabel("pico inyectado S·P [σ]")
        eje.set_title(ETIQUETA[campo])
        eje.grid(alpha=0.3)
        eje.legend(fontsize=7, loc="center right")
    ejes[0].set_ylabel("fracción detectada")
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig_inyeccion.png")
    plt.close(fig)
    _guardar_tabla(Path(salida) / "tabla_inyeccion",
                   ["campo", "umbral", "pico [σ]", "detectadas", "inyectadas", "fracción"],
                   filas, decimales=2)
    falsas = []
    for k in curvas["campo_a"]:
        if k == "Otsu":
            nombre = "Otsu"
        else:
            nombre = f"K = {k:g}"
        falsas.append((nombre, *[curvas[campo][k]["falsas"] for campo in curvas]))
    _guardar_tabla(Path(salida) / "tabla_falsas",
                   ["umbral"] + [f"filas sobrantes {ETIQUETA[campo]}" for campo in curvas],
                   falsas)


def tablas_catalogo(salida, resultados):
    for campo in CAMPOS:
        filas = [(numero + 1, y, x, flujo)
                 for numero, (y, x, flujo) in enumerate(resultados[campo]["compactas"])]
        _guardar_tabla(Path(salida) / f"catalogo_{campo}", ["#", "y", "x", "S [Jy/beam]"],
                       filas, 2)


def figura_catalogo(salida, datos, resultados):
    fig, ejes = plt.subplots(1, 2, figsize=(7.4, 3.8))
    for eje, campo in zip(ejes, CAMPOS):
        resultado = resultados[campo]
        eje.imshow(_para_ver(datos[campo]), cmap="gray")
        eje.contour(resultado["mascara"], levels=[0.5], colors="tab:orange", linewidths=1.0)
        for numero, (y, x, _) in enumerate(resultado["compactas"]):
            eje.plot(x, y, "o", mfc="none", mec="yellow", ms=10, mew=1.0)
            eje.text(x + 6, y - 4, str(numero + 1), color="yellow", fontsize=9,
                     fontweight="bold", bbox={"facecolor": "black", "alpha": 0.6, "pad": 1,
                                              "lw": 0})
        eje.set_title(f"{ETIQUETA[campo]}: {len(resultado['compactas'])} compactas, "
                      f"máscara {int(resultado['mascara'].sum())} px")
        eje.set_xlabel("x [px]")
        eje.set_ylabel("y [px]")
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig_catalogo.png")
    plt.close(fig)


def figura_descriptor(salida, resultados):
    fig, eje = plt.subplots(figsize=(5.0, 3.2))
    filas = []
    for campo, marcador in zip(CAMPOS, "os"):
        resultado = resultados[campo]
        sigma = resultado["sigma"]
        for y, x, pico, cociente, clase in resultado["descriptores"]:
            filas.append((ETIQUETA[campo], y, x, pico / sigma, cociente, clase))
        for clase, color in (("compacta", "tab:blue"), ("ruido", "0.5"),
                             ("extendida", "tab:orange")):
            puntos = np.array([(pico / sigma, cociente)
                               for _, _, pico, cociente, clase_punto in resultado["descriptores"]
                               if clase_punto == clase]).reshape(-1, 2)
            eje.scatter(puntos[:, 0], puntos[:, 1], marker=marcador, c=color, s=18,
                        label=f"{ETIQUETA[campo]}, {clase}")
    for corte in (RAZON_RUIDO, RAZON_EXTENDIDA):
        eje.axhline(corte, color="0.3", ls="--", lw=0.8)
        eje.text(0.02, corte * 1.05, f"corte {corte:g}", fontsize=7,
                 transform=eje.get_yaxis_transform())
    eje.set_yscale("log")
    eje.set_xlabel("pico del residuo [σ]")
    eje.set_ylabel("área a mitad de pico / área del haz")
    eje.legend(fontsize=7)
    eje.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig_descriptor.png")
    plt.close(fig)
    _guardar_tabla(Path(salida) / "tabla_descriptores",
                   ["campo", "y", "x", "pico [σ]", "área / área del haz", "clase"], filas, 2)


def tabla_epocas(salida, datos, resultados):
    con_filtro = estimar_desplazamiento(datos["campo_a"], datos["campo_a_ep2"])
    primera, segunda_epoca = datos["campo_a"], datos["campo_a_ep2"]
    directo = _correlacionar(primera - np.median(primera), segunda_epoca - np.median(segunda_epoca))
    segunda = analizar(datos["campo_a_ep2"], datos["haz"], datos["haz_primario"])
    diferencias = []
    for y1, x1, _ in resultados["campo_a"]["compactas"]:
        fila = _emparejar(segunda["compactas"], y1, x1, 2.0)
        if fila is not None:
            y2, x2, _ = segunda["compactas"][fila]
            diferencias.append((y2 - y1, x2 - x1))
    promedio = np.mean(diferencias, axis=0)
    _guardar_tabla(Path(salida) / "tabla_epocas", ["método", "dy", "dx"],
                   [("correlación con apertura y umbral 3σ", *con_filtro),
                    ("correlación directa", *directo),
                    ("diferencia de catálogos", *promedio)], 2)
    return {"dy": con_filtro[0], "dx": con_filtro[1], "dy_directo": directo[0],
            "dx_directo": directo[1], "dy_catalogos": promedio[0], "dx_catalogos": promedio[1]}


def figura_hough(salida, datos, resultados):
    fig, ejes = plt.subplots(2, 2, figsize=(7.2, 6.2), gridspec_kw={"width_ratios": [1.3, 1]})
    resumen = {}
    for fila_figura, campo in enumerate(CAMPOS):
        recta = resultados[campo]["recta"]
        if recta is None:
            for eje in ejes[fila_figura]:
                eje.set_axis_off()
            continue
        acumulador, rhos, angulos = recta["acumulador"], recta["rhos"], recta["angulos"]
        bin_rho, bin_angulo = np.unravel_index(np.argmax(acumulador), acumulador.shape)
        theta_pico = np.rad2deg(angulos[bin_angulo])
        eje = ejes[fila_figura, 0]
        eje.imshow(np.sqrt(acumulador), aspect="auto", cmap="inferno", origin="lower",
                   extent=(0, 180, rhos[0], rhos[-1]))
        eje.plot(theta_pico, 0.5 * (rhos[bin_rho] + rhos[bin_rho + 1]), "c+", ms=12)
        eje.set_xlabel("θ [grados]")
        eje.set_ylabel("ρ [px] (color: raíz de los votos)")
        eje.set_title(f"{ETIQUETA[campo]}: pico de {acumulador.max()} votos en "
                      f"θ = {theta_pico:.0f}°")
        eje = ejes[fila_figura, 1]
        eje.imshow(recta["angosto"], cmap="gray_r")
        filas, columnas = datos[campo].shape
        theta, rho = recta["theta"], recta["rho"]
        xs = np.array([0.0, columnas - 1])
        eje.plot(xs, (rho - xs * np.cos(theta)) / np.sin(theta), "r-", lw=0.6, alpha=0.7)
        eje.set_xlim(0, columnas - 1)
        eje.set_ylim(filas - 1, 0)
        eje.set_title(f"píxeles angostos; ajuste θ = {_con_coma(np.rad2deg(theta), 1)}°")
        eje.set_xticks([])
        eje.set_yticks([])
        resumen[campo] = {"theta_pico": float(theta_pico), "theta": float(np.rad2deg(theta)),
                          "rho": rho, "votos": int(acumulador.max()),
                          "radio_ee": recta["radio_ee"], "semiancho": recta["semiancho"],
                          "amplitud": recta["amplitud"]}
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig_hough.png")
    plt.close(fig)
    return resumen


def figura_sobel(salida, imagen, resultado):
    y_compacta, x_compacta = (int(np.rint(valor)) for valor in resultado["compactas"][0][:2])
    y_disco, x_disco = (int(np.rint(valor))
                        for valor in np.argwhere(resultado["mascara"]).mean(axis=0))
    medio_lado = 20
    fig, ejes = plt.subplots(2, 2, figsize=(6.0, 5.6))
    for fila_figura, (nombre, y_centro, x_centro) in enumerate(
            (("compacta", y_compacta, x_compacta), ("extendida", y_disco, x_disco))):
        y_ini, x_ini = max(0, y_centro - medio_lado), max(0, x_centro - medio_lado)
        filas_recorte = slice(y_ini, y_centro + medio_lado + 1)
        columnas_recorte = slice(x_ini, x_centro + medio_lado + 1)
        recorte = imagen[filas_recorte, columnas_recorte]
        ejes[fila_figura, 0].imshow(recorte, cmap="gray")
        ejes[fila_figura, 0].set_title(f"{nombre}: recorte en ({y_centro}, {x_centro})",
                                       fontsize=10)
        dibujo = ejes[fila_figura, 1].imshow(sobel(recorte)[0], cmap="viridis")
        ejes[fila_figura, 1].set_title("magnitud de Sobel", fontsize=10)
        fig.colorbar(dibujo, ax=ejes[fila_figura, 1], fraction=0.046).set_label(
            "Jy/beam (≈ 8 × gradiente por px)")
        if nombre == "extendida":
            ejes[fila_figura, 0].contour(resultado["mascara"][filas_recorte, columnas_recorte],
                                         levels=[0.5], colors="tab:orange", linewidths=0.8)
        for eje in ejes[fila_figura]:
            eje.set_xticks([])
            eje.set_yticks([])
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig_sobel.png")
    plt.close(fig)


def validacion(salida, n, semilla_inicial=1000):
    filas = []
    cocientes_reales = []
    for semilla in range(semilla_inicial, semilla_inicial + n):
        par = par_oculto(semilla)
        resultado = analizar(par["imagen"], par["haz"], par["haz_primario"])
        evaluacion = evaluar(resultado["compactas"], resultado["mascara"], par["fuentes"],
                             par["extendida"], 1.0, par["haz_primario"])
        for y, x, _, cociente, clase in resultado["descriptores"]:
            es_fuente = any(np.hypot(y - y_fuente, x - x_fuente) <= 2
                            for y_fuente, x_fuente, _ in par["fuentes"])
            if clase != "extendida" and es_fuente:
                cocientes_reales.append(cociente)
        dy, dx = estimar_desplazamiento(par["imagen"], par["ep2"])
        error = float(np.hypot(dy - par["desplazamiento"][0], dx - par["desplazamiento"][1]))
        if evaluacion["c1"] and evaluacion["c2"] and evaluacion["c3"] and error <= 0.3:
            cumple = "si"
        else:
            cumple = "no"
        filas.append((semilla, 2.3548 * par["sigma_haz"], par["amp_lobulo"],
                      par["sigma_primario"], np.rad2deg(par["theta"]), evaluacion["n_verdad"],
                      evaluacion["encontradas"], evaluacion["sobrantes"],
                      evaluacion["error_max"], evaluacion["iou"], error, cumple))
    _guardar_tabla(Path(salida) / "tabla_validacion",
                   ["semilla", "FWHM haz", "lobulo", "sigma primario", "theta recta", "fuentes",
                    "encontradas", "sobrantes", "error flujo max", "IoU",
                    "error desplazamiento", "cumple"], filas, 2)
    fwhm = [fila[1] for fila in filas]
    exigidas = [fila[5] for fila in filas]
    encontradas = [fila[6] for fila in filas]
    sobrantes = [fila[7] for fila in filas]
    errores_flujo = [fila[8] for fila in filas]
    ious = [fila[9] for fila in filas]
    errores_desplazamiento = [fila[10] for fila in filas]
    return {"n": n,
            "c1": sum(halladas == pedidas for halladas, pedidas in zip(encontradas, exigidas)),
            "c2": sum(sobra == 0 for sobra in sobrantes),
            "c3": sum(iou >= 0.60 for iou in ious),
            "c4": sum(error <= 0.30 for error in errores_desplazamiento),
            "todas": sum(fila[11] == "si" for fila in filas),
            "error_flujo_max": max(errores_flujo), "iou_min": min(ious),
            "desplazamiento_max": max(errores_desplazamiento),
            "desplazamiento_mediana": float(np.median(errores_desplazamiento)),
            "fwhm_min": min(fwhm), "fwhm_max": max(fwhm),
            "cociente_real_max": max(cocientes_reales)}


def votos_en_ruido(fwhm, forma, n=10):
    generador = np.random.default_rng(1)
    elemento = elemento_disco(radio_estructurante(fwhm))
    votos = []
    for _ in range(n):
        sobre_umbral = ruido(forma, 1.0, fwhm / 2.3548, generador) >= 3.0
        angosto = sobre_umbral & ~apertura(sobre_umbral, elemento)
        votos.append(int(hough(angosto)[0].max()))
    return max(votos)


def tabla_parametros(salida, medida_haz, resultados, resumen_validacion):
    fwhm = medida_haz["fwhm"]
    recta_a, recta_b = resultados["campo_a"]["recta"], resultados["campo_b"]["recta"]
    sigma_a, sigma_b = resultados["campo_a"]["sigma"], resultados["campo_b"]["sigma"]
    ancho = 2 * recta_a["semiancho"]
    tam = max(TAM_AJUSTE, 2 * int(np.ceil(medida_haz["radio"])) + 2)
    n_ruido = 10
    votos_ruido = votos_en_ruido(fwhm, resultados["campo_a"]["mascara"].shape, n_ruido)
    por_que_ruido = ("el ruido está correlacionado a la escala del haz y sus manchas son más "
                     "anchas que él; en la validación las fuentes reales dieron a lo más "
                     f"{_con_coma(resumen_validacion['cociente_real_max'])}, así que el corte no "
                     "descarta ninguna, y sin él una mancha de ruido queda como fila de más")
    filas = [
        ("umbral de detección K", f"{K_DETECCION:g}σ",
         ("curva de inyección: el menor de los K probados (4, 5, 6) sin filas sobrantes en los "
          "dos campos, y recupera todas las fuentes de 8σ (sección 4.4)")),
        ("región de σ", "fuera de 3σ, dilatado 1 FWHM, hasta que no cambia",
         ("a 3σ queda fuera solo el 0,3 % de un ruido normal; la dilatación saca los flancos de "
          "las fuentes, que llegan a un FWHM del pico; iterar hasta converger evita fijar vueltas")),
        ("radio del elemento estructurante", f"FWHM/4 = {radio_estructurante(fwhm):g} px",
         (f"cabe en el núcleo de una fuente (FWHM {_con_coma(fwhm)} px) y no en la recta "
          f"(ancho {_con_coma(ancho)} px); se mide en cada haz")),
        ("binarización para la recta", "3σ",
         (f"la recta tiene {_con_coma(recta_a['amplitud'] / sigma_a, 1)}σ en A y "
          f"{_con_coma(recta_b['amplitud'] / sigma_b, 1)}σ en B: queda entera")),
        ("votos mínimos de Hough", f"{VOTOS_MINIMOS}",
         (f"en {n_ruido} imágenes de ruido puro con este haz el pico no pasó de {votos_ruido} "
          f"votos; las rectas de A y B tienen {recta_a['votos']} y {recta_b['votos']}")),
        ("fondo bajo la recta", "promedio a ±3,5 px sobre la normal",
         (f"fuera de la recta (semiancho {_con_coma(recta_a['semiancho'])} px) más 1 px de "
          f"interpolación, y dentro de un FWHM ({_con_coma(fwhm)} px) para que el fondo sea el "
          "mismo")),
        ("borde de la recta", "semiancho ± 0,05 px, superficie cuadrática en 7 × 7",
         ("un error de centésimas en la recta cambia de lado esos píxeles; se comparan con la "
          "superficie ajustada a los vecinos fuera de la recta, que sigue a una fuente debajo")),
        ("corte compacta/extendida", f"área a mitad de pico > {RAZON_EXTENDIDA:g} áreas del haz",
         "descriptor de tamaño (sección 4.5): compactas cerca de 1, disco cerca de 20"),
        ("corte compacta/ruido", f"área a mitad de pico > {RAZON_RUIDO:g} áreas del haz",
         por_que_ruido),
        ("ventana del descriptor", "radio 3 FWHM",
         "si la región a mitad de pico la llena, el objeto es varias veces el haz"),
        ("recorte del ajuste", f"máx(64, 2 · radio del haz + 2) = {tam} px",
         ("contiene el haz con sus lóbulos hasta 10⁻³ del pico "
          f"({_con_coma(medida_haz['radio'], 0)} px de radio)")),
        ("pesos del ajuste", "inverso del espectro del ruido",
         ("el ruido es correlacionado a la escala del haz: sin estos pesos la validación baja a "
          "36 de 40 pares, con errores de flujo de hasta 37 %")),
        ("espectro del ruido", f"teselas de {tam} px con ≥ 90 % en la región de σ",
         "sin fuentes ni recta; con menos de 3 teselas se usa un ajuste sin pesos"),
        ("posición en el ajuste", "grillas de 0,2 y 0,05 px",
         "muy por debajo de la tolerancia de 1 px de la condición 1"),
        ("nivel de la máscara", f"{K_MASCARA:g}σ",
         "es el nivel al que la condición 3 compara la máscara"),
        ("apertura en estimar_desplazamiento", "cruz de 3 × 3 (radio 1)",
         (f"borra lo de menos de 3 px de ancho (la recta, {_con_coma(ancho)} px) y no las "
          "fuentes; es fija porque la función no recibe el haz")),
        ("umbral en estimar_desplazamiento", "3σ",
         "deja fuera el ruido del fondo, que no se correlaciona entre épocas"),
        ("grilla subpíxel", "0,02 px en ±1,5 px",
         "error de discretización de 0,01 px, frente a la tolerancia de 0,30 px"),
        ("inyección", "3 a 10σ; 6 fuentes por imagen, 2 imágenes por nivel",
         "fuentes a ≥ 4 FWHM de las compactas y ≥ 6 FWHM entre sí, para que no se mezclen"),
    ]
    filas.append(("validación", f"{resumen_validacion['n']} pares sintéticos",
                  (f"otro FWHM ({_con_coma(resumen_validacion['fwhm_min'], 1)} a "
                   f"{_con_coma(resumen_validacion['fwhm_max'], 1)} px), otros lóbulos, "
                   "otro haz primario y la recta sobre una fuente")))
    _guardar_tabla(Path(salida) / "tabla_parametros", ["parámetro", "valor", "por qué"], filas)
    return {"votos_ruido": votos_ruido, "n_ruido": n_ruido, "tam": tam}


def generar(datos, salida):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    generador = np.random.default_rng(0)
    haz = np.asarray(datos["haz"], dtype=float)
    primario = np.asarray(datos["haz_primario"], dtype=float)
    medida_haz = medir_haz(haz)
    resumen = {"haz": medida_haz, "primario": {"min": primario.min(), "max": primario.max()},
               "k_deteccion": K_DETECCION, "razon_extendida": RAZON_EXTENDIDA,
               "razon_ruido": RAZON_RUIDO}

    tabla_filtros(salida)
    tabla_desplazar(salida, medida_haz["fwhm"] / 2.3548)

    resultados = {campo: analizar(datos[campo], haz, primario) for campo in CAMPOS}
    for campo in CAMPOS:
        resultado = resultados[campo]
        resumen[campo] = {"sigma": resultado["sigma"], "fondo": resultado["fondo"],
                          "n": len(resultado["compactas"]),
                          "mascara_px": int(resultado["mascara"].sum())}

    campo_a = np.asarray(datos["campo_a"], dtype=float)
    figura_haz(salida, haz, primario, medida_haz)
    figura_histogramas(salida, datos, resultados)
    figura_estiramientos(salida, campo_a, resultados["campo_a"]["compactas"])
    tablas_catalogo(salida, resultados)
    figura_catalogo(salida, datos, resultados)
    figura_descriptor(salida, resultados)
    resumen["epocas"] = tabla_epocas(salida, datos, resultados)
    resumen["recta"] = figura_hough(salida, datos, resultados)
    figura_sobel(salida, campo_a, resultados["campo_a"])

    niveles = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0)
    umbrales_k = (4.0, K_DETECCION, 6.0)
    repeticiones = 2
    curvas = {}
    for campo in CAMPOS:
        resultado = resultados[campo]
        k_otsu = (umbral_otsu(datos[campo]) - resultado["fondo"]) / resultado["sigma"]
        curvas[campo] = curva_inyeccion(datos, campo, resultado, niveles, (*umbrales_k, k_otsu),
                                        repeticiones, generador)
        curvas[campo]["Otsu"] = curvas[campo].pop(k_otsu)
        curvas[campo]["Otsu"]["k"] = float(k_otsu)
    figura_inyeccion(salida, curvas)
    resumen["inyeccion"] = {campo: {str(k): curva for k, curva in curvas[campo].items()}
                            for campo in curvas}

    resumen["validacion"] = validacion(salida, 40)
    resumen["parametros"] = tabla_parametros(salida, medida_haz, resultados,
                                             resumen["validacion"])

    (salida / "resumen.json").write_text(json.dumps(resumen, indent=2, default=_a_json),
                                         encoding="utf-8")


def _a_json(valor):
    if isinstance(valor, np.generic):
        return valor.item()
    else:
        return valor.tolist()
