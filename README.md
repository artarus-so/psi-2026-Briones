# PSI 2-2026 · Laboratorio 2: Del píxel al catálogo

[![CI](https://github.com/artarus-so/psi-2026-Briones/actions/workflows/ci.yml/badge.svg)](https://github.com/artarus-so/psi-2026-Briones/actions/workflows/ci.yml)

Grupo: Alexander Eastman, Juan Campos, Francisco Briones y Nicolás Orellana.
Informe: [informe/lab2.pdf](informe/lab2.pdf).

## Datos

Los FITS no se versionan. Copien los seis archivos del zip de Classroom (`campo_a.fits`,
`campo_a_ep2.fits`, `campo_b.fits`, `campo_b_ep2.fits`, `haz.fits`, `haz_primario.fits`) en
`data/lab2/` o en otra carpeta.

## Ejecución con Docker

```bash
docker compose build
docker compose run --rm tests
docker compose run --rm lab2
```

`tests` corre las pruebas y `lab2` genera las figuras y tablas del informe en `out/lab2/`.

## Ejecución sin Docker

Python 3.11 o superior. En Windows se activa con `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
psi-lab2
```

## Valores que se pueden cambiar

| opción | por defecto | qué cambia |
|---|---|---|
| `--datos` | `data/lab2` | carpeta de los FITS |

Con Docker, la carpeta de los FITS se da con la variable:
`PSI_LAB2_DATOS=/ruta/a/los/fits docker compose run --rm lab2`.

## Interfaz

Imágenes: arreglos 2D `(filas, columnas)`, eje 0 = `y`, eje 1 = `x`, en píxeles. Intensidades en
Jy/beam. Ángulos en radianes. Una entrada inválida lanza `ValueError`.

| módulo | función | entrada | salida |
|---|---|---|---|
| `contraste` | `estiramiento(img, modo, gamma=1.0)` | `img` 2D; `modo` en `{'lineal', 'gamma', 'log', 'ecualizacion'}` | 2D en [0, 1] |
| `filtrado` | `convolucion(img, kernel)` | `img` 2D; `kernel` 2D de lados impares | 2D, forma de `img` |
| `filtrado` | `kernel_gaussiano(sigma, n)` | `sigma` en px; `n` impar | `(n, n)`, suma 1 |
| `filtrado` | `kernel_promedio(n)` | `n` impar | `(n, n)`, suma 1 |
| `filtrado` | `mediana(img, n)` | `img` 2D; `n` impar | 2D, forma de `img` |
| `umbral` | `sigma_mad(img, mascara=None)` | `img`; `mascara` booleana de la misma forma | float, unidades de `img` |
| `umbral` | `umbral_otsu(img)` | `img` | float, unidades de `img` |
| `umbral` | `binarizar(img, umbral)` | `img`; `umbral` float | booleano, forma de `img` |
| `geometria` | `desplazar(img, dy, dx, metodo)` | `img` 2D; `dy`, `dx` en px; `metodo` en `{'vecino', 'bilineal'}` | 2D, forma de `img` |
| `geometria` | `estimar_desplazamiento(referencia, imagen)` | dos 2D de la misma forma | `(dy, dx)` en px |
| `morfologia` | `sobel(img)` | `img` 2D | `(magnitud, angulo)`, ambos con la forma de `img`; `magnitud` en unidades de `img`, `angulo` en radianes en (−π, π] |
| `morfologia` | `elemento_disco(radio)` | `radio` en px | booleano `(2r+1, 2r+1)` |
| `morfologia` | `erosion`, `dilatacion`, `apertura`, `cierre` `(mascara, ee)` | `mascara` 2D booleana; `ee` 2D booleano de lados impares | booleano, forma de `mascara` |
| `hough` | `hough(mascara, n_angulos=180)` | `mascara` 2D booleana | `(acumulador, rhos, angulos)`: `acumulador` enteros `(len(rhos) − 1, n_angulos)`; `rhos` bordes de los bins en px, de −d a d con d la diagonal; `angulos` `(n_angulos,)` en radianes en [0, π) |
| `catalogo` | `inyectar(imagen, haz, haz_primario, y, x, flujo)` | tres 2D; `y`, `x` en px; `flujo` en Jy/beam | copia de `imagen`, 2D |
| `catalogo` | `catalogo(imagen, haz, haz_primario)` | tres 2D | `(compactas, mascara)`: `compactas` float `(N, 3)` con `y`, `x`, `S` [Jy/beam]; `mascara` booleana, forma de `imagen` |
| `datos` | `cargar(directorio)` | carpeta con los seis FITS | diccionario de 2D `float32` |
