import argparse

from psi_lab.lab2.datos import cargar
from psi_lab.lab2.reporte import generar


def main(argumentos=None):
    lector = argparse.ArgumentParser(prog="psi-lab2")
    lector.add_argument("--datos", default="data/lab2")
    opciones = lector.parse_args(argumentos)
    generar(cargar(opciones.datos), "out/lab2")


if __name__ == "__main__":
    main()
