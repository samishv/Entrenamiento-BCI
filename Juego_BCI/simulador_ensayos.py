# -*- coding: utf-8 -*-
"""
Simulador del Unicorn Hybrid Black: reproduce por LSL, en tiempo real, solo el EEG de una
grabación real (.xdf). No publica marcadores ni escucha resultados: de eso se encarga el juego.

Qué publica:
  - Stream EEG con el mismo nombre (--stream), tipo, número de canales (17 en el Unicorn) y
    frecuencia que el stream grabado, con las muestras originales sin filtrar ni escalar.

Uso (el stream debe existir ANTES de abrir el juego, porque el decodificador lo busca al arrancar):
  1) python simulador_ensayos.py --xdf D3_B2.xdf     (crea el stream y espera Enter)
  2) Abre el juego (lanza bci_mi_online_integrated.py por su cuenta).
  3) Cuando el decodificador esté listo y vayas a jugar, presiona Enter en el simulador.
  Opciones: --inicio / --duracion para reproducir un tramo, --repetir para reiniciar la grabación
  al terminar (hay un salto en la señal al reiniciar).

Requiere: numpy, pylsl, pyxdf
"""
import argparse
import time

import numpy as np
import pyxdf
from pylsl import StreamInfo, StreamOutlet, local_clock

PASO_REPRODUCCION = 0.01          # s entre envíos (se envían en bloque las muestras que "tocan")


def cargar_eeg(ruta):
    """Devuelve (X, info): X (n, n_ch) float32 con el EEG del .xdf."""
    streams, _ = pyxdf.load_xdf(ruta)
    eeg = next((s for s in streams
                if s['info']['channel_format'][0] != 'string' and float(s['info']['nominal_srate'][0]) > 0), None)
    if eeg is None:
        raise ValueError('El .xdf no contiene un stream de EEG numérico')
    X = np.asarray(eeg['time_series'], dtype=np.float32)
    info = dict(nombre=eeg['info']['name'][0], tipo=eeg['info']['type'][0],
                fs=float(eeg['info']['nominal_srate'][0]), n_ch=X.shape[1])
    return X, info


def main():
    ap = argparse.ArgumentParser()
    # ap.add_argument('--xdf', default=r"C:\Users\lipsp\Documents\GitHub\Entrenamiento-BCI\Protocolo ERD_ERS\Signals\SV3\D2_B2.xdf", help='grabación .xdf con el EEG')
    ap.add_argument('--xdf', default=r"D:\luiso\Documentos\Luis\UPIITA\TT\Entrenamiento-BCI\Protocolo ERD_ERS\Signals\SV3\D2_B2.xdf", help='grabación .xdf con el EEG')
    ap.add_argument('--stream', default=None, help='nombre del stream EEG (por defecto el de la grabación)')
    ap.add_argument('--inicio', type=float, default=0.0, help='segundo de la grabación desde el que reproducir')
    ap.add_argument('--duracion', type=float, default=None, help='segundos a reproducir (por defecto, hasta el final)')
    ap.add_argument('--repetir', action='store_true', help='reiniciar la reproducción al llegar al final')
    args = ap.parse_args()

    X, info = cargar_eeg(args.xdf)
    fs = info['fs']
    i0 = int(round(args.inicio * fs))
    i1 = len(X) if args.duracion is None else min(len(X), i0 + int(round(args.duracion * fs)))
    X = X[i0:i1]
    if len(X) == 0:
        raise ValueError('El tramo seleccionado no contiene muestras')

    nombre = args.stream or info['nombre']
    eeg = StreamOutlet(StreamInfo(nombre, info['tipo'], info['n_ch'], fs, 'float32', 'sim_eeg_uid'))
    print(f'Grabación: tramo de {len(X)/fs:.1f} s, {info["n_ch"]} canales.')
    print(f'Stream "{nombre}" creado. Abre el juego y, cuando el decodificador esté listo, presiona Enter.')
    input()

    # Reproducción en tiempo real; timestamp de la muestra k = t_ref + k/fs (k acumulado si se repite)
    t_ref = local_clock()
    enviadas = 0                                   # muestras enviadas en total
    print('Reproduciendo EEG... (Ctrl+C para detener)')
    try:
        while args.repetir or enviadas < len(X):
            total = int((local_clock() - t_ref) * fs)
            if not args.repetir:
                total = min(total, len(X))
            while enviadas < total:
                pos = enviadas % len(X)
                n = min(total - enviadas, len(X) - pos)          # no cruzar el final de la grabación
                enviadas += n
                eeg.push_chunk(X[pos:pos + n].tolist(), t_ref + (enviadas - 1) / fs)
            time.sleep(PASO_REPRODUCCION)
    except KeyboardInterrupt:
        pass
    print('Fin de la simulación.')


if __name__ == '__main__':
    main()
