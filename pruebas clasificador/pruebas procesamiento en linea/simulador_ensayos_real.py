# -*- coding: utf-8 -*-
"""
Simulador de ensayos a partir de una grabación real (.xdf): reproduce por LSL, en tiempo real,
el EEG y los marcadores de una sesión grabada con el Unicorn. Hace de "juego" y de Unicorn para
probar bci_mi_online_integrated.py sin hardware.

Qué publica:
  - Stream EEG: mismo nombre (--stream), tipo, número de canales (17 en el Unicorn) y frecuencia
    que el stream grabado, con las muestras originales sin modificar (sin filtrar ni escalar).
  - Stream 'Markers' (tipo 'Markers'): los marcadores originales de la grabación, en su posición
    exacta respecto a las muestras, y además los marcadores que espera el decodificador:
        cue_MI          -> también 'MI_START'  (+ --mi_offset s)
        reposo_start    -> antes, 'MI_END' (solo si el ensayo anterior era MI)
    Los ensayos cue_ME (ejecución motora) se publican tal cual y el decodificador los ignora.

Como la sesión ya está grabada, el "juego" no puede adelantarse: la reproducción sigue en tiempo
real aunque el decodificador publique éxito. El simulador escucha 'MI_pred' y muestra, por ensayo
MI, si hubo éxito, p(MI) y cuántos segundos después de MI_START ocurrió; al final, un resumen.

Uso:
  1) python simulador_ensayos.py --xdf D3_B2.xdf          (espera Enter)
  2) python bci_mi_online_integrated.py streamTEST --marcadores Markers --modelo <paquete>.joblib
     (en otra terminal) y presiona Enter en el simulador.
  Para una prueba corta:  --inicio 0 --duracion 60

Requiere: numpy, pylsl, pyxdf
"""
import argparse
import time

import numpy as np
import pyxdf
from pylsl import StreamInfo, StreamOutlet, StreamInlet, resolve_byprop, local_clock

PASO_REPRODUCCION = 0.01          # s entre envíos (se envían en bloque las muestras que "tocan")


def cargar_xdf(ruta):
    """Devuelve (X, info_eeg, marcas): X (n, n_ch) float32, marcas [(idx_muestra, nombre)].
    idx_muestra = primera muestra EEG con timestamp >= al del marcador (relojes ya sincronizados
    por pyxdf)."""
    streams, _ = pyxdf.load_xdf(ruta)
    eeg = next((s for s in streams
                if s['info']['channel_format'][0] != 'string' and float(s['info']['nominal_srate'][0]) > 0), None)
    mk = next((s for s in streams if s['info']['channel_format'][0] == 'string'), None)
    if eeg is None:
        raise ValueError('El .xdf no contiene un stream de EEG numérico')
    X = np.asarray(eeg['time_series'], dtype=np.float32)
    ts = np.asarray(eeg['time_stamps'])
    info = dict(nombre=eeg['info']['name'][0], tipo=eeg['info']['type'][0],
                fs=float(eeg['info']['nominal_srate'][0]), n_ch=X.shape[1])
    marcas = []
    if mk is not None:
        for t, m in zip(mk['time_stamps'], mk['time_series']):
            marcas.append((int(np.searchsorted(ts, t)), str(m[0]).strip()))
    else:
        print('[SIM] El .xdf no tiene stream de marcadores')
    return X, info, marcas


def agregar_marcadores_mi(marcas, fs, mi_offset):
    """Añade MI_START (en cue_MI, + mi_offset s) y MI_END (en el reposo_start que sigue a un cue_MI).
    Devuelve la lista ordenada por posición de muestra."""
    extra, esperando_fin = [], False
    for idx, nombre in sorted(marcas, key=lambda m: m[0]):
        if nombre == 'cue_MI':
            extra.append((idx + int(round(mi_offset * fs)), 1, 'MI_START'))
            esperando_fin = True
        elif nombre.startswith('cue_'):
            esperando_fin = False
        elif nombre == 'reposo_start' and esperando_fin:
            extra.append((idx, -1, 'MI_END'))      # prioridad -1: MI_END va antes que reposo_start
            esperando_fin = False
    todas = [(idx, 0, n) for idx, n in marcas] + extra
    return [(idx, n) for idx, _, n in sorted(todas, key=lambda m: (m[0], m[1]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xdf', default=r"C:\Users\lrl13\OneDrive - Instituto Politecnico Nacional\TT1\Entrenamiento-BCI\Protocolo ERD_ERS\Signals\SK1\D3_B2.xdf", 
                    help='grabación .xdf (EEG + marcadores)')
    ap.add_argument('--stream', default=None, help='nombre del stream EEG (por defecto el de la grabación)')
    ap.add_argument('--inicio', type=float, default=0.0, help='segundo de la grabación desde el que reproducir')
    ap.add_argument('--duracion', type=float, default=None, help='segundos a reproducir (por defecto, hasta el final)')
    ap.add_argument('--mi_offset', type=float, default=0.0,
                    help='retardo (s) de MI_START respecto a cue_MI (el MI_END siempre cae en reposo_start)')
    args = ap.parse_args()

    X, info, marcas = cargar_xdf(args.xdf)
    fs = info['fs']
    marcas = agregar_marcadores_mi(marcas, fs, args.mi_offset)

    # Recorte opcional; los marcadores se reubican respecto al nuevo inicio
    i0 = int(round(args.inicio * fs))
    i1 = len(X) if args.duracion is None else min(len(X), i0 + int(round(args.duracion * fs)))
    X = X[i0:i1]
    marcas = [(idx - i0, n) for idx, n in marcas if 0 <= idx - i0 <= len(X)]
    n_mi = sum(1 for _, n in marcas if n == 'MI_START')

    nombre = args.stream or info['nombre']
    eeg = StreamOutlet(StreamInfo(nombre, info['tipo'], info['n_ch'], fs, 'float32', 'sim_eeg_uid'))
    mk = StreamOutlet(StreamInfo('Markers', 'Markers', 1, 0, 'string', 'sim_mk_uid'))
    print(f'Grabación: {len(X)/fs:.1f} s, {info["n_ch"]} canales, {n_mi} ensayos MI con ventana.')
    print(f'Streams creados ("{nombre}" y "Markers"). Inicia bci_mi_online_integrated.py y presiona Enter.')
    input()

    pred = None
    r = resolve_byprop('name', 'MI_pred', timeout=3)
    if r:
        pred = StreamInlet(r[0])
        pred.open_stream(timeout=3)
    else:
        print('[SIM] No se encontró MI_pred (¿está corriendo bci_mi_online_integrated.py?)')

    resultados = []                    # (ensayo, clase, p, latencia_s)
    estado = dict(ensayo=0, t_inicio=None)

    def revisar_predicciones():
        while pred:
            m, _ = pred.pull_sample(timeout=0.0)
            if not m:
                break
            lat = local_clock() - estado['t_inicio'] if estado['t_inicio'] is not None else float('nan')
            resultados.append((estado['ensayo'], int(m[0]), float(m[1]), lat))
            if m[0] == 1:
                print(f'   -> ensayo {estado["ensayo"]}: ÉXITO a los {lat:.1f} s de MI_START (p={m[1]:.2f})')
            else:
                print(f'   -> ensayo {estado["ensayo"]}: FALLO, ventana agotada (p={m[1]:.2f})')

    def publicar_marcador(idx, nombre_m, t_ref):
        mk.push_sample([nombre_m], t_ref + idx / fs)
        if nombre_m == 'MI_START':
            estado['ensayo'] += 1
            estado['t_inicio'] = local_clock()
            print(f'Ensayo MI {estado["ensayo"]}/{n_mi}  (t = {(idx + i0) / fs:.1f} s de la grabación)')
        elif nombre_m == 'cue_ME':
            print('Ensayo ME (ejecución motora): sin decodificación')

    # ── Reproducción en tiempo real: timestamps = t_ref + idx/fs (muestras y marcadores alineados) ──
    t_ref = local_clock()
    enviadas, k = 0, 0
    while enviadas < len(X) or k < len(marcas):
        objetivo = min(len(X), int((local_clock() - t_ref) * fs))
        while True:
            limite = min(objetivo, marcas[k][0]) if k < len(marcas) else objetivo
            if limite > enviadas:
                eeg.push_chunk(X[enviadas:limite].tolist(), t_ref + (limite - 1) / fs)
                enviadas = limite
            if k < len(marcas) and marcas[k][0] <= enviadas:
                publicar_marcador(marcas[k][0], marcas[k][1], t_ref)
                k += 1
                continue
            break
        revisar_predicciones()
        time.sleep(PASO_REPRODUCCION)

    t_fin = time.perf_counter() + 2.0           # margen para el último mensaje de fallo
    while time.perf_counter() < t_fin:
        revisar_predicciones()
        time.sleep(PASO_REPRODUCCION)

    ok = [r for r in resultados if r[1] == 1]
    print(f'\nFin de la simulación. Ensayos MI con ventana: {n_mi} | éxitos: {len(ok)}'
          f' | fallos: {len(resultados) - len(ok)}')
    if ok:
        print(f'Latencia media del éxito: {np.mean([r[3] for r in ok]):.1f} s tras MI_START')


if __name__ == '__main__':
    main()