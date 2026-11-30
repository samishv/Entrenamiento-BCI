# -*- coding: utf-8 -*-
"""
Simulador de ensayos (sin Unicorn ni juego): publica por LSL un EEG sintético de 8 canales
y los marcadores de cada fase. Hace de "juego" para probar bci_mi_online.py.

Estructura de cada ensayo:
  BASE_START -> aproximación (reposo, baseline) -> BASE_END
  MI_START   -> ventana de imaginación (hasta t_mi) -> MI_END      (ensayo MI)
  REST_START -> ventana sin imaginar                -> REST_END    (ensayo reposo, solo calibración)
  FB_START   -> feedback                            -> FB_END -> intervalo entre ensayos

Modo online: el usuario simulado empieza a imaginar en un instante aleatorio de la ventana
(o nunca, con prob. 1 - p_imagina). Si bci_mi_online.py publica éxito antes de t_mi, el
"juego" avanza de inmediato y envía MI_END; si no, envía MI_END al agotarse el tiempo.

Uso:
  1) python simulador_ensayos.py --modo calibracion --n 40 --t_mi 4   (espera Enter)
  2) python bci_mi_online.py streamTEST      (en otra terminal) y presiona Enter en el simulador
  3) Al terminar, pulsa "Entrenar" en el visor. Luego reinicia ambos:
     python simulador_ensayos.py --modo online --n 10 --t_mi 10
"""
import argparse
import time
import random

import numpy as np
from pylsl import StreamInfo, StreamOutlet, StreamInlet, resolve_byprop

FS = 250
N_CH = 8
C3, C4 = 5, 7                     # posiciones en el arreglo de 8 canales (INDICES de la GUI)
rng = np.random.default_rng(0)


class EEGSim:
    def __init__(self, nombre):
        self.out = StreamOutlet(StreamInfo(nombre, 'EEG', N_CH, FS, 'float32', 'sim_eeg_uid'))
        self.k = 0

    def fase(self, dur, erd_desde=None, parar=None):
        """Envía hasta `dur` s de EEG en tiempo real. erd_desde: instante (s, relativo al inicio
        de la fase) desde el que hay ERD en C3/C4 (None = nunca). parar(): callable que, si
        devuelve True, interrumpe la fase. Devuelve los segundos transcurridos."""
        total, enviadas, t0 = int(dur * FS), 0, time.perf_counter()
        while enviadas < total:
            n = min(total, int((time.perf_counter() - t0) * FS)) - enviadas
            if n > 0:
                tt = (self.k + np.arange(n)) / FS
                rel = (enviadas + np.arange(n)) / FS
                erd = np.zeros(n, bool) if erd_desde is None else rel >= erd_desde
                a3 = np.where(erd, 0.3, 1.0)[:, None]
                a4 = np.where(erd, 0.7, 1.0)[:, None]
                x = rng.normal(0, 5, (n, N_CH)) + 100             # ruido + offset DC
                x[:, [C3]] += a3 * (8 * np.sin(2 * np.pi * 10 * tt) + 4 * np.sin(2 * np.pi * 20 * tt))[:, None]
                x[:, [C4]] += a4 * (6 * np.sin(2 * np.pi * 10 * tt) + 3 * np.sin(2 * np.pi * 20 * tt))[:, None]
                self.out.push_chunk(x.astype(np.float32).tolist())
                self.k += n
                enviadas += n
            if parar and parar():
                break
            time.sleep(0.01)
        return enviadas / FS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', default='streamTEST', help='nombre del stream EEG simulado')
    ap.add_argument('--modo', choices=['calibracion', 'online'], default='calibracion')
    ap.add_argument('--n', type=int, default=20, help='número de ensayos')
    ap.add_argument('--t_base', type=float, default=3.0, help='aproximación/baseline (s, >= 1.5)')
    ap.add_argument('--t_mi', type=float, default=4.0,
                    help='duración de la ventana MI/reposo (s); en online es el límite de tiempo (ej. 10)')
    ap.add_argument('--t_fb', type=float, default=1.0)
    ap.add_argument('--iti', type=float, default=2.0)
    ap.add_argument('--p_imagina', type=float, default=0.7, help='(online) prob. de que "imagine"')
    args = ap.parse_args()

    eeg = EEGSim(args.stream)
    mk = StreamOutlet(StreamInfo('Markers', 'Markers', 1, 0, 'string', 'sim_mk_uid'))
    print(f'Streams creados ("{args.stream}" y "Markers"). Inicia bci_mi_online.py y presiona Enter.')
    input()

    pred = None
    if args.modo == 'online':
        r = resolve_byprop('name', 'MI_pred', timeout=3)
        pred = StreamInlet(r[0]) if r else None
        if pred:
            pred.open_stream(timeout=3)
        else:
            print('[SIM] No se encontró MI_pred (¿está corriendo bci_mi_online.py con calib?)')

    tipos = ['MI', 'REST'] * (args.n // 2) if args.modo == 'calibracion' else ['MI'] * args.n
    random.shuffle(tipos)

    for k, tipo in enumerate(tipos, 1):
        mk.push_sample(['BASE_START']); eeg.fase(args.t_base)
        mk.push_sample(['BASE_END'])

        if args.modo == 'calibracion':
            onset = 0.3 if tipo == 'MI' else None         # imagina desde ~0.3 s tras el cue
            print(f'Ensayo {k}/{len(tipos)}: {tipo}')
            mk.push_sample([f'{tipo}_START'])
            eeg.fase(args.t_mi, erd_desde=onset)
            mk.push_sample([f'{tipo}_END'])
        else:
            imagina = random.random() < args.p_imagina
            onset = random.uniform(0.5, 0.6 * args.t_mi) if imagina else None
            print(f'Ensayo {k}/{len(tipos)}: ' +
                  (f'imagina desde {onset:.1f} s' if imagina else 'no imagina'))
            resultado = [None]

            def parar():                                   # "juego": ¿ya hay éxito en MI_pred?
                m, _ = pred.pull_sample(timeout=0.0) if pred else (None, None)
                if m:
                    resultado[0] = m
                return bool(m and m[0] == 1)

            mk.push_sample(['MI_START'])
            dur = eeg.fase(args.t_mi, erd_desde=onset, parar=parar)
            mk.push_sample(['MI_END'])                      # cierra la ventana (éxito o tiempo agotado)
            if resultado[0] is None and pred:               # mensaje de fallo tras MI_END
                def espera():                               # el EEG debe seguir fluyendo mientras tanto
                    m, _ = pred.pull_sample(timeout=0.0)
                    if m:
                        resultado[0] = m
                    return bool(m)
                eeg.fase(2.0, parar=espera)
            m = resultado[0]
            if m and m[0] == 1:
                print(f'   -> AVANZA a los {dur:.1f} s (p={m[1]:.2f})')
            elif m:
                print(f'   -> CAE: tiempo agotado (p={m[1]:.2f})')
            else:
                print('   -> sin predicción')

        mk.push_sample(['FB_START']); eeg.fase(args.t_fb); mk.push_sample(['FB_END'])
        eeg.fase(args.iti)

    print('Fin de la simulación.')


if __name__ == '__main__':
    main()