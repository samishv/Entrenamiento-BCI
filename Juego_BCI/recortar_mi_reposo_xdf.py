#!/usr/bin/env python3
"""Recorte EEG XDF por lotes: procesa todos los .xdf de una carpeta (un participante),
guarda los segmentos en DJ/RE y DJ/MI incluyendo el bloque (B01, B02...) en el nombre.
Instalar: pip install pyxdf numpy matplotlib scikit-learn
"""
import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np

SUJETO = 'SV3'
RUTA_BASE = r"C:\Users\lrl13\OneDrive - Instituto Politecnico Nacional\TT1\Entrenamiento-BCI\Protocolo ERD_ERS\Signals"+"\\"
DIRECCION_SALIDA = RUTA_BASE + SUJETO
# Carpeta con los .xdf del participante (todos los bloques)
CARPETA_XDF = RUTA_BASE + "GAME RAPPINGU" + "\\" + SUJETO


def event_name(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        value = value[0]
    if isinstance(value, bytes):
        value = value.decode('utf-8', errors='replace')
    try:
        obj = json.loads(str(value))
        if isinstance(obj, dict):
            value = obj.get('event', obj.get('marker', value))
    except (ValueError, TypeError):
        pass
    return str(value).strip().upper()


def select(streams, name, typ):
    candidates = [s for s in streams if (str(s['info']['name'][0]).lower() == name.lower() if name else str(s['info']['type'][0]).lower() == typ.lower())]
    if not candidates:
        raise ValueError(f'No se encontró stream {name or typ}. Disponibles: '+', '.join(f"{s['info']['name'][0]} ({s['info']['type'][0]})" for s in streams))
    # Si hay duplicados (p. ej. dos instancias del mismo outlet), se elige el que tenga más muestras
    best = max(candidates, key=lambda s: len(s['time_stamps']))
    if len(candidates) > 1:
        conteos = ', '.join(str(len(s['time_stamps'])) for s in candidates)
        print(f"Aviso: {len(candidates)} streams coinciden con {name or typ} (muestras: {conteos}); se usa el de {len(best['time_stamps'])} muestras")
    return best


def intervals(markers, starts, ends):
    opened = None
    output = []
    for t, ev in markers:
        if ev in starts:
            opened = t
        elif ev in ends and opened is not None:
            if t > opened:
                output.append((opened, t))
            opened = None
    return output


def nombre_bloque(path):
    """Extrae sesión y bloque: DJ1_B01.xdf -> 'DJ1_B01' (también DJ_B01 -> 'DJ_B01')."""
    m = re.search(r'(?:[A-Za-z]+\d*_)?B\d+', path.stem, re.IGNORECASE)
    return m.group(0).upper() if m else path.stem


def clave_bloque(path):
    """Orden numérico: primero por sesión (DJ1, DJ2...), luego por bloque (B2 antes que B10)."""
    s = re.search(r'[A-Za-z]+(\d+)_B', path.stem)
    b = re.search(r'_B(\d+)', path.stem, re.IGNORECASE)
    return (int(s.group(1)) if s else 0,
            int(b.group(1)) if b else 10**9,
            path.name)


def procesar_archivo(xdf_path, bloque, args, out):
    """Recorta un .xdf y devuelve la lista de registros para el CSV."""
    import pyxdf
    import matplotlib.pyplot as plt

    streams, _ = pyxdf.load_xdf(str(xdf_path), synchronize_clocks=True, dejitter_timestamps=True)
    eeg = select(streams, args.eeg_name, 'EEG')
    mk = select(streams, args.markers_name, 'Markers')
    signal = np.asarray(eeg['time_series'], dtype=float)
    ts = np.asarray(eeg['time_stamps'], dtype=float)
    if signal.ndim != 2 or not 0 <= args.canal < signal.shape[1]:
        raise ValueError(f'Canal inválido. EEG tiene {signal.shape[1]} canales.')
    markers = sorted((float(t), event_name(v)) for t, v in zip(mk['time_stamps'], mk['time_series']))
    refs = [t for t, ev in markers if ev == args.evento_referencia.upper()]
    if not refs:
        raise ValueError(f'No hay eventos {args.evento_referencia} en los marcadores.')

    SUBCARPETAS = {'MI': 'MI', 'REPOSO': 'RE'}   # etiqueta del segmento -> carpeta
    records = []

    def save(trial, label, ref, a, b):
        mask = (ts >= a) & (ts < b)
        if not np.any(mask):
            print(f'  Aviso: {bloque} ensayo {trial} {label} sin muestras; omitido')
            return
        if a < ts[0] or b > ts[-1]:
            print(f'  Aviso: {bloque} ensayo {trial} {label} incompleto en los bordes del registro')
        sub = out / SUBCARPETAS.get(label, label)
        sub.mkdir(exist_ok=True)
        filename = f'{bloque}_trial_{trial:03d}_{label}.npy'
        np.save(sub / filename, signal[mask])
        # Opcional: vector de tiempo relativo al marcador
        # np.save(sub / f'{bloque}_trial_{trial:03d}_{label}_t.npy', ts[mask] - ref)
        records.append([bloque, trial, label, ref, a-ref, b-ref, int(mask.sum()), f'{sub.name}/{filename}'])

    if args.modo == 'intervalos':
        mi = intervals(markers, {'CHALLENGE_START','MI_START'}, {'CHALLENGE_END','MI_END'})
        rest = intervals(markers, {'REST_START','REPOSO_START'}, {'REST_END','REPOSO_END'})
        if not mi:
            raise ValueError('No hay pares CHALLENGE_START/CHALLENGE_END completos')
        for i,(a,b) in enumerate(mi,1):
            save(i,'MI',a,a,b)
        for i,(a,b) in enumerate(rest,1):
            save(i,'REPOSO',a,a,b)
    elif args.modo == 'fijo':
        for i,t in enumerate(refs,1):
            save(i,'COMPLETO',t,t-args.pre,t+args.post)
    else:
        for i,t in enumerate(refs,1):
            save(i,'ATENCION',t,t-args.pre,t-args.pre_interno)
            save(i,'MI',t,t+args.post_interno,t+args.post)

    # Gráfica con datos reales: los primeros ensayos del bloque en un mismo eje temporal.
    selected = refs[:args.trials_grafica]
    fig, ax = plt.subplots(figsize=(13,4.8))
    if args.modo == 'intervalos':
        plotted = [x for x in intervals(markers,{'CHALLENGE_START','MI_START'},{'CHALLENGE_END','MI_END'})][:len(selected)]
        left = min(a for a,b in plotted)-args.margen_grafica if plotted else selected[0]-args.pre-args.margen_grafica
        right = max(b for a,b in plotted)+args.margen_grafica if plotted else selected[-1]+args.post+args.margen_grafica
    else:
        left = selected[0]-args.pre-args.margen_grafica
        right = selected[-1]+args.post+args.margen_grafica
    mask=(ts>=left)&(ts<=right)
    ax.plot(ts[mask]-selected[0],signal[mask,args.canal],lw=.7,color='#303b4a',label=f'EEG canal {args.canal}')
    for i,t in enumerate(selected,1):
        ax.axvline(t-selected[0],color='#d62828',ls='--',lw=1.5,label='CHALLENGE_START' if i==1 else None)
        if args.modo == 'doble':
            spans=[(t-args.pre,t-args.pre_interno,'Atención','#66a3ff'),(t+args.post_interno,t+args.post,'MI','#f4a261')]
        elif args.modo == 'fijo':
            spans=[(t-args.pre,t+args.post,'Ventana fija','#66a3ff')]
        else:
            pair=next(((a,b) for a,b in intervals(markers,{'CHALLENGE_START','MI_START'},{'CHALLENGE_END','MI_END'}) if abs(a-t)<1e-6),None)
            spans=[(*pair,'MI','#f4a261')] if pair else []
        for a,b,label,color in spans:
            ax.axvspan(a-selected[0],b-selected[0],color=color,alpha=.25,label=label if i==1 else None)
            ax.axvline(a-selected[0],color=color,lw=.9)
            ax.axvline(b-selected[0],color=color,lw=.9)
        ax.text(t-selected[0],1.01,f'Trial {i}',transform=ax.get_xaxis_transform(),ha='center',fontsize=9)
    ax.set(xlabel='Tiempo respecto al primer CHALLENGE_START (s)',ylabel='Amplitud EEG (unidades del stream)',title=f'EEG real, marcadores y segmentos extraídos ({bloque})')
    ax.legend(loc='best'); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(out/f'ejemplo_trials_{bloque}.png',dpi=180)
    plt.close(fig)
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('xdf', nargs='?', default=CARPETA_XDF, help='Carpeta con los .xdf del participante (o un solo archivo .xdf)')
    ap.add_argument('--patron', default='*.xdf', help='Patrón de archivos a procesar dentro de la carpeta (p. ej. "DJ_B*.xdf")')
    ap.add_argument('--modo', choices=['intervalos','fijo','doble'], default='doble')
    ap.add_argument('--eeg-name', default='streamTEST')
    ap.add_argument('--markers-name', default=None)
    ap.add_argument('--evento-referencia', default='CHALLENGE_START')
    ap.add_argument('--pre', type=float, default=3., help='Extremo exterior anterior (segundos antes)')
    ap.add_argument('--pre-interno', type=float, default=1., help='Extremo interior anterior (segundos antes)')
    ap.add_argument('--post-interno', type=float, default=0.5, help='Extremo interior posterior (segundos después)')
    ap.add_argument('--post', type=float, default=2.5, help='Extremo exterior posterior (segundos después)')
    ap.add_argument('--canal', type=int, default=0, help='Índice del canal EEG, empezando en cero')
    ap.add_argument('--trials-grafica', type=int, default=5)
    ap.add_argument('--margen-grafica', type=float, default=0.5)
    ap.add_argument('--salida', default=DIRECCION_SALIDA, help='Directorio donde se creará la carpeta DJ')
    ap.add_argument('--carpeta', default='DJ', help='Nombre de la carpeta que contendrá RE y MI')
    args = ap.parse_args()
    if args.modo in ('fijo','doble') and (args.pre < 0 or args.post < 0):
        ap.error('--pre y --post deben ser no negativos')
    if args.modo == 'doble' and not (0 <= args.pre_interno < args.pre and 0 <= args.post_interno < args.post):
        ap.error('Se requiere 0 <= pre-interno < pre y 0 <= post-interno < post')
    if args.trials_grafica < 1 or args.margen_grafica < 0:
        ap.error('trials-grafica >= 1 y margen-grafica >= 0')
    try:
        import pyxdf  # noqa: F401
        import matplotlib.pyplot  # noqa: F401
    except ImportError as exc:
        raise SystemExit('Instala: pip install pyxdf numpy matplotlib scikit-learn') from exc

    ruta = Path(args.xdf)
    if ruta.is_dir():
        archivos = sorted(ruta.glob(args.patron), key=clave_bloque)
    elif ruta.is_file():
        archivos = [ruta]
    else:
        ap.error(f'No existe la ruta: {ruta}')
    if not archivos:
        ap.error(f'No se encontraron archivos "{args.patron}" en {ruta}')

    out = Path(args.salida) / args.carpeta
    out.mkdir(parents=True, exist_ok=True)

    print(f'{len(archivos)} archivos a procesar en {ruta}')
    todos, fallos, usados = [], [], set()
    for k, path in enumerate(archivos, 1):
        bloque = nombre_bloque(path)
        if bloque in usados:   # evita sobrescribir si dos archivos comparten bloque
            bloque = path.stem.upper()
            print(f'Aviso: bloque repetido; se usa "{bloque}" para {path.name}')
        usados.add(bloque)
        print(f'[{k}/{len(archivos)}] {path.name} -> {bloque}')
        try:
            registros = procesar_archivo(path, bloque, args, out)
        except Exception as exc:   # un archivo defectuoso no detiene el resto
            print(f'  ERROR en {path.name}: {exc}')
            fallos.append(path.name)
            continue
        print(f'  {len(registros)} segmentos guardados')
        todos.extend(registros)

    with (out/'segmentos.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['bloque','trial','segmento','marcador_lsl','inicio_relativo_s','fin_relativo_s','muestras','archivo'])
        w.writerows(todos)

    print(f'\nTotal: {len(todos)} segmentos de {len(archivos)-len(fallos)} archivos en {out.resolve()}')
    if fallos:
        print('Archivos con error:', ', '.join(fallos))
    print('Nota: los segmentos son etiquetas temporales; no constituyen predicciones del clasificador.')

if __name__ == '__main__':
    main()