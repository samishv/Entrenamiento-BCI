"""
Sincroniza y recorta el .xdf grabado con LabRecorder.

Entrada : .xdf con el EEG, 'Dinamometro' y 'CMC_Markers'.
Salida  : .npz con, en una base de tiempo común (segundos, t = 0 en el primer
          marcador de inicio del bloque):
            eeg, t_eeg, ch_names, fs_eeg      (solo los canales pedidos)
            force, t_force, fs_force
            mk_t, mk_label                    (marcadores dentro de la ventana)
            t0_lsl                            (t = 0 expresado en tiempo LSL/XDF)
            ventana_lsl, margen_s

Sincronización: pyxdf aplica los offsets de reloj que registra LabRecorder y
corrige el jitter de los timestamps (dejitter) de los streams con tasa nominal.
Todos los streams quedan así en la misma base de tiempo LSL.

Ventana de recorte (+/- margen): desde el primer marcador de inicio
(sync_pre_instr / sync_pre_start / block_start) hasta el último marcador de fin
(block_end / sync_post_end / block_abort).
"""
import os
import sys

import numpy as np
import pyxdf

CANALES = ['Fz', 'FC3', 'FCz', 'FC4', 'Cz', 'C3', 'C4']
NOMBRE_FUERZA = 'Dinamometro'
NOMBRE_MARCAS = 'CMC_Markers'
MARCAS_INICIO = ('sync_pre_instr', 'sync_pre_start', 'block_start')
MARCAS_FIN = ('block_end', 'sync_post_end', 'block_abort')

# ─── Parámetros editables ────────────────────────────────────────────────────
ARCHIVO_XDF = r"Protocolo CMC\Signals\SV3\D0_B2.xdf"
EEG_STREAM = r"streamTEST"
INDICES = [0, 1, 2, 3, 4, 5, 7]
MARGEN = 5.0
MARCADORES_INICIO = MARCAS_INICIO
MARCADORES_FIN = MARCAS_FIN
ARCHIVO_SALIDA = None


# ─── Utilidades sobre streams de pyxdf ───────────────────────────────────────
def _nombre(s):
    return s['info']['name'][0]


def _tipo(s):
    return s['info']['type'][0]


def _listar(streams):
    return '\n'.join(f"  - '{_nombre(s)}' (tipo {_tipo(s)})" for s in streams)


def elegir(streams, nombre=None, tipo=None):
    """Devuelve el único stream con ese nombre (o, si no hay nombre, ese tipo)."""
    if nombre:
        c = [s for s in streams if _nombre(s) == nombre]
    else:
        c = [s for s in streams if _tipo(s).lower() == tipo.lower()]
    if len(c) != 1:
        buscado = f"nombre '{nombre}'" if nombre else f"tipo '{tipo}'"
        sys.exit(f"[ERROR] Se esperaba 1 stream con {buscado} y hay {len(c)}.\n"
                 f"Streams en el archivo:\n{_listar(streams)}")
    return c[0]


def etiquetas(s):
    """Etiquetas de canal del stream, o None si no están en el header."""
    try:
        return [c['label'][0] for c in s['info']['desc'][0]['channels'][0]['channel']]
    except (TypeError, KeyError, IndexError):
        return None


def indices_canales(s, pedidos, indices=None):
    if indices is not None:
        return list(indices), [f'ch{i}' for i in indices]
    labels = etiquetas(s)
    if labels is None:
        sys.exit("[ERROR] El stream EEG no trae etiquetas de canal. "
                 "Configura INDICES con las posiciones de canal (p. ej. [0, 1, 2, 3, 4, 5, 6]).")
    bajo = [l.lower() for l in labels]
    faltan = [c for c in pedidos if c.lower() not in bajo]
    if faltan:
        sys.exit(f"[ERROR] Canales no encontrados: {faltan}\nDisponibles: {labels}")
    return [bajo.index(c.lower()) for c in pedidos], list(pedidos)


def fs_efectiva(s):
    f = float(s['info'].get('effective_srate', 0) or 0)
    return f if f > 0 else float(s['info']['nominal_srate'][0])


# ─── Recorte ─────────────────────────────────────────────────────────────────
def recortar(streams, eeg_stream=None, canales=CANALES, indices=None,
             margen=5.0, inicio=MARCAS_INICIO, fin=MARCAS_FIN):
    s_eeg = elegir(streams, nombre=eeg_stream, tipo='EEG')
    s_frz = elegir(streams, nombre=NOMBRE_FUERZA)
    s_mk = elegir(streams, nombre=NOMBRE_MARCAS)

    mk_t = np.asarray(s_mk['time_stamps'], dtype=float)
    mk_l = np.array([str(m[0]) for m in s_mk['time_series']])

    es_ini = np.isin(mk_l, inicio)
    es_fin = np.isin(mk_l, fin)
    if not es_ini.any() or not es_fin.any():
        sys.exit(f"[ERROR] No encuentro marcadores de inicio {tuple(inicio)} "
                 f"y/o de fin {tuple(fin)}.\nMarcadores presentes: {sorted(set(mk_l))}")
    if 'block_abort' in mk_l:
        print("[AVISO] La grabación contiene 'block_abort': el bloque se abortó.")

    t0 = mk_t[es_ini].min()
    t1 = mk_t[es_fin].max()
    lo, hi = t0 - margen, t1 + margen

    idx, nombres = indices_canales(s_eeg, canales, indices)
    t_eeg = np.asarray(s_eeg['time_stamps'], dtype=float)
    m_eeg = (t_eeg >= lo) & (t_eeg <= hi)
    eeg = np.asarray(s_eeg['time_series'])[m_eeg][:, idx]

    t_frz = np.asarray(s_frz['time_stamps'], dtype=float)
    m_frz = (t_frz >= lo) & (t_frz <= hi)
    force = np.asarray(s_frz['time_series'], dtype=float)[m_frz][:, 0]

    m_mk = (mk_t >= lo) & (mk_t <= hi)

    for nom, ts in (('EEG', t_eeg), ('Dinamometro', t_frz)):
        if ts.size == 0 or ts[0] > lo or ts[-1] < hi:
            print(f"[AVISO] El stream {nom} no cubre toda la ventana de recorte.")

    return dict(
        eeg=eeg, t_eeg=t_eeg[m_eeg] - t0, ch_names=np.array(nombres),
        fs_eeg=fs_efectiva(s_eeg),
        force=force, t_force=t_frz[m_frz] - t0, fs_force=fs_efectiva(s_frz),
        mk_t=mk_t[m_mk] - t0, mk_label=mk_l[m_mk],
        t0_lsl=t0, ventana_lsl=np.array([lo, hi]), margen_s=margen,
    )


def main():
    streams, _ = pyxdf.load_xdf(ARCHIVO_XDF, synchronize_clocks=True,
                                dejitter_timestamps=True)
    out = recortar(streams, EEG_STREAM, CANALES, INDICES,
                   MARGEN, MARCADORES_INICIO, MARCADORES_FIN)

    salida = ARCHIVO_SALIDA or os.path.splitext(ARCHIVO_XDF)[0] + '_recortado.npz'
    np.savez(salida, **out)

    dur = out['t_eeg'][-1] - out['t_eeg'][0] if out['t_eeg'].size else 0.0
    print(f"[OK] {salida}")
    print(f"     EEG: {out['eeg'].shape} @ {out['fs_eeg']:.2f} Hz, canales {list(out['ch_names'])}")
    print(f"     Fuerza: {out['force'].shape} @ {out['fs_force']:.2f} Hz")
    print(f"     Marcadores: {len(out['mk_label'])}, duración {dur:.1f} s (t = 0 en el inicio del bloque)")


if __name__ == '__main__':
    main()