"""
Sincroniza el EMG (.emt de FreeEMG) con el .npz producido por recortar_xdf.py.

El EMG no comparte reloj con LSL, así que se alinea por contenido: la envolvente
del EMG se correlaciona con la fuerza del dinamómetro.

  1. Búsqueda global: la fuerza de todo el bloque (de sync_pre_start a
     sync_post_end) se desliza sobre la envolvente EMG completa -> offset.
     Se prueba cada músculo y su promedio, y se queda el que mejor correlaciona.
  2. Refinamiento: se repite la correlación solo en el sync inicial y en el sync
     final (en una ventana pequeña alrededor del offset global).
  3. Con los dos offsets se ajusta  t_sync = a * t_emg + b  (offset + deriva
     entre relojes). Si un sync no correlaciona bien, se usa solo el offset global.
  4. Se recorta el EMG a la misma ventana que el resto y se guarda en un nuevo
     .npz (todo lo anterior + emg, t_emg, ...), con t = 0 en el inicio del bloque.
"""
import os
import sys

import numpy as np
from scipy import signal

# ─── Parámetros editables ────────────────────────────────────────────────────
ARCHIVO_NPZ = r"Protocolo CMC\Signals\SV1\D0_B1_recortado.npz"
ARCHIVO_EMT = r"Protocolo CMC\Signals\SV1\D0_B1.emt"
FS_EMG = 1000
COLUMNAS_EMG = None
NOMBRES_EMG = ["EMG1", "EMG2", "EMG3"]
CANAL_ALINEACION = None
ARCHIVO_SALIDA = None

FC = 100.0          # Hz, rejilla común para correlacionar
LP_ENV_HZ = 6.0     # suavizado de las envolventes (EMG y fuerza)
HP_EMG_HZ = 20.0    # pasa-altos del EMG antes de rectificar


# ─── Lectura del .emt (BTS ASCII) ────────────────────────────────────────────
def leer_emt(ruta, fs=None, columnas=None):
    """Formato BTS ASCII: cabecera (Frequency, Tracks, Frames...), una línea
    'Frame  Time ...' con los nombres de columna y luego los datos
    (columnas: Frame, Time, pista 1, pista 2, ...)."""
    with open(ruta, 'r', errors='replace') as f:
        lines = f.readlines()

    fs_cab, inicio = None, None
    for i, line in enumerate(lines):
        if 'Frequency' in line:
            fs_cab = float(line.split(':')[1].replace('Hz', '').strip())
        if line.strip().startswith('Frame\t') or line.strip().startswith('Frame '):
            for j in range(i + 1, len(lines)):
                txt = lines[j].strip()
                if txt == '' or txt.startswith('Start'):
                    continue
                try:
                    float(txt.split()[0])
                    inicio = j
                    break
                except ValueError:
                    continue
            break
    if inicio is None:
        sys.exit("[ERROR] No encuentro el inicio de los datos en el .emt.")
    fs = fs or fs_cab
    if fs is None:
        sys.exit("[ERROR] No encuentro 'Frequency' en la cabecera. Configura FS_EMG.")

    data = np.loadtxt(ruta, skiprows=inicio)
    datos = data[:, columnas] if columnas is not None else data[:, 2:]
    if datos.shape[1] != 3:
        sys.exit(f"[ERROR] Esperaba 3 pistas de EMG y encontré {datos.shape[1]}. "
                 "Configura COLUMNAS_EMG con las posiciones desde 0, "
                 "contando Frame y Time).")
    print(f"[INFO] .emt: fs = {fs:g} Hz, {datos.shape[0]} muestras "
          f"({datos.shape[0] / fs:.1f} s), {datos.shape[1]} músculos")
    return datos, fs


# ─── Señales ─────────────────────────────────────────────────────────────────
def envolvente_emg(x, fs):
    if fs > 4 * HP_EMG_HZ:
        x = signal.sosfiltfilt(signal.butter(4, HP_EMG_HZ, 'hp', fs=fs, output='sos'), x)
    x = np.abs(x - np.mean(x))
    return signal.sosfiltfilt(signal.butter(4, LP_ENV_HZ, 'lp', fs=fs, output='sos'), x)


def a_rejilla(x, t, t_ini, t_fin):
    """Remuestrea x(t) a la rejilla FC entre t_ini y t_fin."""
    tg = np.arange(t_ini, t_fin, 1.0 / FC)
    return tg, np.interp(tg, t, x)


def z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def ncc(sig, tpl):
    """Correlación cruzada normalizada (modo 'valid'); índice k = inicio de tpl en sig."""
    n = len(tpl)
    tpl = tpl - tpl.mean()
    c = signal.correlate(sig, tpl, mode='valid', method='fft')
    cs = np.concatenate([[0], np.cumsum(sig)])
    cs2 = np.concatenate([[0], np.cumsum(sig ** 2)])
    var = (cs2[n:] - cs2[:-n]) - (cs[n:] - cs[:-n]) ** 2 / n
    return c / (np.sqrt((tpl ** 2).sum()) * np.sqrt(np.maximum(var, 1e-12)))


def pico(r, excluir_s=2.0):
    """Índice (sub-muestra), valor del máximo y valor del mejor pico lejano."""
    k = int(np.argmax(r))
    kf = float(k)
    if 0 < k < len(r) - 1:                                  # interpolación parabólica
        a, b, c = r[k - 1], r[k], r[k + 1]
        den = a - 2 * b + c
        if den != 0:
            kf = k + 0.5 * (a - c) / den
    lejos = np.ones(len(r), bool)
    lejos[max(0, k - int(excluir_s * FC)):k + int(excluir_s * FC) + 1] = False
    segundo = float(r[lejos].max()) if lejos.any() else float('nan')
    return kf, float(r[k]), segundo


# ─── Sincronización ──────────────────────────────────────────────────────────
def marca(d, nombre):
    t = d['mk_t'][d['mk_label'] == nombre]
    if t.size == 0:
        sys.exit(f"[ERROR] Falta el marcador '{nombre}' en el .npz (¿se omitieron los sync?).")
    return float(t[0])


def sincronizar(d, emg, fs_emg, canal=None):
    t_frz, frz = d['t_force'], d['force']
    pre0, pre1 = marca(d, 'sync_pre_start'), marca(d, 'sync_pre_end')
    post0, post1 = marca(d, 'sync_post_start'), marca(d, 'sync_post_end')

    # Fuerza suavizada, en rejilla común
    tg, f = a_rejilla(frz, t_frz, t_frz[0], t_frz[-1])
    f = z(signal.sosfiltfilt(signal.butter(4, LP_ENV_HZ, 'lp', fs=FC, output='sos'), f))

    def tramo(t0, t1):
        return f[(tg >= t0) & (tg < t1)]

    # Envolventes EMG en rejilla común (el tiempo EMG parte de 0)
    t_emg = np.arange(emg.shape[0]) / fs_emg
    envs = []
    for j in range(emg.shape[1]):
        _, e = a_rejilla(envolvente_emg(emg[:, j], fs_emg), t_emg, 0.0, t_emg[-1])
        envs.append(z(e))
    envs.append(z(np.mean(envs, axis=0)))
    nombres = [f'EMG{j + 1}' for j in range(emg.shape[1])] + ['promedio']

    # 1) Búsqueda global con todo el bloque como plantilla
    tpl = tramo(pre0, post1)
    if len(tpl) >= len(envs[0]):
        sys.exit("[ERROR] El EMG es más corto que el bloque: no se puede alinear.")
    cand = []
    for nom, e in zip(nombres, envs):
        k, v, v2 = pico(ncc(e, tpl))
        cand.append((v, k, v2, nom))
        print(f"       global {nom:9s}: r = {v:.2f} (siguiente pico lejano {v2:.2f})")
    if canal is not None:
        v, k, v2, nom = cand[nombres.index(canal)]
    else:
        v, k, v2, nom = max(cand)
    j = nombres.index(nom)
    e = envs[j]
    off_global = pre0 - k / FC               # t_sync = t_emg + off
    print(f"[INFO] Canal usado para alinear: {nom}  (r global = {v:.2f})")
    if v < 0.5 or v2 > 0.85 * v:
        print("[AVISO] El alineamiento global es poco claro; revisa el resultado.")

    # 2) Refinamiento en cada sync
    def refinar(t0, t1, busq=3.0):
        tp = tramo(t0, t1)
        ini = max(0.0, t0 - off_global - busq)
        fin = min(len(e) / FC, t1 - off_global + busq)
        seg = e[int(ini * FC):int(fin * FC)]
        r = ncc(seg, tp)
        kf, v, _ = pico(r)
        t_emg_ini = ini + kf / FC
        return t0 - t_emg_ini, t_emg_ini, v          # offset, inicio en tiempo EMG, r

    off_a, te_a, r_a = refinar(pre0, pre1)
    off_b, te_b, r_b = refinar(post0, post1)
    print(f"[INFO] Sync inicial: offset {off_a:.3f} s (r = {r_a:.2f})")
    print(f"[INFO] Sync final  : offset {off_b:.3f} s (r = {r_b:.2f})")

    # 3) Mapeo t_sync = a * t_emg + b
    if r_a >= 0.5 and r_b >= 0.5 and te_b > te_a:
        a = (post0 - pre0) / (te_b - te_a)
        b = pre0 - a * te_a
        print(f"[INFO] Deriva entre relojes: {(a - 1) * 1e6:.1f} ppm "
              f"(corrección aplicada; {abs(a - 1) * (post0 - pre0) * 1000:.1f} ms acumulados)")
    else:
        a, b = 1.0, off_global
        print("[AVISO] Algún sync no correlaciona bien: solo se aplica el offset global.")
    return a, b, dict(canal=nom, r_global=v, r_pre=r_a, r_post=r_b, off_pre=off_a, off_post=off_b)


def main():
    d = dict(np.load(ARCHIVO_NPZ))
    emg, fs = leer_emt(ARCHIVO_EMT, FS_EMG, COLUMNAS_EMG)
    A, B, info = sincronizar(d, emg, fs, CANAL_ALINEACION)

    t_sync = A * (np.arange(emg.shape[0]) / fs) + B
    lo, hi = d['ventana_lsl'] - float(d['t0_lsl'])
    m = (t_sync >= lo) & (t_sync <= hi)
    if t_sync[0] > lo or t_sync[-1] < hi:
        print("[AVISO] El EMG no cubre toda la ventana de recorte.")

    d['emg'] = emg[m]
    d['t_emg'] = t_sync[m]
    d['emg_names'] = np.array(NOMBRES_EMG or ['EMG1', 'EMG2', 'EMG3'])
    d['fs_emg'] = fs * (1.0 / A)             # fs efectiva en la base de tiempo común
    d['emg_sync'] = np.array([A, B])         # t_sync = A * t_emg + B
    d['emg_sync_r'] = np.array([info['r_global'], info['r_pre'], info['r_post']])

    salida = ARCHIVO_SALIDA or os.path.splitext(ARCHIVO_NPZ)[0].replace('_recortado', '') + '_sync.npz'
    np.savez(salida, **d)
    print(f"[OK] {salida}  (EMG: {d['emg'].shape}, de {d['t_emg'][0]:.1f} a {d['t_emg'][-1]:.1f} s)")


if __name__ == '__main__':
    main()