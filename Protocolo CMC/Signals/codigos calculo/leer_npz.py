import numpy as np
import matplotlib.pyplot as plt


def recortar_cue_reposo(ruta_npz, marcador_ini='cue_start', marcador_fin='reposo_start',add_start=0, add_end=0):
    """
    Recorta EEG y EMG entre cada 'cue_start' y el 'reposo_start' siguiente y
    concatena todos los fragmentos (uno tras otro).

    Devuelve
    --------
    eeg_cat : (n_muestras_eeg, 7)   fragmentos EEG concatenados
    emg_cat : (n_muestras_emg, 3)   fragmentos EMG concatenados
    info    : dict con t_eeg_cat / t_emg_cat (timestamps originales), t_eeg_cont /
              t_emg_cont (eje de tiempo continuo desde 0), fs, nombres de canales,
              límites de cada fragmento (para marcar uniones) y ensayos (n y tiempos).
    """
    d = np.load(ruta_npz, allow_pickle=True)
    eeg, t_eeg, fs_eeg = d['eeg'], d['t_eeg'], float(d['fs_eeg'])
    emg, t_emg, fs_emg = d['emg'], d['t_emg'], float(d['fs_emg'])
    mk_t, mk_label = d['mk_t'], d['mk_label'].astype(str)

    # Parear cada cue_start con el primer reposo_start posterior
    t_ini_all = mk_t[mk_label == marcador_ini]
    t_fin_all = mk_t[mk_label == marcador_fin]
    
    emg = emg_a_tiempo_eeg(emg, t_emg, t_eeg, fs_emg, fs_eeg)
    t_emg, fs_emg = t_eeg, fs_eeg
    pares = []
    for ti in t_ini_all:
        tf = t_fin_all[t_fin_all > ti]
        if tf.size:                       # ignora un cue sin reposo posterior (ensayo truncado)
            pares.append((ti, tf[0]))
    if not pares:
        raise ValueError("No se encontraron pares cue_start -> reposo_start")
   
    pares = [(ti + add_start, tf + add_end) for ti, tf in pares]
    pares = [(a, b) for a, b in pares if b > a]   # descarta ventanas inválidas
   
    def _recortar(sig, t):
        segs, tsegs, limites, n = [], [], [], 0
        for ti, tf in pares:
            m = (t >= ti) & (t < tf)      # [cue_start, reposo_start)
            segs.append(sig[m]); tsegs.append(t[m])
            n += m.sum(); limites.append(n)
        return np.concatenate(segs), np.concatenate(tsegs), np.array(limites[:-1])

    eeg_cat, t_eeg_cat, lim_eeg = _recortar(eeg, t_eeg)
    emg_cat, t_emg_cat, lim_emg = _recortar(emg, t_emg)

    info = dict(
        fs_eeg=fs_eeg, fs_emg=fs_emg,
        ch_names=d['ch_names'].astype(str), emg_names=d['emg_names'].astype(str),
        t_eeg_cat=t_eeg_cat, t_emg_cat=t_emg_cat,
        t_eeg_cont=np.arange(len(eeg_cat)) / fs_eeg,   # eje continuo
        t_emg_cont=np.arange(len(emg_cat)) / fs_emg,
        lim_eeg=lim_eeg, lim_emg=lim_emg,              # índices donde se unen fragmentos
        pares=np.array(pares), n_ensayos=len(pares),
    )
    return eeg_cat, emg_cat, info


def graficar_concatenado(eeg_cat, emg_cat, info, sep_eeg=None, sep_emg=None):
    """Grafica EEG y EMG concatenados; líneas rojas = unión entre ensayos."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9))
    for ax, sig, t, lim, nombres, sep, tit in [
        (ax1, eeg_cat, info['t_eeg_cont'], info['lim_eeg'], info['ch_names'], sep_eeg, 'EEG'),
        (ax2, emg_cat, info['t_emg_cont'], info['lim_emg'], info['emg_names'], sep_emg, 'EMG'),
    ]:
        x = sig - np.median(sig, axis=0)               # quita offset para visualizar
        if sep is None:
            sep = 3 * np.nanstd(x, axis=0).max()
        for i in range(x.shape[1]):
            ax.plot(t, x[:, i] + i * sep, lw=0.6, label=nombres[i])
        ax.set_yticks(np.arange(x.shape[1]) * sep); ax.set_yticklabels(nombres)
        for l in lim:
            ax.axvline(t[l], color='r', ls='--', lw=0.8)
        ax.set_title(f'{tit} concatenado (cue_start → reposo_start), {info["n_ensayos"]} ensayos')
        ax.set_xlabel('Tiempo concatenado [s]')
    plt.tight_layout()
    return fig

from scipy.signal import butter, sosfiltfilt

def emg_a_tiempo_eeg(emg, t_emg, t_eeg, fs_emg, fs_eeg, rectificar=True):
    """Lleva el EMG al eje temporal del EEG (misma fs y mismas muestras)."""
    x = np.abs(emg) if rectificar else emg                 # rectificar (si aplica)
    sos = butter(4, 0.4 * fs_eeg, btype='low', fs=fs_emg, output='sos')
    x = sosfiltfilt(sos, x, axis=0)                        # antialias antes de remuestrear
    return np.column_stack([np.interp(t_eeg, t_emg, x[:, i]) for i in range(x.shape[1])])

if __name__ == '__main__':
    eeg_cat, emg_cat, info = recortar_cue_reposo('D0_B1_sync.npz')
    print(eeg_cat.shape, emg_cat.shape, info['n_ensayos'])
    graficar_concatenado(eeg_cat, emg_cat, info)
    plt.show()