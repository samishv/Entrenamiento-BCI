import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mne_connectivity import spectral_connectivity_epochs

from Procesamiento_Funciones import (
    recortar_cue_reposo,
    filtro_laplaciano,
    entrenar_instar,
    pantalla_completa,
)

# ───────────────────
# PARÁMETROS GLOBALES
# ───────────────────
EEG_NAMES = ["Fz", "FC3", "FCz", "FC4", "Cz", "C3", "C4"]
EMG_NAMES = ["Flexor Cubital del Carpo", "Extensor Radial Largo del Carpo", "Extensor Cubital del Carpo"]

# Vecinos del Laplaciano para cada electrodo contralateral (igual que el código de ejemplo)
VECINOS_LAPLACIANO = {"C3": ["FC3", "Cz"], "C4": ["FC4", "Cz"]}

# Parámetros por defecto de cada método de PSD: (modo de MNE, duración de epoch [s], traslape)
#   Welch      -> segmentos de 1 s con 50 % de traslape, ventana Hann (mode='fourier' de MNE)
#   Multitaper -> subepochs de 2 s sin traslape
CONFIG_METODO = {
    "Welch":      dict(mode="fourier",    epoch_dur=1.0, epoch_overlap=0.5),
    "Multitaper": dict(mode="multitaper", epoch_dur=2.0, epoch_overlap=0.0),
}

# ───────────────────
# TEMA DE LAS GRÁFICAS  ->  'oscuro' | 'claro'
# ───────────────────
TEMA = "oscuro"

PALETAS = {
    "oscuro": dict(
        COLORES=['#6FC7B7', '#A1DAD1', '#D0EDE8', '#FFFFFF', '#BFEEF6', '#81DCEE', '#41CCE3'],
        BG_FIG='#0a0a0a',
        BG_AX='#0d0d0d',
        COLOR_GRID='#404040',
        COLOR_TICK='#a5a5a5',
        COLOR_LABEL='#d1d1d1',
        COLOR_TITLE='#ffffff',
        COLOR_TEXTO='#ffffff',            # letras de bandas EEG y leyendas
        COLOR_SPINE='#30363d',
        COLOR_LINEA_LEYENDA='#d1d1d1',    # línea de muestra (tipo de línea EEG) en la leyenda
    ),
    "claro": dict(
        COLORES=['#477e75', '#4b7168', '#4d615f', '#515051', '#475e63', '#3d6e74', '#307c8a'],
        BG_FIG='#ffffff',
        BG_AX='#ffffff',
        COLOR_GRID='#bfbfbf',
        COLOR_TICK='#5a5a5a',
        COLOR_LABEL='#2e2e2e',
        COLOR_TITLE='#000000',
        COLOR_TEXTO='#000000',
        COLOR_SPINE='#bfbfbf',
        COLOR_LINEA_LEYENDA='#444444',
    ),
}

if TEMA not in PALETAS:
    raise ValueError(f"TEMA debe ser 'oscuro' o 'claro', no {TEMA!r}")

_P = PALETAS[TEMA]
COLORES             = _P["COLORES"]
BG_FIG              = _P["BG_FIG"]
BG_AX               = _P["BG_AX"]
COLOR_GRID          = _P["COLOR_GRID"]
COLOR_TICK          = _P["COLOR_TICK"]
COLOR_LABEL         = _P["COLOR_LABEL"]
COLOR_TITLE         = _P["COLOR_TITLE"]
COLOR_TEXTO         = _P["COLOR_TEXTO"]
COLOR_SPINE         = _P["COLOR_SPINE"]
COLOR_LINEA_LEYENDA = _P["COLOR_LINEA_LEYENDA"]
PIE_FIGURA = " "

BANDAS = {"θ": (4, 8), "μ": (8, 13), "β": (13, 30), "γ": (30, 45)}
COLORES_BANDAS = ['#9B3461', '#C15579', '#E77692', '#f0B8AB']


# ══════════════════════════════════════════════
# PREPARACIÓN DE SEÑALES
# ══════════════════════════════════════════════

def emg_instar(emg_ensayo, epochs=100, alpha=0.05, bias=50):
    """Combina los 3 canales EMG de un ensayo (muestras, 3) en una sola señal (muestras, 1)."""
    w = entrenar_instar(emg_ensayo[:, 0], emg_ensayo[:, 1], emg_ensayo[:, 2],
                        epochs=epochs, alpha=alpha, bias=bias)
    return w[:, None]


def preparar_senales(eeg_cat, emg_cat, info, usar_instar, usar_laplaciano,
                     electrodo_lateral="C3", instar_kw=None):
    """
    Separa las señales concatenadas en ensayos (con info['lim_*']) y aplica, por ensayo,
    el Instar al EMG y/o el Laplaciano al EEG.

    Retorna: lista de ensayos EMG, lista de ensayos EEG, emg_names, eeg_names.
    Cada ensayo tiene forma (muestras, canales).
    """
    emg_ens = np.split(emg_cat, info["lim_emg"], axis=0)
    eeg_ens = np.split(eeg_cat, info["lim_eeg"], axis=0)
    emg_names, eeg_names = EMG_NAMES, EEG_NAMES

    if usar_instar:
        emg_ens = [emg_instar(t, **(instar_kw or {})) for t in emg_ens]
        emg_names = ["EMG Instar"]

    if usar_laplaciano:
        vecinos = VECINOS_LAPLACIANO[electrodo_lateral]
        eeg_ens = [filtro_laplaciano(t.T, EEG_NAMES, electrodo_lateral, vecinos)[:, None]
                   for t in eeg_ens]
        eeg_names = [electrodo_lateral]

    return emg_ens, eeg_ens, emg_names, eeg_names


def segmentar_ensayos(ensayos, fs, epoch_dur, overlap):
    """
    Corta cada ensayo en epochs de `epoch_dur` s (sin cruzar uniones entre ensayos).
    Retorna (n_epochs, n_muestras_epoch, n_canales).
    """
    L = int(np.ceil(fs * epoch_dur))
    paso = max(1, int(L * (1 - overlap)))
    epochs = [t[s:s + L] for t in ensayos for s in range(0, len(t) - L + 1, paso)]
    return np.stack(epochs, axis=0)


# ══════════════════════════════════════════════
# COHERENCIA (MNE-CONNECTIVITY)
# ══════════════════════════════════════════════

def calcula_coherencia(emg_ep, eeg_ep, fs, mode, fmin=5.0, fmax=45.0, mt_bandwidth=3.0):
    """
    Coherencia (magnitud) entre cada canal EMG y cada canal EEG.

    emg_ep: (n_epochs, n_muestras, n_emg)   eeg_ep: (n_epochs, n_muestras, n_eeg)
    Retorna freqs (n_freqs,) y coherencia (n_freqs, n_emg, n_eeg).
    """
    n_emg, n_eeg = emg_ep.shape[2], eeg_ep.shape[2]
    X = np.concatenate([emg_ep.transpose(0, 2, 1), eeg_ep.transpose(0, 2, 1)], axis=1)

    seed = [e for e in range(n_emg) for _ in range(n_eeg)]
    target = [n_emg + y for _ in range(n_emg) for y in range(n_eeg)]

    kw = dict(mt_bandwidth=mt_bandwidth) if mode == "multitaper" else {}
    con = spectral_connectivity_epochs(
        X, method="coh", indices=(seed, target), sfreq=fs, mode=mode,
        fmin=fmin, fmax=fmax, faverage=False, verbose=False, **kw
    )
    freqs = np.asarray(con.freqs)
    coherencia = np.asarray(con.get_data()).reshape(n_emg, n_eeg, -1).transpose(2, 0, 1)
    return freqs, coherencia


# ══════════════════════════════════════════════
# VISUALIZACIÓN
# ══════════════════════════════════════════════

def estilo_ax(ax):
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=COLOR_TICK, labelsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines['left'].set_color(COLOR_SPINE)
    ax.spines['bottom'].set_color(COLOR_SPINE)


def estilo_leyenda(leg):
    """Aplica el color de texto del tema al título y a las etiquetas de una leyenda."""
    leg.get_title().set_color(COLOR_TEXTO)
    for t in leg.get_texts():
        t.set_color(COLOR_TEXTO)
    return leg


def plot_coherencia(freqs, coherencia, emg_names, eeg_names, fmin=5, fmax=45):
    """Una figura por señal EMG; dentro de cada figura, un espectro por canal EEG."""
    mask = (freqs >= fmin) & (freqs <= fmax)
    n_eeg = len(eeg_names)
    ylimit = np.nanmax(coherencia[mask])
    if not np.isfinite(ylimit) or ylimit <= 0:
        ylimit = 1.0

    figuras = []
    for ei, ename in enumerate(emg_names):
        fig, axes = plt.subplots(n_eeg, 1, figsize=(14, 2.8 * n_eeg), sharex=True, squeeze=False)
        axes = axes.ravel()
        fig.patch.set_facecolor(BG_FIG)

        for row, (yname, ax) in enumerate(zip(eeg_names, axes)):
            color = COLORES[row % len(COLORES)]
            estilo_ax(ax)
            ax.plot(freqs[mask], coherencia[mask, ei, row], color=color, lw=1.5, alpha=0.95)

            for (bname, (f0, f1)), col in zip(BANDAS.items(), COLORES_BANDAS):
                if f0 < fmax:
                    ax.axvspan(f0, min(f1, fmax), alpha=0.15, color=col, zorder=0)
                    if row == 0:
                        ax.text((f0 + min(f1, fmax)) / 2, ylimit * 1.02, bname,
                                color=COLOR_TEXTO, fontsize=20, ha='center', va='bottom')

            ax.set_ylabel(yname, color=color, fontsize=25, rotation=0,
                          labelpad=36, va='center', fontweight='bold')
            ax.set_ylim(0, ylimit * 1.15)
            ax.set_xlim(fmin, fmax)
            ax.grid(True, color=COLOR_GRID, linewidth=0.5, linestyle='--', axis='y')
            ax.tick_params(axis='both', labelsize=20)

            if row < n_eeg - 1:
                ax.tick_params(axis='x', labelbottom=False)
            else:
                ax.set_xlabel('Frecuencia (Hz)', color=COLOR_LABEL, fontsize=25)

        fig.subplots_adjust(left=0.10, right=0.96, top=0.94, bottom=0.1, hspace=0.12)
        try:
            fig.canvas.manager.set_window_title(f'CMC - {ename}')
        except Exception:
            pass
        pantalla_completa(fig)
        figuras.append(fig)
    return figuras


def plot_coherencia_superpuesta(freqs, coherencia, emg_names, eeg_names, fmin=5, fmax=45):
    """
    Todos los espectros (EMG x EEG) en una sola gráfica, con leyenda que indica el músculo.
      - Varios EMG: un color por músculo (y un tipo de línea por canal EEG si hay varios).
      - Un solo EMG (Instar): un color por canal EEG.
    """
    mask = (freqs >= fmin) & (freqs <= fmax)
    n_emg, n_eeg = len(emg_names), len(eeg_names)
    colores = ['#307c8a', '#C15579', '#E0A030', '#6A5ACD', '#477e75', '#8C564B', '#515051']
    estilos = ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 2))]

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG_FIG)
    estilo_ax(ax)
    ylimit = np.nanmax(coherencia[mask])
    if not np.isfinite(ylimit) or ylimit <= 0:
        ylimit = 1.0

    for (bname, (f0, f1)), col in zip(BANDAS.items(), COLORES_BANDAS):
        if f0 < fmax:
            ax.axvspan(f0, min(f1, fmax), alpha=0.15, color=col, zorder=0)
            ax.text((f0 + min(f1, fmax)) / 2, ylimit * 1.02, bname,
                    color=COLOR_TEXTO, fontsize=20, ha='center', va='bottom')

    for ei, en in enumerate(emg_names):
        for yi, yn in enumerate(eeg_names):
            if n_emg == 1:
                color, ls = colores[yi % len(colores)], '-'
            else:
                color, ls = colores[ei % len(colores)], (estilos[yi % len(estilos)] if n_eeg > 1 else '-')
            etiqueta = en if n_eeg == 1 else f"{en} – {yn}"
            ax.plot(freqs[mask], coherencia[mask, ei, yi], color=color, ls=ls,
                    lw=1.6, alpha=0.9, label=etiqueta)

    ax.set_ylim(0, ylimit * 1.15)
    ax.set_xlim(fmin, fmax)
    ax.grid(True, color=COLOR_GRID, linewidth=0.5, linestyle='--', axis='y')
    ax.tick_params(axis='both', labelsize=18)
    ax.set_xlabel('Frecuencia (Hz)', color=COLOR_LABEL, fontsize=22)
    ax.set_ylabel('Coherencia', color=COLOR_LABEL, fontsize=22)

    if n_emg > 1 and n_eeg > 1:
        # Dos leyendas cortas: color = músculo, tipo de línea = canal EEG
        h_emg = [Line2D([0], [0], color=colores[i % len(colores)], lw=3, label=n)
                 for i, n in enumerate(emg_names)]
        h_eeg = [Line2D([0], [0], color=COLOR_LINEA_LEYENDA, lw=1.6, ls=estilos[i % len(estilos)], label=n)
                 for i, n in enumerate(eeg_names)]
        leg1 = estilo_leyenda(ax.legend(handles=h_emg, title='Músculo', loc='upper left',
                         bbox_to_anchor=(1.01, 1.0), fontsize=13, title_fontsize=14, frameon=False))
        ax.add_artist(leg1)
        estilo_leyenda(ax.legend(handles=h_eeg, title='EEG', loc='lower left',
                  bbox_to_anchor=(1.01, 0.0), fontsize=13, title_fontsize=14, frameon=False))
        derecha = 0.68
    else:
        estilo_leyenda(ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=14, frameon=False))
        derecha = 0.72
    fig.subplots_adjust(left=0.07, right=derecha, top=0.92, bottom=0.12)
    try:
        fig.canvas.manager.set_window_title('CMC - espectros superpuestos')
    except Exception:
        pass
    pantalla_completa(fig)
    return fig


# ══════════════════════════════════════════════
# PRINCIPAL
# ══════════════════════════════════════════════

def calcula_cmc(
    ruta_npz,
    metodo_espectro="Multitaper",     # 'Multitaper' | 'Welch'
    usar_instar=True,                 # True: 1 señal EMG (Instar) | False: 3 EMG por separado
    usar_laplaciano=True,             # True: Laplaciano del electrodo lateral | False: 7 canales EEG
    electrodo_lateral="C3",           # 'C3' | 'C4' (contralateral)
    add_start=0.0, add_end=0.0,       # desplazamientos del recorte [s]
    rectificar_emg=False,
    epoch_dur=None, epoch_overlap=None,
    mt_bandwidth=3.0,
    fmin=5.0, fmax=45.0,
    instar_kw=None,
    modo_grafica="separadas",         # 'separadas' | 'superpuestas' | 'ambas' | None
):
    cfg = CONFIG_METODO[metodo_espectro]
    epoch_dur = cfg["epoch_dur"] if epoch_dur is None else epoch_dur
    epoch_overlap = cfg["epoch_overlap"] if epoch_overlap is None else epoch_overlap

    # 1) Filtrado (pasabanda + notch) y recorte cue_start -> reposo_start
    eeg_cat, emg_cat, info = recortar_cue_reposo(
        ruta_npz, add_start=add_start, add_end=add_end,
        banda_eeg=(5.0, 45.0), banda_emg=(20.0, 300.0),
        igualar_fs=True, rectificar_emg=rectificar_emg,
    )
    fs = info["fs_eeg"]

    # 2) Instar / Laplaciano por ensayo y segmentación en epochs
    emg_ens, eeg_ens, emg_names, eeg_names = preparar_senales(
        eeg_cat, emg_cat, info, usar_instar, usar_laplaciano, electrodo_lateral, instar_kw)
    emg_ep = segmentar_ensayos(emg_ens, fs, epoch_dur, epoch_overlap)
    eeg_ep = segmentar_ensayos(eeg_ens, fs, epoch_dur, epoch_overlap)

    # 3) Coherencia
    freqs, coherencia = calcula_coherencia(
        emg_ep, eeg_ep, fs, cfg["mode"], fmin=fmin, fmax=fmax, mt_bandwidth=mt_bandwidth)

    print(f"{metodo_espectro} | {emg_ep.shape[0]} epochs de {epoch_dur:g} s | "
          f"EMG {emg_names} | EEG {eeg_names} | coherencia {coherencia.shape}")
    beta = (freqs >= 13) & (freqs <= 30)
    for ei, en in enumerate(emg_names):
        for yi, yn in enumerate(eeg_names):
            c = coherencia[beta, ei, yi]
            print(f"  {en:>32s} - {yn:<4s}: máx β = {c.max():.3f} a {freqs[beta][c.argmax()]:.1f} Hz")

    if modo_grafica in ('separadas', 'ambas'):
        plot_coherencia(freqs, coherencia, emg_names, eeg_names, fmin=fmin, fmax=fmax)
    if modo_grafica in ('superpuestas', 'ambas'):
        plot_coherencia_superpuesta(freqs, coherencia, emg_names, eeg_names, fmin=fmin, fmax=fmax)

    return dict(freqs=freqs, coherencia=coherencia, emg_names=emg_names, eeg_names=eeg_names,
                n_epochs=emg_ep.shape[0], fs=fs, metodo_espectro=metodo_espectro)


# ══════════════════════════════════════════════
# PUNTO DE ENTRADA
# ══════════════════════════════════════════════
if __name__ == "__main__":
    plt.close('all')
    resultados = calcula_cmc(
        'D0_B1_sync.npz',
        metodo_espectro="Multitaper",   # 'Multitaper' | 'Welch'
        usar_instar=True,
        usar_laplaciano=True,
        electrodo_lateral="C3",
        modo_grafica="superpuestas",    # 'separadas' | 'superpuestas' | 'ambas'
    )
    plt.show()