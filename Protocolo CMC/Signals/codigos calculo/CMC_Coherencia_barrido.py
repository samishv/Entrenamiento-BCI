import numpy as np
import itertools
from pathlib import Path
import pandas as pd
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
EMG_NAMES = ["Flexor Cubital del Carpo", "Extensor Cubital del Carpo", "Extensor Radial Largo del Carpo"]

# Vecinos del Laplaciano para cada electrodo contralateral (igual que el código de ejemplo)
VECINOS_LAPLACIANO = {"C3": ["FC3", "Cz"], "C4": ["FC4", "Cz"]}

# Parámetros por defecto de cada método de PSD: (modo de MNE, duración de epoch [s], traslape)
#   Welch      -> segmentos de 1 s con 50 % de traslape, ventana Hann (mode='fourier' de MNE)
#   Multitaper -> subepochs de 2 s sin traslape
CONFIG_METODO = {
    "Welch":      dict(mode="fourier",    epoch_dur=1.0, epoch_overlap=0.5),
    "Multitaper": dict(mode="multitaper", epoch_dur=2.0, epoch_overlap=0.0),
}

BANDAS = {"θ": (4, 8), "μ": (8, 13), "β": (13, 30), "γ": (30, 45)}
COLORES_BANDAS = ['#9B3461', '#C15579', '#E77692', '#f0B8AB']

COLORES = ['#477e75', '#4b7168', '#4d615f', '#515051', '#475e63', '#3d6e74', '#307c8a']
BG_FIG, BG_AX = '#ffffff', '#ffffff'
COLOR_GRID, COLOR_TICK, COLOR_LABEL = '#bfbfbf', '#5a5a5a', '#2e2e2e'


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
    if epoch_dur <= 0:
        raise ValueError("epoch_dur debe ser mayor que 0.")
    if not 0 <= overlap < 1:
        raise ValueError("epoch_overlap debe estar en el intervalo [0, 1).")
    epochs = [t[s:s + L] for t in ensayos for s in range(0, len(t) - L + 1, paso)]
    if not epochs:
        raise ValueError(
            f"No se pudieron generar subepochs de {epoch_dur:g} s; "
            "revise add_start, add_end y la duración de los ensayos."
        )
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
# MÉTRICAS Y LÍMITE DE CONFIANZA
# ══════════════════════════════════════════════
def limite_confianza_teorico(n_epochs, alpha=0.05):
    """Límite de confianza de coherencia: 1 - alpha**(1/(L-1)).

    L se aproxima con el número de subepochs. Con solapamiento alto, los
    subepochs no son totalmente independientes; por eso el valor debe
    interpretarse como una aproximación y validarse con permutaciones.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha debe estar entre 0 y 1.")
    if n_epochs < 2:
        return np.nan
    return float(1.0 - alpha ** (1.0 / (n_epochs - 1)))


def metricas_banda(freqs, espectro, f0, f1, limite_confianza=np.nan):
    """Pico, frecuencia y AUC total/significativa dentro de una banda."""
    mask = (freqs >= f0) & (freqs <= f1)
    if not np.any(mask):
        return dict(pico=np.nan, frecuencia_pico_hz=np.nan,
                    auc=np.nan, auc_sobre_cl=np.nan, pico_sobre_cl=np.nan)
    f = freqs[mask]
    c = espectro[mask]
    valid = np.isfinite(f) & np.isfinite(c)
    f, c = f[valid], c[valid]
    if c.size == 0:
        return dict(pico=np.nan, frecuencia_pico_hz=np.nan,
                    auc=np.nan, auc_sobre_cl=np.nan, pico_sobre_cl=np.nan)
    i = int(np.argmax(c))
    cl = limite_confianza if np.isfinite(limite_confianza) else 0.0
    return dict(
        pico=float(c[i]),
        frecuencia_pico_hz=float(f[i]),
        auc=float(np.trapezoid(c, f)),
        auc_sobre_cl=float(np.trapezoid(np.maximum(c - cl, 0.0), f)),
        pico_sobre_cl=float(c[i] - cl) if np.isfinite(limite_confianza) else np.nan,
    )

# ══════════════════════════════════════════════
# VISUALIZACIÓN
# ══════════════════════════════════════════════

def estilo_ax(ax):
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=COLOR_TICK, labelsize=7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines['left'].set_color('#30363d')
    ax.spines['bottom'].set_color('#30363d')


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
                                color='k', fontsize=20, ha='center', va='bottom')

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
                    color='k', fontsize=20, ha='center', va='bottom')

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
        h_eeg = [Line2D([0], [0], color='#444444', lw=1.6, ls=estilos[i % len(estilos)], label=n)
                 for i, n in enumerate(eeg_names)]
        leg1 = ax.legend(handles=h_emg, title='Músculo', loc='upper left',
                         bbox_to_anchor=(1.01, 1.0), fontsize=13, title_fontsize=14, frameon=False)
        ax.add_artist(leg1)
        ax.legend(handles=h_eeg, title='EEG', loc='lower left',
                  bbox_to_anchor=(1.01, 0.0), fontsize=13, title_fontsize=14, frameon=False)
        derecha = 0.68
    else:
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=14, frameon=False)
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
    calcular_limite_confianza=True, alpha=0.05,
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
    limite_confianza = (limite_confianza_teorico(emg_ep.shape[0], alpha)
                         if calcular_limite_confianza else np.nan)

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
                n_epochs=emg_ep.shape[0], fs=fs, metodo_espectro=metodo_espectro,
                limite_confianza=limite_confianza, alpha=alpha,
                add_start=add_start, add_end=add_end,
                epoch_dur=epoch_dur, epoch_overlap=epoch_overlap)


# ══════════════════════════════════════════════
# BARRIDO DE PARÁMETROS
# ══════════════════════════════════════════════
def barrido_parametros_cmc(
    ruta_npz,
    add_start_values=(0.0, 0.5, 1.0, 1.5, 2.0),
    epoch_dur_values=(0.5, 1.0, 1.5, 2.0),
    epoch_overlap_values=(0.0, 0.25, 0.5, 0.75),
    metodo_espectro="Multitaper",
    electrodo_lateral="C3",
    add_end=0.0,
    rectificar_emg=False,
    mt_bandwidth=3.0,
    alpha=0.05,
    carpeta_salida="resultados_cmc",
    guardar_excel=True,
):
    """Ejecuta el barrido y entrega métricas μ/β por músculo.

    Multitaper y C3 son valores predeterminados, pero pueden cambiarse a
    metodo_espectro='Welch' y electrodo_lateral='C4' sin modificar la función.
    """
    if metodo_espectro not in CONFIG_METODO:
        raise ValueError(f"Método no válido: {metodo_espectro}. Use {list(CONFIG_METODO)}")
    if electrodo_lateral not in VECINOS_LAPLACIANO:
        raise ValueError("electrodo_lateral debe ser 'C3' o 'C4'.")

    filas, errores = [], []
    combinaciones = list(itertools.product(
        add_start_values, epoch_dur_values, epoch_overlap_values))

    for numero, (add_start, epoch_dur, overlap) in enumerate(combinaciones, 1):
        print(f"[{numero}/{len(combinaciones)}] add_start={add_start}, "
              f"epoch_dur={epoch_dur}, overlap={overlap}")
        try:
            res = calcula_cmc(
                ruta_npz,
                metodo_espectro=metodo_espectro,
                usar_instar=False,
                usar_laplaciano=True,
                electrodo_lateral=electrodo_lateral,
                add_start=float(add_start),
                add_end=add_end,
                rectificar_emg=rectificar_emg,
                epoch_dur=float(epoch_dur),
                epoch_overlap=float(overlap),
                mt_bandwidth=mt_bandwidth,
                calcular_limite_confianza=True,
                alpha=alpha,
                modo_grafica=None,
            )
            for mi, musculo in enumerate(res["emg_names"]):
                for ei, canal_eeg in enumerate(res["eeg_names"]):
                    base = dict(
                        musculo=musculo, canal_eeg=canal_eeg,
                        metodo=metodo_espectro,
                        add_start_s=float(add_start), add_end_s=float(add_end),
                        epoch_dur_s=float(epoch_dur), overlap=float(overlap),
                        n_epochs=int(res["n_epochs"]), alpha=float(alpha),
                        limite_confianza=float(res["limite_confianza"]),
                    )
                    espectro = res["coherencia"][:, mi, ei]
                    for etiqueta, (f0, f1) in {"mu": (8, 13), "beta": (13, 30)}.items():
                        m = metricas_banda(res["freqs"], espectro, f0, f1,
                                           res["limite_confianza"])
                        base.update({f"{k}_{etiqueta}": v for k, v in m.items()})
                    filas.append(base)
        except Exception as exc:
            errores.append(dict(
                add_start_s=add_start, epoch_dur_s=epoch_dur,
                overlap=overlap, error=f"{type(exc).__name__}: {exc}"))
            print(f"  Combinación omitida: {errores[-1]['error']}")

    if not filas:
        detalle = errores[0]["error"] if errores else "sin detalle"
        raise RuntimeError(f"Ninguna combinación produjo resultados. Primer error: {detalle}")

    df = pd.DataFrame(filas)
    rankings = []
    for banda in ("mu", "beta"):
        orden = [f"pico_sobre_cl_{banda}", f"auc_sobre_cl_{banda}", "n_epochs"]
        r = (df.sort_values(orden, ascending=[False, False, False])
               .groupby("musculo", as_index=False, group_keys=False).head(5).copy())
        r.insert(1, "banda_ranking", banda)
        r.insert(2, "puesto", r.groupby("musculo").cumcount() + 1)
        rankings.append(r)
    ranking = pd.concat(rankings, ignore_index=True)

    # Top 5 de combinaciones únicas. Se ponderan por igual pico y AUC
    # significativos en mu y beta, y se promedian los resultados de músculos.
    metricas_score = ["pico_sobre_cl_mu", "auc_sobre_cl_mu",
                      "pico_sobre_cl_beta", "auc_sobre_cl_beta"]
    df_score = df.copy()
    for columna in metricas_score:
        df_score[f"percentil_{columna}"] = df_score[columna].rank(pct=True)
    df_score["score_fila"] = df_score[[f"percentil_{c}" for c in metricas_score]].mean(axis=1)
    claves = ["metodo", "canal_eeg", "add_start_s", "add_end_s",
              "epoch_dur_s", "overlap"]
    top5_combinaciones = (df_score.groupby(claves, as_index=False)
                          .agg(score_global=("score_fila", "mean"),
                               n_epochs=("n_epochs", "min"),
                               pico_mu_promedio=("pico_mu", "mean"),
                               auc_mu_sobre_cl_promedio=("auc_sobre_cl_mu", "mean"),
                               pico_beta_promedio=("pico_beta", "mean"),
                               auc_beta_sobre_cl_promedio=("auc_sobre_cl_beta", "mean"),
                               limite_confianza=("limite_confianza", "mean"))
                          .sort_values(["score_global", "n_epochs"], ascending=[False, False])
                          .head(5).reset_index(drop=True))
    top5_combinaciones.insert(0, "puesto", np.arange(1, len(top5_combinaciones) + 1))
    df_errores = pd.DataFrame(errores)

    salida = Path(carpeta_salida)
    salida.mkdir(parents=True, exist_ok=True)
    sufijo = f"{metodo_espectro}_{electrodo_lateral}"
    csv_completo = salida / f"barrido_cmc_{sufijo}.csv"
    csv_ranking = salida / f"ranking_cmc_{sufijo}.csv"
    csv_top5 = salida / f"top5_combinaciones_{sufijo}.csv"
    df.to_csv(csv_completo, index=False, encoding="utf-8-sig")
    ranking.to_csv(csv_ranking, index=False, encoding="utf-8-sig")
    top5_combinaciones.to_csv(csv_top5, index=False, encoding="utf-8-sig")
    if not df_errores.empty:
        df_errores.to_csv(salida / f"errores_cmc_{sufijo}.csv", index=False, encoding="utf-8-sig")

    archivo_excel = None
    if guardar_excel:
        archivo_excel = salida / f"resultados_cmc_{sufijo}.xlsx"
        with pd.ExcelWriter(archivo_excel, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Barrido completo", index=False)
            top5_combinaciones.to_excel(writer, sheet_name="Top 5 combinaciones", index=False)
            ranking.to_excel(writer, sheet_name="Top 5 por musculo", index=False)
            if not df_errores.empty:
                df_errores.to_excel(writer, sheet_name="Combinaciones invalidas", index=False)

    print(f"Barrido terminado: {len(combinaciones)} combinaciones, "
          f"{len(df)} filas válidas y {len(df_errores)} combinaciones inválidas.")
    print(f"CSV completo: {csv_completo}")
    print(f"Ranking por músculo: {csv_ranking}")
    print(f"Top 5 combinaciones: {csv_top5}")

    # Recalcula y grafica la mejor combinación global para todos los músculos.
    mejor = top5_combinaciones.iloc[0]
    mejor_res = calcula_cmc(
        ruta_npz, metodo_espectro=metodo_espectro, usar_instar=False,
        usar_laplaciano=True, electrodo_lateral=electrodo_lateral,
        add_start=float(mejor["add_start_s"]), add_end=float(mejor["add_end_s"]),
        rectificar_emg=rectificar_emg, epoch_dur=float(mejor["epoch_dur_s"]),
        epoch_overlap=float(mejor["overlap"]), mt_bandwidth=mt_bandwidth,
        calcular_limite_confianza=True, alpha=alpha, modo_grafica=None)
    fig, axes = plt.subplots(len(mejor_res["emg_names"]), 1,
                             figsize=(10, 3.2 * len(mejor_res["emg_names"])),
                             sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for mi, (ax, musculo) in enumerate(zip(axes, mejor_res["emg_names"])):
        ax.plot(mejor_res["freqs"], mejor_res["coherencia"][:, mi, 0], lw=1.8,
                label=f"CMC {musculo}")
        ax.axhline(mejor_res["limite_confianza"], color="crimson", ls="--", lw=1.4,
                   label=f"Límite 95% = {mejor_res['limite_confianza']:.3f}")
        ax.axvspan(8, 13, color="tab:green", alpha=0.10, label="Mu 8-13 Hz")
        ax.axvspan(13, 30, color="tab:blue", alpha=0.08, label="Beta 13-30 Hz")
        ax.set_ylabel("Coherencia")
        ax.set_title(musculo)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Frecuencia (Hz)")
    fig.suptitle("Mejor combinación: "
                 f"add_start={mejor['add_start_s']:g} s, "
                 f"subepoch={mejor['epoch_dur_s']:g} s, "
                 f"solapamiento={mejor['overlap']:.0%}")
    grafica_mejor = salida / f"espectros_mejor_combinacion_{sufijo}.png"
    fig.savefig(grafica_mejor, dpi=180, bbox_inches="tight")
    plt.close(fig)

    if archivo_excel:
        print(f"Excel: {archivo_excel}")
    print(f"Gráfica mejor combinación: {grafica_mejor}")
    return dict(resultados=df, ranking=ranking,
                top5_combinaciones=top5_combinaciones, errores=df_errores,
                csv_completo=csv_completo, csv_ranking=csv_ranking,
                csv_top5=csv_top5, grafica_mejor=grafica_mejor,
                archivo_excel=archivo_excel)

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