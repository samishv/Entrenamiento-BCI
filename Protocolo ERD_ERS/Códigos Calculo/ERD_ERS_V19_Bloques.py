from pathlib import Path
import re
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pywt
from Procesamiento_Funciones import (
    cargar_npy_eeg, quitar_componente_dc, aplicar_notch_multiple,
    aplicar_pasabanda_butter, ica_eliminar_componente, filtro_laplaciano,
)

# ===================== CONFIGURACION =====================
ENTORNO_EJECUCION = 'SPYDER'  # SPYDER o VSCODE
if ENTORNO_EJECUCION.strip().upper() == 'SPYDER':
    CARPETA_SIGNALS = Path(
        r'D:\luiso\Documentos\Luis\UPIITA\TT\Entrenamiento-BCI'
        r'\Protocolo ERD_ERS\Signals'
    )
elif ENTORNO_EJECUCION.strip().upper() == 'VSCODE':
    CARPETA_SIGNALS = Path.cwd() / 'Protocolo ERD_ERS' / 'Signals'
else:
    raise ValueError('ENTORNO_EJECUCION debe ser SPYDER o VSCODE')

PARTICIPANTES_A_ANALIZAR = {
    'SK1': False, 'SK2': False, 'SK3': False,
    'SV1': True, 'SV2': False, 'SV3': False,
}
CARPETAS_A_ANALIZAR = {'ME': False, 'MI': True}
# Detecta TODOS los bloques Dnumero_Bnumero que existan en cada modalidad.
# No requiere configurar numero de dias ni bloques por dia.
GENERAR_MULTICANAL = True
GENERAR_LAPLACIANO = False
LATERALIDAD = 'diestro'  # diestro o zurdo
GUARDAR_FIGURAS = True

FS = 250.0
CANALES = ['Fz', 'FC3', 'FCz', 'FC4', 'Cz', 'C3', 'C4']
POSICIONES_CANALES = {
    'Fz': (1, 2), 'FC3': (2, 1), 'FCz': (2, 2), 'FC4': (2, 3),
    'C3': (3, 1), 'Cz': (3, 2), 'C4': (3, 3),
}
T_FIN = 11.0
BASELINE = (0.5, 2.5)
ELIMINAR_DC = True
USAR_ICA = False
IC_TO_REMOVE = None
ICA_RANDOM_STATE = 97
F_LOW, F_HIGH = 8.0, 30.0
FREQS_NOTCH = (60.0, 120.0)
Q_NOTCH = 5.0
BP_ORDER = 3
PAD_MUESTRAS = int(5 * FS)

MODO_CWT = 'FRECUENCIAS'  # FRECUENCIAS o ESCALAS
WAVELET_CWT = 'cmor3.5-1.0'
FRECUENCIA_CWT_MIN = 8.0
FRECUENCIA_CWT_MAX = 30.0
SUBESCALAS_POR_OCTAVA = 8
ESCALAS_CWT_PROPUESTAS = np.array([8.3333, 9, 10, 12, 16, 20, 25, 31.25])
CWT_METODO = 'fft'
CWT_DECIM = 4
LIMITE_ERSP_DB = 5.0
CMAP_ERSP = 'jet'
BANDAS = {'Ritmo Mu': (8.0, 12.0), 'Ritmo Beta': (12.0, 30.0)}

ESTILO_OSCURO = True
FIG_SIZE = (16, 9)
FIG_DPI = 120
FIG_FORMATO = 'png'
if ESTILO_OSCURO:
    plt.style.use('dark_background')


def detectar_bloques(carpeta_modalidad):
    """Carpetas D0_B1, D2_B3, etc., ordenadas numericamente."""
    bloques = []
    for carpeta in carpeta_modalidad.iterdir():
        if not carpeta.is_dir():
            continue
        coincidencia = re.fullmatch(r'D(\d+)_B(\d+)', carpeta.name, re.IGNORECASE)
        if coincidencia:
            dia, bloque = map(int, coincidencia.groups())
            bloques.append((dia, bloque, carpeta))
    bloques.sort(key=lambda elemento: (elemento[0], elemento[1], elemento[2].name))
    return [carpeta for _, _, carpeta in bloques]


def preparar_cwt():
    if MODO_CWT.strip().upper() == 'FRECUENCIAS':
        if not (0 < FRECUENCIA_CWT_MIN < FRECUENCIA_CWT_MAX <= F_HIGH):
            raise ValueError('Rango CWT fuera del pasabanda')
        if not isinstance(SUBESCALAS_POR_OCTAVA, int) or SUBESCALAS_POR_OCTAVA < 1:
            raise ValueError('SUBESCALAS_POR_OCTAVA debe ser entero positivo')
        exponentes = np.arange(np.log2(FRECUENCIA_CWT_MIN),
                               np.log2(FRECUENCIA_CWT_MAX) + 1e-12,
                               1.0 / SUBESCALAS_POR_OCTAVA)
        objetivos = 2.0 ** exponentes
        if objetivos[-1] < FRECUENCIA_CWT_MAX * (1 - 1e-12):
            objetivos = np.append(objetivos, FRECUENCIA_CWT_MAX)
        escalas = pywt.frequency2scale(WAVELET_CWT, objetivos / FS)
    elif MODO_CWT.strip().upper() == 'ESCALAS':
        escalas = np.asarray(ESCALAS_CWT_PROPUESTAS, dtype=float)
    else:
        raise ValueError('MODO_CWT debe ser FRECUENCIAS o ESCALAS')
    if escalas.ndim != 1 or len(escalas) < 2 or not np.isfinite(escalas).all() or np.any(escalas <= 0):
        raise ValueError('Escalas CWT invalidas')
    frecuencias = pywt.scale2frequency(WAVELET_CWT, escalas) * FS
    orden = np.argsort(frecuencias)
    frecuencias = frecuencias[orden]
    if frecuencias[0] < F_LOW - 1e-9 or frecuencias[-1] > F_HIGH + 1e-9:
        raise ValueError('Frecuencias CWT fuera del pasabanda')
    return escalas, frecuencias, orden


def preprocesar_ensayo(datos):
    if ELIMINAR_DC:
        datos = quitar_componente_dc(datos)
    pad = min(PAD_MUESTRAS, datos.shape[1] - 1)
    datos = aplicar_notch_multiple(datos, FS, FREQS_NOTCH, Q_NOTCH, pad)
    return aplicar_pasabanda_butter(datos, FS, F_LOW, F_HIGH, BP_ORDER, pad)


def cargar_ensayos_bloque(carpeta):
    ensayos = []
    for archivo in sorted(carpeta.rglob('*.npy')):
        try:
            datos = cargar_npy_eeg(str(archivo), n_canales_esperados=len(CANALES))
            if not np.isfinite(datos).all():
                raise ValueError('contiene NaN o infinitos')
            n_fin = int(round(T_FIN * FS))
            if datos.shape[1] < n_fin:
                raise ValueError(f'dura {datos.shape[1] / FS:.2f} s; se requieren {T_FIN:g} s')
            ensayos.append(preprocesar_ensayo(datos)[:, :n_fin])
        except ValueError as error:
            print(f'  [OMITIDO] {archivo.name}: {error}')
    return np.stack(ensayos) if ensayos else None


def aplicar_ica(ensayos):
    if not USAR_ICA:
        return ensayos
    limpios_v, _ = ica_eliminar_componente(
        np.concatenate(ensayos, axis=-1) * 1e-6,
        fs=FS, ch_names=CANALES, ic_to_remove=IC_TO_REMOVE,
        random_state=ICA_RANDOM_STATE,
    )
    return np.stack(np.split(limpios_v * 1e6, len(ensayos), axis=-1), axis=0)


def aplicar_laplaciano(ensayos, canal, vecinos):
    return np.stack([
        filtro_laplaciano(datos=ensayo, canales=CANALES,
                          canal_interes=canal, canales_vecinos=vecinos)
        for ensayo in ensayos
    ], axis=0)[:, np.newaxis, :]


def calcular_ersp(ensayos, escalas, frecuencias, orden):
    coeficientes, frecuencias_obtenidas = pywt.cwt(
        ensayos, escalas, WAVELET_CWT,
        sampling_period=1.0 / FS, method=CWT_METODO, axis=-1,
    )
    if not np.allclose(np.asarray(frecuencias_obtenidas)[orden], frecuencias):
        raise RuntimeError('Las frecuencias de PyWavelets no coinciden')
    potencias = np.abs(coeficientes) ** 2
    potencias = np.transpose(potencias, (1, 2, 0, 3))
    potencias = potencias[:, :, orden, ::CWT_DECIM]
    tiempo = np.arange(potencias.shape[-1]) * CWT_DECIM / FS
    mascara = (tiempo >= BASELINE[0]) & (tiempo <= BASELINE[1])
    if not mascara.any():
        raise ValueError('Baseline sin muestras')
    potencia_media = potencias.mean(axis=0)
    base_media = potencias[..., mascara].mean(axis=-1).mean(axis=0)
    eps = np.finfo(np.float64).tiny
    ersp_db = 10 * np.log10((potencia_media + eps) / (base_media[..., None] + eps))
    return ersp_db, tiempo


def guardar_escalograma(ersp_db, tiempo, frecuencias, participante, modalidad,
                         bloque, n_ensayos, es_laplaciano, canal_lap, vecinos):
    if es_laplaciano:
        fig, ax = plt.subplots(figsize=(14, 7), constrained_layout=True)
        ejes = [(canal_lap, ax)]
        ax.set_title(f"{canal_lap} - promedio({', '.join(vecinos)})", fontsize=14, fontweight='bold')
    else:
        fig, axes = plt.subplots(3, 3, figsize=FIG_SIZE, constrained_layout=True)
        ejes = [(canal, axes[fila - 1, columna - 1])
                for canal in CANALES for fila, columna in [POSICIONES_CANALES[canal]]]
        usados = {id(ax) for _, ax in ejes}
        for ax in axes.ravel():
            if id(ax) not in usados:
                ax.set_axis_off()
        for canal, ax in ejes:
            ax.set_title(canal, fontsize=14, fontweight='bold')
    fig.suptitle(f"ERSP{' Laplaciano' if es_laplaciano else ''} | {modalidad} | {bloque} | "
                 f'{n_ensayos} Ensayos', fontsize=18, fontweight='bold')
    if LIMITE_ERSP_DB is None:
        valores = np.abs(ersp_db[np.isfinite(ersp_db)])
        limite = max(1.0, float(np.percentile(valores, 98)) if valores.size else 1.0)
    else:
        limite = float(LIMITE_ERSP_DB)
    bordes = [f for f in sorted({f for rango in BANDAS.values() for f in rango})
              if frecuencias[0] <= f <= frecuencias[-1]]
    ticks = [f for f in (8, 10, 12, 14, 17, 20, 25, 30)
             if frecuencias[0] <= f <= frecuencias[-1]]
    for i, (_, ax) in enumerate(ejes):
        imagen = ax.pcolormesh(tiempo, frecuencias, ersp_db[i], shading='auto',
                              cmap=CMAP_ERSP, vmin=-limite, vmax=limite)
        for t in (3.0, 8.0):
            ax.axvline(t, color='black', linestyle='--', linewidth=1.2)
        for f in bordes:
            ax.axhline(f, color='black', linestyle=':', linewidth=1.2)
        ax.set_xlim(0, T_FIN)
        ax.set_yscale('log')
        ax.set_ylim(frecuencias[0], frecuencias[-1])
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(f) for f in ticks])
        ax.set_xlabel('Tiempo (s)')
        ax.set_ylabel('Frecuencia (Hz)')
    barra = fig.colorbar(imagen, ax=[ax for _, ax in ejes], shrink=0.85, pad=0.02)
    barra.set_label('ERSP (dB)', fontsize=13, fontweight='bold')
    if es_laplaciano:
        destino = (CARPETA_SIGNALS / participante /
                   f'2_Resultados_ERD_ERS_Laplaciano_{canal_lap}' / 'Escalogramas')
        nombre = f'ERSP_PyWavelets_CMor_Laplaciano_{modalidad}_{bloque}.{FIG_FORMATO}'
    else:
        destino = CARPETA_SIGNALS / participante / '1_Resultados_ERD_ERS' / 'Escalogramas'
        nombre = f'ERSP_PyWavelets_CMor_{modalidad}_{bloque}.{FIG_FORMATO}'
    try:
        if GUARDAR_FIGURAS:
            destino.mkdir(parents=True, exist_ok=True)
            fig.savefig(destino / nombre, dpi=FIG_DPI, facecolor=fig.get_facecolor())
            print(f'  [GUARDADO] {destino / nombre}')
    finally:
        plt.close(fig)


def main():
    if not CARPETA_SIGNALS.is_dir():
        raise FileNotFoundError(f'No existe la carpeta Signals: {CARPETA_SIGNALS}')
    if not (GENERAR_MULTICANAL or GENERAR_LAPLACIANO):
        raise ValueError('Activa al menos un tipo de escalograma')
    if not isinstance(CWT_DECIM, int) or CWT_DECIM < 1:
        raise ValueError('CWT_DECIM debe ser entero positivo')
    if LATERALIDAD.strip().lower() == 'diestro':
        canal_lap, vecinos = 'C3', ['Cz', 'FC3']
    elif LATERALIDAD.strip().lower() == 'zurdo':
        canal_lap, vecinos = 'C4', ['Cz', 'FC4']
    else:
        raise ValueError('LATERALIDAD debe ser diestro o zurdo')
    escalas, frecuencias, orden = preparar_cwt()
    participantes = [p for p, activo in PARTICIPANTES_A_ANALIZAR.items() if activo]
    modalidades = [m for m, activo in CARPETAS_A_ANALIZAR.items() if activo]
    if not participantes or not modalidades:
        raise ValueError('Selecciona al menos un participante y una modalidad')
    for participante in participantes:
        for modalidad in modalidades:
            carpeta_modalidad = CARPETA_SIGNALS / participante / modalidad
            if not carpeta_modalidad.is_dir():
                print(f'[SIN CARPETA] {carpeta_modalidad}')
                continue
            bloques = detectar_bloques(carpeta_modalidad)
            if not bloques:
                print(f'[SIN BLOQUES] {carpeta_modalidad}')
                continue
            print(f'[{participante} | {modalidad}] {len(bloques)} bloques detectados')
            for carpeta_bloque in bloques:
                bloque = carpeta_bloque.name.upper()
                ensayos = cargar_ensayos_bloque(carpeta_bloque)
                if ensayos is None:
                    print(f'[SIN ENSAYOS VALIDOS] {carpeta_bloque}')
                    continue
                print(f'[{participante} | {modalidad} | {bloque}] {len(ensayos)} ensayos')
                ensayos = aplicar_ica(ensayos)
                if GENERAR_MULTICANAL:
                    ersp, tiempo = calcular_ersp(ensayos, escalas, frecuencias, orden)
                    guardar_escalograma(ersp, tiempo, frecuencias, participante, modalidad,
                                       bloque, len(ensayos), False, canal_lap, vecinos)
                if GENERAR_LAPLACIANO:
                    datos_lap = aplicar_laplaciano(ensayos, canal_lap, vecinos)
                    ersp, tiempo = calcular_ersp(datos_lap, escalas, frecuencias, orden)
                    guardar_escalograma(ersp, tiempo, frecuencias, participante, modalidad,
                                       bloque, len(ensayos), True, canal_lap, vecinos)
    print('Analisis por bloques terminado.')


if __name__ == '__main__':
    inicio = time.perf_counter()
    try:
        main()
    finally:
        print(f'Tiempo total: {time.perf_counter() - inicio:.2f} s')
