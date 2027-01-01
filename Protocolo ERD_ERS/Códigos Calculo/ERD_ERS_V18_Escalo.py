from pathlib import Path
import re
import gc
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pywt

from Procesamiento_Funciones import (
    cargar_npy_eeg,
    quitar_componente_dc,
    aplicar_notch_multiple,
    aplicar_pasabanda_butter,
)

plt.close("all")

# =============================================================================
# CONFIGURACION
# =============================================================================
ENTORNO_EJECUCION = "SPYDER"  # "SPYDER" o "VSCODE"

if ENTORNO_EJECUCION.strip().upper() == "SPYDER":
    CARPETA_SIGNALS = Path(
        r"D:\luiso\Documentos\Luis\UPIITA\TT\Entrenamiento-BCI"
        r"\Protocolo ERD_ERS\Signals"
    )
elif ENTORNO_EJECUCION.strip().upper() == "VSCODE":
    CARPETA_SIGNALS = Path.cwd() / "Protocolo ERD_ERS" / "Signals"
else:
    raise ValueError('ENTORNO_EJECUCION debe ser "SPYDER" o "VSCODE".')

PARTICIPANTES_A_ANALIZAR = {
    "SK1": False,
    "SK2": False,
    "SK3": False,
    "SV1": True,
    "SV2": False,
    "SV3": False,
}

CARPETAS_A_ANALIZAR = {
    "ME": False,
    "MI": True,
}

# Preprocesamiento basico. No se aplica ICA ni filtro laplaciano.
ELIMINAR_DC = True
APLICAR_NOTCH = True
APLICAR_PASABANDA = True
F_LOW = 8.0
F_HIGH = 30.0
FREQS_NOTCH = (60.0, 120.0)
Q_NOTCH = 5.0
BP_ORDER = 3

# Transformada Wavelet Continua
MODO_CWT = "FRECUENCIAS"  # "FRECUENCIAS" o "ESCALAS"
WAVELET_CWT = "cmor3.5-1.0"
FRECUENCIA_CWT_MIN = 8.0
FRECUENCIA_CWT_MAX = 30.0
SUBESCALAS_POR_OCTAVA = 8
ESCALAS_CWT_PROPUESTAS = np.array([8.3333, 9, 10, 12, 16, 20, 25, 31.25])
CWT_METODO = "fft"  # "fft" o "conv"
CWT_DECIM = 4

# Figuras
CMAP_ESCALOGRAMA = "jet"
POTENCIA_MINIMA_COLOR = 0.0
POTENCIA_MAXIMA_COLOR = 200.0  # Cambia este valor para controlar el limite superior
ESTILO_OSCURO = True
FIG_SIZE = (16, 9)
FIG_DPI = 120
FIG_FORMATO = "png"
GUARDAR_FIGURAS = True
MOSTRAR_FIGURAS = False

# =============================================================================
# CONSTANTES DEL PROTOCOLO
# =============================================================================
PATRON_ARCHIVOS = "*.npy"
FS = 250.0
CANALES = ["Fz", "FC3", "FCz", "FC4", "Cz", "C3", "C4"]
POSICIONES_CANALES = {
    "Fz": (1, 2),
    "FC3": (2, 1), "FCz": (2, 2), "FC4": (2, 3),
    "C3": (3, 1), "Cz": (3, 2), "C4": (3, 3),
}
T_REPOSO_INICIAL = (0.0, 3.0)
T_TAREA = (3.0, 8.0)
T_REPOSO_FINAL = (8.0, 11.0)
T_FIN = T_REPOSO_FINAL[1]
PAD_MUESTRAS = int(5 * FS)
SEP = "=" * 60

if ESTILO_OSCURO:
    plt.style.use("dark_background")

# =============================================================================
# ESCALAS Y FRECUENCIAS CWT
# =============================================================================
MODO_CWT_NORMALIZADO = MODO_CWT.strip().upper()

if MODO_CWT_NORMALIZADO == "FRECUENCIAS":
    exponentes = np.arange(
        np.log2(FRECUENCIA_CWT_MIN),
        np.log2(FRECUENCIA_CWT_MAX) + 1e-12,
        1.0 / SUBESCALAS_POR_OCTAVA,
    )
    frecuencias_objetivo = 2.0 ** exponentes
    if frecuencias_objetivo[-1] < FRECUENCIA_CWT_MAX * (1.0 - 1e-12):
        frecuencias_objetivo = np.append(frecuencias_objetivo, FRECUENCIA_CWT_MAX)
    ESCALAS_CWT = pywt.frequency2scale(
        WAVELET_CWT, frecuencias_objetivo / FS
    )
elif MODO_CWT_NORMALIZADO == "ESCALAS":
    ESCALAS_CWT = np.asarray(ESCALAS_CWT_PROPUESTAS, dtype=float)
else:
    raise ValueError('MODO_CWT debe ser "FRECUENCIAS" o "ESCALAS".')

FRECUENCIAS_CWT = pywt.scale2frequency(WAVELET_CWT, ESCALAS_CWT) * FS
ORDEN_FRECUENCIAS_CWT = np.argsort(FRECUENCIAS_CWT)
FRECUENCIAS_CWT = FRECUENCIAS_CWT[ORDEN_FRECUENCIAS_CWT]

# =============================================================================
# VALIDACION Y CARGA
# =============================================================================
def obtener_participantes_activos():
    if not CARPETA_SIGNALS.is_dir():
        raise FileNotFoundError(f"No existe la carpeta Signals:\n{CARPETA_SIGNALS}")

    participantes = [
        nombre for nombre, activar in PARTICIPANTES_A_ANALIZAR.items() if activar
    ]
    if not participantes:
        raise ValueError("No hay participantes seleccionados.")

    inexistentes = [
        nombre for nombre in participantes
        if not (CARPETA_SIGNALS / nombre).is_dir()
    ]
    if inexistentes:
        raise FileNotFoundError(
            "No existen estas carpetas dentro de Signals: " + ", ".join(inexistentes)
        )
    return participantes


def validar_configuracion():
    if not (0.0 < FRECUENCIA_CWT_MIN < FRECUENCIA_CWT_MAX < FS / 2.0):
        raise ValueError("Las frecuencias CWT deben estar entre 0 Hz y Nyquist.")
    if not isinstance(CWT_DECIM, int) or CWT_DECIM < 1:
        raise ValueError("CWT_DECIM debe ser un entero mayor o igual que 1.")
    if POTENCIA_MAXIMA_COLOR <= POTENCIA_MINIMA_COLOR:
        raise ValueError("POTENCIA_MAXIMA_COLOR debe ser mayor que POTENCIA_MINIMA_COLOR.")
    if ESCALAS_CWT.ndim != 1 or ESCALAS_CWT.size < 2:
        raise ValueError("ESCALAS_CWT debe contener al menos dos escalas.")
    if np.any(ESCALAS_CWT <= 0) or not np.all(np.isfinite(ESCALAS_CWT)):
        raise ValueError("Todas las escalas CWT deben ser positivas y finitas.")


def obtener_dia_desde_ruta(archivo, carpeta_datos):
    for parte in archivo.relative_to(carpeta_datos).parts[:-1]:
        coincidencia = re.fullmatch(r"D(\d+)_B(\d+)", parte, flags=re.IGNORECASE)
        if coincidencia:
            return f"D{int(coincidencia.group(1))}"
    return None


def preprocesar_ensayo(datos):
    if ELIMINAR_DC:
        datos = quitar_componente_dc(datos)

    pad = min(PAD_MUESTRAS, datos.shape[1] - 1)

    if APLICAR_NOTCH:
        datos = aplicar_notch_multiple(
            datos, FS, FREQS_NOTCH, Q_NOTCH, pad
        )

    if APLICAR_PASABANDA:
        datos = aplicar_pasabanda_butter(
            datos, FS, F_LOW, F_HIGH, BP_ORDER, pad
        )

    return datos


def cargar_todos_los_ensayos(carpeta_datos):
    archivos = sorted(carpeta_datos.rglob(PATRON_ARCHIVOS))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos {PATRON_ARCHIVOS} en:\n{carpeta_datos}"
        )

    n_fin = int(round(T_FIN * FS))
    ensayos = []
    conteo_dias = {}

    for archivo in archivos:
        dia = obtener_dia_desde_ruta(archivo, carpeta_datos)
        if dia is None:
            print(f"   [OMITIDO] {archivo.relative_to(carpeta_datos)}: fuera de carpeta DX_BX")
            continue

        try:
            datos = cargar_npy_eeg(
                str(archivo), n_canales_esperados=len(CANALES)
            )
            if not np.isfinite(datos).all():
                raise ValueError("contiene NaN o infinitos")
            if datos.shape[1] < n_fin:
                raise ValueError(
                    f"dura {datos.shape[1] / FS:.2f} s y se requieren {T_FIN:g} s"
                )
            datos = preprocesar_ensayo(datos[:, :n_fin])
            ensayos.append(datos)
            conteo_dias[dia] = conteo_dias.get(dia, 0) + 1
        except ValueError as error:
            print(f"   [OMITIDO] {archivo.relative_to(carpeta_datos)}: {error}")

    if not ensayos:
        raise RuntimeError("No se encontro ningun ensayo valido.")

    return np.stack(ensayos, axis=0), conteo_dias

# =============================================================================
# POTENCIA WAVELET LINEAL
# =============================================================================
def calcular_potencia_wavelet_lineal(ensayos):
    """
    Calcula |CWT|^2 y promedia la potencia lineal entre todos los ensayos.

    No se utiliza baseline, no se divide entre una referencia temporal y no se
    convierten los valores a decibelios.
    """
    coeficientes, frecuencias = pywt.cwt(
        ensayos,
        ESCALAS_CWT,
        WAVELET_CWT,
        sampling_period=1.0 / FS,
        method=CWT_METODO,
        axis=-1,
    )

    # Salida original: (frecuencias, ensayos, canales, tiempo)
    potencias = np.abs(coeficientes) ** 2
    potencias = np.transpose(potencias, (1, 2, 0, 3))
    potencias = potencias[:, :, ORDEN_FRECUENCIAS_CWT, ::CWT_DECIM]

    frecuencias = np.asarray(frecuencias)[ORDEN_FRECUENCIAS_CWT]
    if not np.allclose(frecuencias, FRECUENCIAS_CWT):
        raise RuntimeError(
            "Las frecuencias devueltas por PyWavelets no coinciden con las calculadas."
        )

    potencia_promedio = potencias.mean(axis=0)
    tiempo = np.arange(potencia_promedio.shape[-1]) * CWT_DECIM / FS

    return potencia_promedio, tiempo

# =============================================================================
# FIGURA
# =============================================================================
def crear_malla(titulo):
    fig, axes = plt.subplots(3, 3, figsize=FIG_SIZE, constrained_layout=True)
    ejes = {
        canal: axes[fila - 1, columna - 1]
        for canal, (fila, columna) in POSICIONES_CANALES.items()
    }

    for ax in axes.ravel():
        if ax not in ejes.values():
            ax.set_axis_off()

    fig.suptitle(titulo, fontsize=18, fontweight="bold")
    for canal, ax in ejes.items():
        ax.set_title(canal, fontsize=14, fontweight="bold")

    return fig, ejes


def marcar_protocolo(ax):
    for instante in T_TAREA:
        ax.axvline(instante, color="black", linestyle="--", linewidth=1.2)
    ax.set_xlim(0.0, T_FIN)


def graficar_escalograma(potencia, tiempo, participante, modalidad, n_ensayos, carpeta_salida):
    forma_esperada = (len(CANALES), len(FRECUENCIAS_CWT), len(tiempo))
    if potencia.shape != forma_esperada:
        raise ValueError(
            f"Forma de potencia {potencia.shape} distinta de {forma_esperada}."
        )

    fig, ejes = crear_malla(
        f"Escalograma de potencia Wavelet lineal | {participante} | "
        f"{modalidad} | GENERAL | {n_ensayos} ensayos"
    )

    f_min = FRECUENCIAS_CWT[0]
    f_max = FRECUENCIAS_CWT[-1]
    ticks_frecuencia = [
        f for f in (8, 10, 12, 14, 17, 20, 25, 30)
        if f_min <= f <= f_max
    ]

    imagen = None
    for indice, canal in enumerate(CANALES):
        ax = ejes[canal]

        # Todos los canales utilizan exactamente la misma escala de color.
        # Los valores mayores al maximo se saturan en el color superior.
        imagen = ax.pcolormesh(
            tiempo,
            FRECUENCIAS_CWT,
            potencia[indice],
            shading="auto",
            cmap=CMAP_ESCALOGRAMA,
            vmin=POTENCIA_MINIMA_COLOR,
            vmax=POTENCIA_MAXIMA_COLOR,
        )

        marcar_protocolo(ax)
        ax.set_yscale("log")
        ax.set_ylim(f_min, f_max)
        ax.set_yticks(ticks_frecuencia)
        ax.set_yticklabels([str(f) for f in ticks_frecuencia])
        ax.set_xlabel("Tiempo (s)")
        ax.set_ylabel("Frecuencia (Hz)")

    barra = fig.colorbar(imagen, ax=list(ejes.values()), shrink=0.85, pad=0.02)
    barra.set_label(
        "Potencia Wavelet lineal (uV^2)",
        fontsize=13,
        fontweight="bold",
    )

    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta = carpeta_salida / (
        f"{modalidad}_Escalograma_Potencia_Lineal_GENERAL.{FIG_FORMATO}"
    )

    if GUARDAR_FIGURAS:
        fig.savefig(ruta, dpi=FIG_DPI, facecolor=fig.get_facecolor())
        print(f"   [GUARDADO] {ruta}")

    if MOSTRAR_FIGURAS:
        plt.show()

    plt.close(fig)
    fig.clear()

# =============================================================================
# FLUJO PRINCIPAL
# =============================================================================
def analizar_modalidad(participante, modalidad):
    carpeta_sujeto = CARPETA_SIGNALS / participante
    carpeta_datos = carpeta_sujeto / modalidad

    if not carpeta_datos.is_dir():
        print(f"   [OMITIDA] No existe: {carpeta_datos}")
        return

    print(f"\n{SEP}\n{participante} | {modalidad} | ESCALOGRAMA GENERAL\n{SEP}")
    ensayos, conteo_dias = cargar_todos_los_ensayos(carpeta_datos)

    resumen = "  ".join(
        f"{dia}={conteo_dias[dia]}"
        for dia in sorted(conteo_dias, key=lambda x: int(x[1:]))
    )
    print(f"   Ensayos incluidos: {resumen}  TOTAL={ensayos.shape[0]}")

    potencia, tiempo = calcular_potencia_wavelet_lineal(ensayos)

    carpeta_salida = carpeta_sujeto / "Escalogramas_Potencia_Lineal" / modalidad
    graficar_escalograma(
        potencia,
        tiempo,
        participante,
        modalidad,
        ensayos.shape[0],
        carpeta_salida,
    )

    del ensayos, potencia
    plt.close("all")
    gc.collect()


def main():
    validar_configuracion()
    participantes = obtener_participantes_activos()
    modalidades = [
        nombre.upper()
        for nombre, activar in CARPETAS_A_ANALIZAR.items()
        if activar
    ]

    if not modalidades:
        raise ValueError("No hay modalidades activadas.")

    print(
        f"\n{SEP}\nESCALOGRAMAS GENERALES DE POTENCIA LINEAL"
        f"\nParticipantes: {', '.join(participantes)}"
        f"\nModalidades: {', '.join(modalidades)}"
        f"\nCWT: {WAVELET_CWT} | {FRECUENCIAS_CWT[0]:.2f}-"
        f"{FRECUENCIAS_CWT[-1]:.2f} Hz"
        f"\nEscala de color: {POTENCIA_MINIMA_COLOR:g} a {POTENCIA_MAXIMA_COLOR:g} uV^2"
        f"\nSin baseline, sin decibelios, sin ICA, sin laplaciano y sin desviacion."
        f"\n{SEP}"
    )

    for participante in participantes:
        for modalidad in modalidades:
            analizar_modalidad(participante, modalidad)

    print(f"\n{SEP}\nPROCESO TERMINADO\n{SEP}")


if __name__ == "__main__":
    inicio = time.perf_counter()
    try:
        main()
    finally:
        total = time.perf_counter() - inicio
        horas, residuo = divmod(total, 3600)
        minutos, segundos = divmod(residuo, 60)
        print(
            f"\nTiempo total: {int(horas):02d} h, "
            f"{int(minutos):02d} min, {segundos:05.2f} s"
        )
