from pathlib import Path
import re, gc, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pywt
from Procesamiento_Funciones import cargar_npy_eeg, quitar_componente_dc, aplicar_notch_multiple, aplicar_pasabanda_butter

plt.close("all")

# ============================== CONFIGURACION ==============================
ENTORNO_EJECUCION = "SPYDER"  # "SPYDER" o "VSCODE"
if ENTORNO_EJECUCION.strip().upper() == "SPYDER":
    CARPETA_SIGNALS = Path(r"D:\luiso\Documentos\Luis\UPIITA\TT\Entrenamiento-BCI\Protocolo ERD_ERS\Signals")
elif ENTORNO_EJECUCION.strip().upper() == "VSCODE":
    CARPETA_SIGNALS = Path.cwd() / "Protocolo ERD_ERS" / "Signals"
else:
    raise ValueError('ENTORNO_EJECUCION debe ser "SPYDER" o "VSCODE".')

PARTICIPANTES_A_ANALIZAR = {"SK1": True, "SK2": True, "SK3": True, "SV1": True, "SV2": True, "SV3": True}
CARPETAS_A_ANALIZAR = {"ME": False, "MI": True}

# Preprocesamiento basico. No se aplica ICA ni filtro laplaciano.
ELIMINAR_DC = True
APLICAR_NOTCH = True
APLICAR_PASABANDA = True
F_LOW, F_HIGH = 8.0, 30.0
FREQS_NOTCH = (60.0, 120.0)
Q_NOTCH, BP_ORDER = 5.0, 3

# Transformada Wavelet Continua (CWT)
MODO_CWT = "FRECUENCIAS"  # "FRECUENCIAS" o "ESCALAS"
WAVELET_CWT = "cmor3.5-1.0"
FRECUENCIA_CWT_MIN, FRECUENCIA_CWT_MAX = 8.0, 30.0
SUBESCALAS_POR_OCTAVA = 8
ESCALAS_CWT_PROPUESTAS = np.array([8.3333, 9, 10, 12, 16, 20, 25, 31.25])
CWT_METODO = "fft"  # "fft" o "conv"
CWT_DECIM = 4

# Escala logaritmica y limites cromaticos automaticos
EPS = 1e-12
LIMITE_INFERIOR_PERCENTIL = 5.0
LIMITE_SUPERIOR_PERCENTIL = 95.0
CMAP_ESCALOGRAMA = "jet"
ESTILO_OSCURO = True
FIG_SIZE, FIG_DPI, FIG_FORMATO = (16, 9), 120, "png"
GUARDAR_FIGURAS, MOSTRAR_FIGURAS = True, False

# ========================== CONSTANTES DEL PROTOCOLO ========================
PATRON_ARCHIVOS, FS = "*.npy", 250.0
CANALES = ["Fz", "FC3", "FCz", "FC4", "Cz", "C3", "C4"]
POSICIONES_CANALES = {"Fz": (1, 2), "FC3": (2, 1), "FCz": (2, 2), "FC4": (2, 3), "C3": (3, 1), "Cz": (3, 2), "C4": (3, 3)}
T_TAREA, T_FIN = (3.0, 8.0), 11.0
PAD_MUESTRAS, SEP = int(5 * FS), "=" * 60
if ESTILO_OSCURO:
    plt.style.use("dark_background")

# =========================== ESCALAS Y FRECUENCIAS ==========================
modo = MODO_CWT.strip().upper()
if modo == "FRECUENCIAS":
    exponentes = np.arange(np.log2(FRECUENCIA_CWT_MIN), np.log2(FRECUENCIA_CWT_MAX) + 1e-12, 1.0 / SUBESCALAS_POR_OCTAVA)
    frecuencias_objetivo = 2.0 ** exponentes
    if frecuencias_objetivo[-1] < FRECUENCIA_CWT_MAX * (1.0 - 1e-12):
        frecuencias_objetivo = np.append(frecuencias_objetivo, FRECUENCIA_CWT_MAX)
    ESCALAS_CWT = pywt.frequency2scale(WAVELET_CWT, frecuencias_objetivo / FS)
elif modo == "ESCALAS":
    ESCALAS_CWT = np.asarray(ESCALAS_CWT_PROPUESTAS, dtype=float)
else:
    raise ValueError('MODO_CWT debe ser "FRECUENCIAS" o "ESCALAS".')

FRECUENCIAS_CWT = pywt.scale2frequency(WAVELET_CWT, ESCALAS_CWT) * FS
ORDEN_FRECUENCIAS_CWT = np.argsort(FRECUENCIAS_CWT)
FRECUENCIAS_CWT = FRECUENCIAS_CWT[ORDEN_FRECUENCIAS_CWT]

def validar_configuracion():
    if not (0 < FRECUENCIA_CWT_MIN < FRECUENCIA_CWT_MAX < FS / 2):
        raise ValueError("Las frecuencias CWT deben estar entre 0 Hz y Nyquist.")
    if not isinstance(CWT_DECIM, int) or CWT_DECIM < 1:
        raise ValueError("CWT_DECIM debe ser un entero mayor o igual que 1.")
    if not (0 <= LIMITE_INFERIOR_PERCENTIL < LIMITE_SUPERIOR_PERCENTIL <= 100):
        raise ValueError("Los percentiles deben cumplir 0 <= inferior < superior <= 100.")

def obtener_participantes_activos():
    if not CARPETA_SIGNALS.is_dir():
        raise FileNotFoundError(f"No existe la carpeta Signals:\n{CARPETA_SIGNALS}")
    participantes = [p for p, activo in PARTICIPANTES_A_ANALIZAR.items() if activo]
    inexistentes = [p for p in participantes if not (CARPETA_SIGNALS / p).is_dir()]
    if inexistentes:
        raise FileNotFoundError("No existen estas carpetas: " + ", ".join(inexistentes))
    return participantes

def obtener_dia_desde_ruta(archivo, carpeta_datos):
    for parte in archivo.relative_to(carpeta_datos).parts[:-1]:
        m = re.fullmatch(r"D(\d+)_B(\d+)", parte, flags=re.IGNORECASE)
        if m:
            return f"D{int(m.group(1))}"
    return None

def preprocesar_ensayo(datos):
    if ELIMINAR_DC:
        datos = quitar_componente_dc(datos)
    pad = min(PAD_MUESTRAS, datos.shape[1] - 1)
    if APLICAR_NOTCH:
        datos = aplicar_notch_multiple(datos, FS, FREQS_NOTCH, Q_NOTCH, pad)
    if APLICAR_PASABANDA:
        datos = aplicar_pasabanda_butter(datos, FS, F_LOW, F_HIGH, BP_ORDER, pad)
    return datos

def cargar_todos_los_ensayos(carpeta_datos):
    archivos = sorted(carpeta_datos.rglob(PATRON_ARCHIVOS))
    if not archivos:
        raise FileNotFoundError(f"No se encontraron archivos en:\n{carpeta_datos}")
    n_fin, ensayos, conteo_dias = int(round(T_FIN * FS)), [], {}
    for archivo in archivos:
        dia = obtener_dia_desde_ruta(archivo, carpeta_datos)
        if dia is None:
            continue
        try:
            datos = cargar_npy_eeg(str(archivo), n_canales_esperados=len(CANALES))
            if not np.isfinite(datos).all():
                raise ValueError("contiene NaN o infinitos")
            if datos.shape[1] < n_fin:
                raise ValueError(f"dura {datos.shape[1] / FS:.2f} s y se requieren {T_FIN:g} s")
            ensayos.append(preprocesar_ensayo(datos[:, :n_fin]))
            conteo_dias[dia] = conteo_dias.get(dia, 0) + 1
        except ValueError as error:
            print(f"   [OMITIDO] {archivo.relative_to(carpeta_datos)}: {error}")
    if not ensayos:
        raise RuntimeError("No se encontro ningun ensayo valido.")
    return np.stack(ensayos), conteo_dias

def calcular_potencia_wavelet_logaritmica(ensayos):
    """Promedia |CWT|^2 entre ensayos y aplica 10*log10(P/1 uV^2).
    No utiliza baseline ni ningun intervalo temporal de referencia.
    """
    coeficientes, frecuencias = pywt.cwt(ensayos, ESCALAS_CWT, WAVELET_CWT, sampling_period=1.0 / FS, method=CWT_METODO, axis=-1)
    potencias = np.abs(coeficientes) ** 2
    potencias = np.transpose(potencias, (1, 2, 0, 3))[:, :, ORDEN_FRECUENCIAS_CWT, ::CWT_DECIM]
    frecuencias = np.asarray(frecuencias)[ORDEN_FRECUENCIAS_CWT]
    if not np.allclose(frecuencias, FRECUENCIAS_CWT):
        raise RuntimeError("Las frecuencias devueltas por PyWavelets no coinciden.")
    potencia_lineal_promedio = potencias.mean(axis=0)
    potencia_db = 10.0 * np.log10(potencia_lineal_promedio + EPS)
    tiempo = np.arange(potencia_db.shape[-1]) * CWT_DECIM / FS
    return potencia_db, tiempo

def crear_malla(titulo):
    fig, axes = plt.subplots(3, 3, figsize=FIG_SIZE, constrained_layout=True)
    ejes = {c: axes[f - 1, col - 1] for c, (f, col) in POSICIONES_CANALES.items()}
    for ax in axes.ravel():
        if ax not in ejes.values():
            ax.set_axis_off()
    fig.suptitle(titulo, fontsize=18, fontweight="bold")
    for canal, ax in ejes.items():
        ax.set_title(canal, fontsize=14, fontweight="bold")
    return fig, ejes

def graficar_escalograma(potencia_db, tiempo, participante, modalidad, n_ensayos, carpeta_salida):
    forma = (len(CANALES), len(FRECUENCIAS_CWT), len(tiempo))
    if potencia_db.shape != forma:
        raise ValueError(f"Forma {potencia_db.shape} distinta de {forma}.")

    # La misma escala para los siete canales. Los percentiles solo fijan colores.
    vmin = float(np.percentile(potencia_db, LIMITE_INFERIOR_PERCENTIL))
    vmax = float(np.percentile(potencia_db, LIMITE_SUPERIOR_PERCENTIL))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        raise ValueError("No fue posible obtener limites cromaticos validos.")
    print(f"   Escala: {vmin:.2f} a {vmax:.2f} dB (percentiles {LIMITE_INFERIOR_PERCENTIL:g}-{LIMITE_SUPERIOR_PERCENTIL:g})")

    fig, ejes = crear_malla(f"Escalograma de potencia Wavelet logaritmica | {participante} | {modalidad} | GENERAL | {n_ensayos} ensayos")
    f_min, f_max = FRECUENCIAS_CWT[0], FRECUENCIAS_CWT[-1]
    ticks = [f for f in (8, 10, 12, 14, 17, 20, 25, 30) if f_min <= f <= f_max]
    imagen = None
    for indice, canal in enumerate(CANALES):
        ax = ejes[canal]
        imagen = ax.pcolormesh(tiempo, FRECUENCIAS_CWT, potencia_db[indice], shading="auto", cmap=CMAP_ESCALOGRAMA, vmin=vmin, vmax=vmax)
        for instante in T_TAREA:
            ax.axvline(instante, color="black", linestyle="--", linewidth=1.2)
        ax.set_xlim(0, T_FIN)
        ax.set_yscale("log")
        ax.set_ylim(f_min, f_max)
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(f) for f in ticks])
        ax.set_xlabel("Tiempo (s)")
        ax.set_ylabel("Frecuencia (Hz)")
    barra = fig.colorbar(imagen, ax=list(ejes.values()), shrink=0.85, pad=0.02)
    barra.set_label("Potencia Wavelet logaritmica (dB ref. 1 uV^2)", fontsize=13, fontweight="bold")
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta = carpeta_salida / f"{modalidad}_Escalograma_Potencia_Logaritmica_GENERAL.{FIG_FORMATO}"
    if GUARDAR_FIGURAS:
        fig.savefig(ruta, dpi=FIG_DPI, facecolor=fig.get_facecolor())
        print(f"   [GUARDADO] {ruta}")
    if MOSTRAR_FIGURAS:
        plt.show()
    plt.close(fig)

def analizar_modalidad(participante, modalidad):
    carpeta_datos = CARPETA_SIGNALS / participante / modalidad
    if not carpeta_datos.is_dir():
        print(f"   [OMITIDA] No existe: {carpeta_datos}")
        return
    print(f"\n{SEP}\n{participante} | {modalidad} | ESCALOGRAMA GENERAL\n{SEP}")
    ensayos, conteo = cargar_todos_los_ensayos(carpeta_datos)
    resumen = "  ".join(f"{d}={conteo[d]}" for d in sorted(conteo, key=lambda x: int(x[1:])))
    print(f"   Ensayos incluidos: {resumen}  TOTAL={ensayos.shape[0]}")
    potencia_db, tiempo = calcular_potencia_wavelet_logaritmica(ensayos)
    salida = CARPETA_SIGNALS / participante / "Escalogramas_Potencia_Logaritmica" / modalidad
    graficar_escalograma(potencia_db, tiempo, participante, modalidad, ensayos.shape[0], salida)
    del ensayos, potencia_db
    plt.close("all")
    gc.collect()

def main():
    validar_configuracion()
    participantes = obtener_participantes_activos()
    modalidades = [m.upper() for m, activo in CARPETAS_A_ANALIZAR.items() if activo]
    print(f"\n{SEP}\nESCALOGRAMAS GENERALES DE POTENCIA LOGARITMICA\nSin baseline temporal | Percentiles {LIMITE_INFERIOR_PERCENTIL:g}-{LIMITE_SUPERIOR_PERCENTIL:g}\n{SEP}")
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
        print(f"\nTiempo total: {int(horas):02d} h, {int(minutos):02d} min, {segundos:05.2f} s")
