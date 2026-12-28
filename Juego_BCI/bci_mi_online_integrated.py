# -*- coding: utf-8 -*-
"""
BCI de motor imagery en línea (Unicorn Hybrid Black, LSL).

Visor EEG + filtrado causal 8-30 Hz + potencia mu/beta en dB + regresión logística
(cargada desde el paquete .joblib de Clasificador_MI_V4_Guardar_Modelo) + decisión continua.

Procesamiento en línea (idéntico al del entrenamiento; todo se lee del paquete .joblib):
  1) Filtro Butterworth pasabanda causal orden 3, 8-30 Hz (SOS del paquete), con estado,
     inicializado con sosfilt_zi * primera muestra de cada canal.
  2) Cada 25 muestras (100 ms) se toma la última ventana de 125 muestras (0.5 s), se multiplica
     por una Hann periódica y se calcula la FFT (NFFT=250).
  3) Potencia absoluta en dB en mu [8,12) y beta [12,30] para 7 señales:
     Fz, FC3, FCz, FC4, Cz, laplaciano contralateral, laplaciano ipsilateral (según la mano
     imaginada del participante) -> 14 características por cuadro.
  4) Historial de K=10 cuadros (1.4 s) -> z-score con la media/desviación del entrenamiento ->
     promedio sobre los 10 cuadros -> regresión logística -> P(MI).

Marcadores LSL (cada uno puede llegar como texto plano o como JSON {"event": "...", "time_s": ...},
que es el formato del juego Rappingu):
  'CLASSIFICATION_START' (o 'MI_START')  abre la ventana de clasificación
  'CHALLENGE_END'        (o 'MI_END')    la cierra (éxito o tiempo agotado, lo decide el juego)
  'LEVEL_START' / 'LEVEL_END'            cancelan cualquier ventana abierta, sin publicar nada
  (BASE_END, REST_START, REST_END, etc. ya no se usan: el modelo trabaja con potencia absoluta,
   no con ERD% respecto a una línea base; cualquier otro marcador se ignora.)

Flujo:
  - CLASSIFICATION_START: abre la ventana. La primera evaluación se hace cuando el historial completo (1.4 s)
    ya cae dentro de la ventana, es decir, 1.4 s después del marcador (más --retardo). Desde ahí se evalúa
    P(MI) en cada cuadro nuevo (cada 100 ms). Si P >= umbral en K_CONSEC cuadros consecutivos
    -> publica [1, p] (el juego avanza).
  - CHALLENGE_END sin éxito previo -> publica [0, p] (el juego ya lo resolvió por tiempo agotado).
  Salida: stream LSL 'MI_pred' = [clase, prob_MI], un mensaje por ensayo.

Uso:  python bci_mi_online_integrated.py streamTEST --marcadores Rappingu_Markers \
          --modelo modelo_mi_SK1_logreg_combinado_reducido.joblib
      (el juego lo lanza solo; ver bci_cliente.py)
Requiere: numpy, scipy, scikit-learn (misma versión que en Colab), joblib, pylsl, PyQt5, pyqtgraph
"""
import sys
import json
import queue
import argparse
from collections import deque

import joblib
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, windows

from PyQt5 import QtWidgets, QtCore   # ANTES que pyqtgraph: fija el binding Qt
import pyqtgraph as pg
from pylsl import StreamInlet, StreamInfo, StreamOutlet, resolve_byprop

from eeg_uhb import EEGAcquisitionManager

# ─── Configuración ────────────────────────────────────────────────────────────
FS          = 250
EEG_VENTANA = 2000            # 8 s × 250 Hz (solo visualización)
EEG_REFRESCO = 50             # ms

# Orden de canales EXACTO usado en el entrenamiento (el paquete lo valida)
CANALES = ['Fz', 'FC3', 'FCz', 'FC4', 'Cz', 'C3', 'C4']
INDICES = [6, 1, 2, 3, 4, 5, 7]   # 6 = NC omitido
N_CH    = len(CANALES)

K_CONSEC = 5                  # cuadros (de 100 ms) consecutivos con P>=umbral para decidir éxito
MAX_DESFASE_S = 5.0           # desfase marcador-EEG a partir del cual se asume que los relojes no coinciden

# Marcadores reconocidos (el resto se ignora)
EV_INICIO = {'CLASSIFICATION_START', 'MI_START'}
EV_CONTEO = {'CHALLENGE_START'}  # desde aquí los resultados pueden contar y publicarse
EV_FIN    = {'CHALLENGE_END', 'MI_END'}
EV_NIVEL  = {'LEVEL_START', 'LEVEL_END'}       # cancelan la ventana abierta sin publicar

COLORES = {'Fz': '#FF1B6B', 'FC3': '#E03884', 'FCz': '#C1559C', 'FC4': '#A273B5',
           'Cz': '#8390CE', 'C3': '#64ADE6', 'C4': '#45CAFF'}
BG_COLOR, AXIS_COLOR, GRID_COLOR = '#0d1117', '#8b949e', '#30363d'


def umbral_evento(valor):
    """Umbral incluido en el marcador JSON del juego, o None."""
    try:
        u = json.loads(str(valor)).get('umbral')
        return None if u is None else float(u)
    except (ValueError, AttributeError, TypeError):
        return None


# ─── Procesamiento (núcleo, sin GUI) ──────────────────────────────────────────
def cargar_paquete(ruta):
    """Carga el .joblib y valida que sea compatible con este script."""
    p = joblib.load(ruta)
    if p.get('formato') != 'modelo_mi_operativo_v1':
        raise ValueError(f"Formato de paquete no reconocido: {p.get('formato')}")
    if p['entrada']['fs'] != FS:
        raise ValueError(f"fs del modelo ({p['entrada']['fs']}) != FS ({FS})")
    if list(p['entrada']['canales']) != CANALES:
        raise ValueError(f"Canales del modelo {p['entrada']['canales']} != {CANALES}")
    if p['entrada']['bloque_muestras'] != p['espectral']['paso_muestras']:
        raise ValueError('El bloque de entrada debe coincidir con el paso espectral')
    return p


def nombre_evento(valor):
    """Nombre del evento de un marcador: JSON {"event": ...} del juego o texto plano."""
    texto = str(valor).strip()
    if texto.startswith('{'):
        try:
            return str(json.loads(texto).get('event', '')).strip()
        except ValueError:
            pass
    return texto


class FiltroCausal:
    """Pasabanda Butterworth SOS causal con estado: procesa solo muestras nuevas."""

    def __init__(self, sos):
        self.sos = np.asarray(sos)
        self.zi = None

    def process(self, x):
        """x: (n_ch, n) -> (n_ch, n)."""
        if self.zi is None:  # estado en régimen estable al primer valor (igual que en el entrenamiento)
            self.zi = sosfilt_zi(self.sos)[:, None, :] * x[None, :, :1]
        y, self.zi = sosfilt(self.sos, x, axis=-1, zi=self.zi)
        return y


def aplicar_espacial(y, mano):
    """y: (7, n) filtrada [Fz, FC3, FCz, FC4, Cz, C3, C4] -> (7, n) con laplacianos contra/ipsi."""
    c3_lap = y[5] - 0.5 * (y[1] + y[4])
    c4_lap = y[6] - 0.5 * (y[3] + y[4])
    if mano == 'derecha':
        contra, ipsi = c3_lap, c4_lap
    elif mano == 'izquierda':
        contra, ipsi = c4_lap, c3_lap
    else:
        raise ValueError(f'Mano no válida: {mano}')
    return np.concatenate([y[:5], np.stack([contra, ipsi])], axis=0)


class ExtractorMI:
    """Características en línea + P(MI) con el modelo del paquete .joblib.

    Recibe señal ya filtrada (n_ch, n) de tamaño arbitrario. Cada `paso` muestras acumuladas
    (contadas desde el inicio del stream) cierra un cuadro: ventana Hann de `nperseg` muestras ->
    FFT -> potencia dB mu/beta (14 valores). Con K cuadros en el historial se calcula P(MI)."""

    def __init__(self, paquete):
        esp = paquete['espectral']
        self.nperseg = esp['ventana_muestras']
        self.paso = esp['paso_muestras']
        self.nfft = esp['nfft']
        self.eps = esp['eps']
        self.hann = windows.hann(self.nperseg, sym=False)            # periódica, como en entrenamiento
        f = np.fft.rfftfreq(self.nfft, d=1.0 / FS)
        mu_lo, mu_hi = esp['bandas_hz']['mu']
        be_lo, be_hi = esp['bandas_hz']['beta']
        self.m_mu = (f >= mu_lo) & (f < mu_hi)                       # [8, 12)
        self.m_beta = (f >= be_lo) & (f <= be_hi)                    # [12, 30]
        self.mano = paquete['participante']['mano_imaginada']
        self.K = paquete['caracteristicas']['historial_k']
        self.modelo = paquete['modelo']
        self.media = paquete['normalizacion']['media']               # (1, 1, 14)
        self.desv = paquete['normalizacion']['desviacion']           # (1, 1, 14)
        # Duración del historial medida entre la primera y la última muestra (para comparar con MI_START)
        self.span_s = (self.nperseg + (self.K - 1) * self.paso - 1) / FS

        self.buf = np.zeros((N_CH, 0))      # últimas muestras filtradas
        self.n_total = 0                    # muestras filtradas acumuladas
        self.hist = deque(maxlen=self.K)    # últimos K vectores de 14 características
        self.frame_contado = False

    def _cuadro(self, seg):
        y = aplicar_espacial(seg, self.mano)                                   # (7, nperseg)
        espectro = np.fft.rfft(y * self.hann, n=self.nfft, axis=-1)
        potencia = (np.abs(espectro) / self.hann.sum()) ** 2
        mu = potencia[:, self.m_mu].mean(axis=-1)
        beta = potencia[:, self.m_beta].mean(axis=-1)
        return (10.0 * np.log10(np.concatenate([mu, beta]) + self.eps)).astype(np.float32)   # (14,)

    def probabilidad(self):
        """P(MI) con el historial actual (requiere K cuadros)."""
        X = np.stack(self.hist)[None]                                          # (1, K, 14)
        Xn = ((X - self.media) / self.desv).mean(axis=1)                       # promedio temporal
        return float(self.modelo.predict_proba(Xn)[0, 1])

    def procesar(self, y, ts, calcular_p):
        """y: (n_ch, n) filtrada; ts: (n,) timestamps LSL.
        Devuelve [(t_fin, p)] por cada cuadro cerrado; p es None si no se pidió o aún no hay K cuadros.
        t_fin = timestamp de la última muestra del cuadro."""
        n0, n = self.n_total, y.shape[1]
        self.buf = np.concatenate([self.buf, y], axis=1)
        self.n_total += n
        salida = []
        for c in range((n0 // self.paso + 1) * self.paso, self.n_total + 1, self.paso):
            if c < self.nperseg:
                continue
            fin = self.buf.shape[1] - (self.n_total - c)
            self.hist.append(self._cuadro(self.buf[:, fin - self.nperseg:fin]))
            p = self.probabilidad() if (calcular_p and len(self.hist) == self.K) else None
            salida.append((ts[c - n0 - 1], p))
        self.buf = self.buf[:, -self.nperseg:]
        return salida


class DecisorMI:
    """Regla de decisión continua dentro de la ventana de MI (sin GUI, probable por separado)."""

    def __init__(self, umbral, k, span_s, retardo_s=0.0):
        self.umbral, self.k, self.span_s = umbral, k, span_s
        self.retardo_s = retardo_s      # el historial debe empezar al menos este tiempo después del marcador
        self.activo = False
        self.conteo_habilitado = False
        self.decidido = False

    def iniciar(self, t):
        self.activo, self.decidido = True, False
        self.conteo_habilitado = False
        self.t_ini, self.consec, self.p = t + self.retardo_s, 0, 0.0

    def habilitar_conteo(self, t):
        """Habilita la decisión desde CHALLENGE_START. Solo exige que t_fin sea posterior."""
        if not self.activo:
            return
        self.conteo_habilitado = True
        self.t_conteo = t
        self.consec = 0
        self.decidido = False

    def cancelar(self):
        """Cierra la ventana sin publicar nada (cambio de nivel)."""
        self.activo = self.conteo_habilitado = self.decidido = False

    @property
    def evaluando(self):
        return self.activo and not self.decidido

    def actualizar(self, t_fin, p):
        """Llamar con cada cuadro nuevo. Devuelve (1, p) al decidir éxito; si no, None."""
        self.frame_contado = False 
        if not self.evaluando:
            return None
        # Opción alternativa: la ventana puede contener EEG anterior a la bandera;
        # basta con que su timestamp final sea posterior a CHALLENGE_START.
        if not self.conteo_habilitado or t_fin < self.t_conteo:
            return None
        self.frame_contado = True  
        self.p = p
        self.consec = self.consec + 1 if p >= self.umbral else 0
        if self.consec >= self.k:
            self.decidido = True
            return 1, self.p
        return None

    def terminar(self):
        """Cierra la ventana sin publicar fallos; el juego controla el tiempo agotado."""
        self.activo = False
        self.conteo_habilitado = False
        self.decidido = False
        self.consec = 0
        return None


# ─── Adquisición: solo encola muestras con su timestamp ───────────────────────
class EEGConGrafica(EEGAcquisitionManager):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grafica_queue = queue.Queue()

    def _acquisition_loop(self):
        try:
            while self.running:
                sample, timestamp = self.stream_inlet.pull_sample(timeout=0.1)
                if sample:
                    self.grafica_queue.put((sample, timestamp))
        except Exception as e:
            import logging
            logging.error(f"Acquisition error: {str(e)}")

    def _storage_loop(self):
        pass  # Lab Recorder guarda; este script no


# ─── Ventana principal ────────────────────────────────────────────────────────
class VentanaEEG(QtWidgets.QMainWindow):
    def __init__(self, stream_name, modelo_path, marker_name=None, umbral=None, k=K_CONSEC, 
                 retardo=0.0, verbose=1):
        super().__init__()
        self.stream_name = stream_name
        self.verbose = verbose
        self.eeg = EEGConGrafica()

        # Modelo y procesamiento en línea (todo viene del paquete .joblib)
        self.paquete = cargar_paquete(modelo_path)
        if self.paquete['uso'] == 'exploratorio':
            print(f"[MODELO] Aviso: {self.paquete['sujeto']} es un modelo exploratorio")
        self.filtro = FiltroCausal(self.paquete['filtro']['sos'])           # 8-30 Hz, orden 3
        self.extractor = ExtractorMI(self.paquete)
        if umbral is None:
            umbral = self.paquete['decision']['umbral']
        self.decisor = DecisorMI(umbral, k, self.extractor.span_s, retardo)
        sos_vis = butter(4, [5, 35], btype='band', fs=FS, output='sos')     # solo visualización
        self.filtro_vis = FiltroCausal(sos_vis)
        self.vis = np.zeros((N_CH, EEG_VENTANA))
        self.n_vis = 0
        self.t_ult = -np.inf                                                # timestamp última muestra
        self.pend = []
        self.aviso_reloj = False
        print(f"[MODELO] {self.paquete['sujeto']} | mano imaginada: "
              f"{self.paquete['participante']['mano_imaginada']} | umbral={umbral} | K_CONSEC={k} | retardo={retardo} s")

        # Marcadores (entrada) y predicción (salida) por LSL
        self.mk_inlet = None
        res = (resolve_byprop('name', marker_name, timeout=2) if marker_name
               else resolve_byprop('type', 'Markers', timeout=2))
        if res:
            self.mk_inlet = StreamInlet(res[0])
        else:
            print('[LSL] No se encontró stream de marcadores')
        info = StreamInfo('MI_pred', 'Prediction', 2, 0, 'float32', 'mi_pred_uid')
        self.out = StreamOutlet(info)                                       # [clase, prob_MI]

        self._build_ui()
        self.eeg.start_acquisition(stream_name=self.stream_name, save=False)

        self.timer = QtCore.QTimer()
        self.timer.setInterval(EEG_REFRESCO)
        self.timer.timeout.connect(self._actualizar)
        self.timer.start()

    # ── UI ──
    def _build_ui(self):
        self.setWindowTitle("EEG en tiempo real")
        self.setStyleSheet(f"background-color: {BG_COLOR};")
        escritorio = QtWidgets.QDesktopWidget()
        if escritorio.screenCount() > 1:
            self.setGeometry(escritorio.screenGeometry(0))
        else:
            self.showMaximized()

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 5)
        layout.setSpacing(2)

        self.titulo = QtWidgets.QLabel()
        self.titulo.setStyleSheet('color: #f0f6fc; font-size: 13px; font-weight: bold;')
        layout.addWidget(self.titulo)
        self._estado()

        self.graficas = pg.GraphicsLayoutWidget()
        self.graficas.setBackground(BG_COLOR)
        layout.addWidget(self.graficas)

        fila = QtWidgets.QHBoxLayout()
        estilo = ('background-color: {}; color: white; font-size: 13px; font-weight: bold; '
                  'padding: 6px 16px; border: none;')
        btn_det = QtWidgets.QPushButton("Detener EEG")
        btn_det.setStyleSheet(estilo.format('#E05555'))
        btn_det.clicked.connect(self.close)
        fila.addStretch(); fila.addWidget(btn_det); fila.addStretch()
        layout.addLayout(fila)

        self.curvas = {}
        ultimo = None
        for i, nombre in enumerate(CANALES):
            p = self.graficas.addPlot(row=i, col=0)
            p.setMenuEnabled(False)
            p.hideButtons()
            p.setXRange(0, 8.0, padding=0)
            p.getAxis('left').setTextPen(color=COLORES[nombre])
            p.getAxis('left').setLabel(nombre, color=COLORES[nombre], size='15pt')
            p.getAxis('bottom').setTextPen(AXIS_COLOR)
            p.getAxis('left').setPen(color=COLORES[nombre], width=1)
            p.getAxis('bottom').setPen(GRID_COLOR)
            p.showGrid(x=False, y=True, alpha=0.15)
            if i < N_CH - 1:
                p.hideAxis('bottom')
            else:
                p.getAxis('bottom').setLabel('Tiempo (s)', color=AXIS_COLOR, size='10pt')
            if ultimo:
                p.setXLink(ultimo)
            ultimo = p
            self.curvas[nombre] = (p.plot(pen=pg.mkPen(color=COLORES[nombre], width=1)), p)

    def _estado(self):
        self.titulo.setText(f'EEG — {", ".join(CANALES)}   |   modelo: {self.paquete["sujeto"]} '
                            f'({self.paquete["participante"]["mano_imaginada"]})   |   modo: ONLINE')

    # ── Bucle principal ──
    def _actualizar(self):
        muestras, tss = [], []
        while True:
            try:
                s, t = self.eeg.grafica_queue.get_nowait()
            except queue.Empty:
                break
            muestras.append(s)
            tss.append(t)

        if muestras:
            x = np.asarray(muestras, dtype=float)[:, INDICES].T      # (7, n)
            ts = np.asarray(tss)
            y = self.filtro.process(x)                               # filtro causal 8-30 Hz (modelo)
            for t_fin, p in self.extractor.procesar(y, ts, self.decisor.evaluando):
                if p is not None:
                    # Imprimir P(MI) cada 0.1 s desde CLASSIFICATION_START.
                    # Antes de WAITING solo se informa; no se cuenta ni se publica.
                    supera_umbral = p >= self.decisor.umbral
                    estado = ("CONTANDO" if self.decisor.conteo_habilitado
                              else "SOLO CLASIFICANDO")
                    if self.verbose >= 2:
                        print(
                            f'[MI ONLINE] p(MI)={p:.4f} | '
                            f'umbral={self.decisor.umbral:.4f} | '
                            f'MI={supera_umbral} | {estado}',
                            flush=True,
                        )

                    # El decisor solo cuenta y publica después de CHALLENGE_START,
                    # que corresponde al estado WAITING del juego.
                    res = self.decisor.actualizar(t_fin, p)
                    if self.decisor.frame_contado:                                   # <-- NUEVO
                        self.out.push_sample([2.0 if supera_umbral else 3.0, float(p)])  # 2 = TRUE, 3 = FALSE
                    if res:
                        self._publicar(*res)
            yv = self.filtro_vis.process(x)                          # visualización
            self.vis = np.concatenate([self.vis, yv], axis=1)[:, -EEG_VENTANA:]
            self.n_vis = min(self.n_vis + x.shape[1], EEG_VENTANA)
            self.t_ult = ts[-1]
            self._graficar()

        self._procesar_marcadores()

    def _graficar(self):
        n = self.n_vis
        x = np.linspace(max(0, 8.0 - n / FS), 8.0, n)
        for k, nombre in enumerate(CANALES):
            y = self.vis[k, -n:]
            curva, p = self.curvas[nombre]
            curva.setData(x, y)
            p5, p95 = np.percentile(y, [5, 95])
            margin = (p95 - p5) * 0.2 or 1
            p.setYRange(p5 - margin, p95 + margin, padding=0)

    # ── Marcadores ──
    def _procesar_marcadores(self):
        if self.mk_inlet:
            m, t = self.mk_inlet.pull_chunk(timeout=0.0)
            for mi, ti in zip(m, t):
                # Si el reloj del EEG no coincide con el del juego, el marcador nunca se
                # alcanzaría: se alinea con la última muestra recibida.
                if np.isfinite(self.t_ult) and abs(ti - self.t_ult) > MAX_DESFASE_S:
                    if not self.aviso_reloj:
                        print(f'[LSL] Aviso: relojes desfasados {ti - self.t_ult:.1f} s entre marcadores y EEG; '
                              'se alinea por llegada', flush=True)
                        self.aviso_reloj = True
                    ti = self.t_ult
                self.pend.append((ti, nombre_evento(mi[0]), umbral_evento(mi[0])))
        # Solo se procesan marcadores cuyo EEG ya llegó (alineación por timestamp LSL)
        listos = [p for p in self.pend if p[0] <= self.t_ult]
        self.pend = [p for p in self.pend if p[0] > self.t_ult]
        for t, nombre, umbral in listos:
            # Diagnóstico visible para confirmar qué marcador procesa este proceso.
            if self.verbose >= 2:
                print(f'[MI MARKER] recibido={nombre!r}', flush=True)

            if umbral is not None and umbral != self.decisor.umbral:
                self.decisor.umbral = umbral      # umbral del nivel actual
                print(f'[MI] Umbral actualizado: {umbral}', flush=True)

            if nombre in EV_INICIO:      # activa cálculo e impresión cada 0.1 s
                self.decisor.iniciar(t)
                print('[MI] Clasificación activada | SOLO CLASIFICANDO', flush=True)
            elif nombre in EV_CONTEO:    # CHALLENGE_START: el juego ya está en WAITING
                self.decisor.habilitar_conteo(t)
                if self.decisor.conteo_habilitado:
                    if self.verbose >= 1:
                        print(f'[MI] CHALLENGE_START procesado | CONTANDO 0/{self.decisor.k}', flush=True)
                else:
                    print('[MI] CHALLENGE_START ignorado: clasificación no activa', flush=True)
            elif nombre in EV_FIN:       # cierra sin publicar clase 0
                self.decisor.terminar()
            elif nombre in EV_NIVEL:     # descarta cualquier ventana abierta
                self.decisor.cancelar()

    def _publicar(self, clase, p):
        self.out.push_sample([float(clase), float(p)])
        if self.verbose >= 1:
            print(f'[MI] {"EXITO" if clase else "FALLO"}  p(MI)={p:.2f}')

    def closeEvent(self, event):
        self.timer.stop()
        try:
            self.eeg.stop_acquisition()
        except Exception as e:
            print(f"[EEG] Error al detener adquisición: {e}")
        event.accept()


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stream', nargs='?', default='streamTEST', help="stream LSL del EEG")
    ap.add_argument('--modelo', required=True, help="paquete .joblib del participante")
    ap.add_argument('--marcadores', default=None, help="nombre del stream LSL de marcadores")
    ap.add_argument('--umbral', type=float, default=None,
                    help="P(MI) mínima por cuadro (por defecto, el umbral guardado en el paquete)")
    ap.add_argument('--k', type=int, default=K_CONSEC, help="cuadros consecutivos para decidir")
    ap.add_argument('--retardo', type=float, default=0.0,
                    help="s tras el marcador de inicio antes de que el historial pueda empezar a evaluarse")
    ap.add_argument('--verbose', type=int, choices=[0, 1, 2], default=1,
                    help='0=silencioso, 1=eventos importantes, 2=debug completo')
    args = ap.parse_args()

    app = QtWidgets.QApplication(sys.argv[:1])
    win = VentanaEEG(args.stream, args.modelo, args.marcadores, args.umbral, args.k, args.retardo, args.verbose)
    win.show()
    sys.exit(app.exec_())