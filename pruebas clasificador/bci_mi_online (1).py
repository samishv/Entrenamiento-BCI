# -*- coding: utf-8 -*-
"""
BCI de motor imagery en línea (Unicorn Hybrid Black, LSL).

Visor EEG + filtrado causal (mu/beta) + ERD/ERS + CSP + LDA + decisión continua.

Marcadores LSL (string) por ensayo:
  'BASE_END'                   fin del reposo previo -> define el baseline R del ensayo
  'MI_START' / 'MI_END'        inicio / fin de la ventana de imaginación (límite de tiempo del juego)
  'REST_START' / 'REST_END'    inicio / fin de una ventana de reposo (solo calibración)

Flujo:
  1) CALIBRACIÓN (sin calib_mi.pkl): guarda EEG crudo y marcadores. Botón "Entrenar" ->
     baseline de respaldo, filtros CSP y LDA con ventanas deslizantes; guarda calib_mi.pkl.
  2) ONLINE (con calib_mi.pkl):
     - BASE_END: fija R con la ventana actual (últimos VENTANA_S s).
     - MI_START: abre la ventana; desde VENTANA_S s después, cada PASO_S s calcula features
       y p(MI). Si p > umbral en K ventanas consecutivas -> publica [1, p] (el juego avanza).
     - MI_END sin éxito previo -> publica [0, p] (el personaje cae).
     Salida: stream LSL 'MI_pred' = [clase, prob_MI], un mensaje por ensayo.

Uso:  python bci_mi_online.py streamTEST --marcadores NombreStreamMarcadores
Requiere: numpy, scipy, scikit-learn, pylsl, PyQt5, pyqtgraph
"""
import sys
import time
import queue
import pickle
import argparse
import os

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
from scipy.linalg import eigh

from PyQt5 import QtWidgets, QtCore   # ANTES que pyqtgraph: fija el binding Qt
import pyqtgraph as pg
from pylsl import StreamInlet, StreamInfo, StreamOutlet, resolve_byprop

from eeg_uhb import EEGAcquisitionManager

# ─── Configuración ────────────────────────────────────────────────────────────
FS          = 250
EEG_VENTANA = 2000            # 8 s × 250 Hz (solo visualización)
EEG_REFRESCO = 50             # ms

CANALES = ['Fz', 'FC3', 'FCz', 'FC4', 'Cz', 'C3', 'C4']
INDICES = [0, 1, 2, 3, 4, 5, 7]   # 6 = NC omitido
N_CH    = len(CANALES)

BANDAS    = {'mu': (8, 12), 'beta': (13, 30)}
VENTANA_S = 1.5               # ventana de features (1-2 s); debe ser <= duración de la MI
N_WIN     = int(VENTANA_S * FS)
M_CSP     = 2                 # pares de filtros CSP por banda (-> 2*M_CSP por banda)

PASO_S     = 0.25             # cada cuánto se evalúa p(MI) en línea
UMBRAL     = 0.7              # p(MI) mínima para contar una ventana como positiva
K_CONSEC   = 3                # ventanas positivas consecutivas para decidir éxito
PASO_ENTR  = int(0.5 * FS)    # paso de las ventanas deslizantes en el entrenamiento

MK_BASE       = 'BASE_END'
MK_MI_START   = 'MI_START'
MK_MI         = 'MI_END'
MK_REST_START = 'REST_START'
MK_REST       = 'REST_END'
CALIB_FILE    = 'calib_mi.pkl'

COLORES = {'Fz': '#FF1B6B', 'FC3': '#E03884', 'FCz': '#C1559C', 'FC4': '#A273B5',
           'Cz': '#8390CE', 'C3': '#64ADE6', 'C4': '#45CAFF'}
BG_COLOR, AXIS_COLOR, GRID_COLOR = '#0d1117', '#8b949e', '#30363d'


# ─── Procesamiento (núcleo, sin GUI) ──────────────────────────────────────────
class FiltroCausal:
    """Pasabanda Butterworth SOS causal con estado: procesa solo muestras nuevas."""

    def __init__(self, n_ch, fs=FS, bandas=BANDAS, orden=4):
        self.sos = {b: butter(orden, [lo, hi], btype='band', fs=fs, output='sos')
                    for b, (lo, hi) in bandas.items()}
        self.zi = None

    def process(self, x):
        """x: (n_ch, n) -> dict banda -> (n_ch, n)."""
        if self.zi is None:  # estado en régimen estable al primer valor (evita transitorio por DC)
            self.zi = {b: sosfilt_zi(s)[:, None, :] * x[None, :, :1] for b, s in self.sos.items()}
        out = {}
        for b, s in self.sos.items():
            out[b], self.zi[b] = sosfilt(s, x, axis=-1, zi=self.zi[b])
        return out


def caracteristicas(win, R, W):
    """win: dict banda -> (n_ch, N) ya filtrado. Devuelve [ERD% (7×2), log-var CSP (4×2)]."""
    erd = [(np.mean(win[b] ** 2, axis=1) - R[b]) / R[b] * 100 for b in BANDAS]  # <0 ERD, >0 ERS
    csp = []
    for b in BANDAS:
        v = np.var(W[b].T @ win[b], axis=1)
        csp.append(np.log(v / v.sum()))
    return np.concatenate(erd + csp)


class DecisorMI:
    """Regla de decisión continua dentro de la ventana de MI (sin GUI, probable por separado)."""

    def __init__(self, umbral=UMBRAL, k=K_CONSEC, paso=PASO_S):
        self.umbral, self.k, self.paso = umbral, k, paso
        self.activo = False

    def iniciar(self, t):
        self.activo, self.decidido = True, False
        self.t_ini, self.t_eval, self.consec, self.p = t, -np.inf, 0, 0.0

    def tick(self, t_ult, prob_fn):
        """Llamar en cada refresco. Devuelve (1, p) al decidir éxito; si no, None."""
        if not self.activo or self.decidido:
            return None
        if t_ult < self.t_ini + VENTANA_S or t_ult - self.t_eval < self.paso:
            return None   # la ventana aún incluye reposo previo / no toca evaluar
        self.t_eval = t_ult
        self.p = prob_fn()
        self.consec = self.consec + 1 if self.p > self.umbral else 0
        if self.consec >= self.k:
            self.decidido = True
            return 1, self.p
        return None

    def terminar(self):
        """MI_END: devuelve (0, p) si no hubo éxito; si no, None. Cierra la ventana."""
        res = (0, self.p) if self.activo and not self.decidido else None
        self.activo = False
        return res


def entrenar(datos, ts, marcas):
    """datos: (n_ch, T) EEG crudo; ts: (T,) timestamps LSL; marcas: [(ts, nombre)].
    Ensayo = BASE_END -> (MI_START..MI_END | REST_START..REST_END). De cada ventana de
    imaginación/reposo se extraen ventanas deslizantes de VENTANA_S s (paso 0.5 s) totalmente
    dentro de la fase, todas con el baseline de su ensayo."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold, cross_val_score

    filt = FiltroCausal(datos.shape[0]).process(datos)   # mismo filtro causal que en línea
    rest, mi, bases = [], [], []
    base, ini, g = None, None, 0
    for t, nombre in sorted(marcas):
        i = int(np.searchsorted(ts, t))
        if nombre == MK_BASE:
            if i >= N_WIN:
                base = {b: np.mean(filt[b][:, i - N_WIN:i] ** 2, axis=1) for b in BANDAS}
        elif nombre in (MK_MI_START, MK_REST_START):
            ini = i
        elif nombre in (MK_MI, MK_REST) and base is not None and ini is not None:
            destino = mi if nombre == MK_MI else rest
            for e in range(ini + N_WIN, i + 1, PASO_ENTR):
                destino.append(({b: filt[b][:, e - N_WIN:e] for b in BANDAS}, base, g))
            bases.append(base)
            g += 1
            base, ini = None, None
    n_mi, n_rest = len({x[2] for x in mi}), len({x[2] for x in rest})
    if n_mi < 5 or n_rest < 5:
        raise ValueError(f'Pocos ensayos: reposo={n_rest}, MI={n_mi} (mínimo 5 c/u)')

    # Baseline de respaldo (si en línea falta BASE_END): media de los baselines de calibración
    R = {b: np.mean([bs[b] for bs in bases], axis=0) for b in BANDAS}

    # CSP por banda: eigh generalizado C_mi v = λ (C_mi + C_rest) v
    W = {}
    for b in BANDAS:
        def cov(items):
            return np.mean([(w[b] @ w[b].T) / np.trace(w[b] @ w[b].T) for w, _, _ in items], axis=0)
        C1, C2 = cov(mi), cov(rest)
        _, V = eigh(C1, C1 + C2)
        W[b] = np.hstack([V[:, :M_CSP], V[:, -M_CSP:]])

    items = rest + mi
    X = np.array([caracteristicas(w, Rt, W) for w, Rt, _ in items])   # ERD con baseline del ensayo
    y = np.array([0] * len(rest) + [1] * len(mi))
    grupos = np.array([x[2] for x in items])
    clf = make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    acc = cross_val_score(clf, X, y, groups=grupos,
                          cv=GroupKFold(n_splits=min(5, len(set(grupos))))).mean()
    print(f'[CAL] Exactitud CV por ensayo (optimista: CSP entrenado con todos los datos): {acc:.2f}')
    clf.fit(X, y)
    print(f'[CAL] Ensayos: reposo={n_rest}, MI={n_mi} | ventanas: reposo={len(rest)}, MI={len(mi)}')
    return {'R': R, 'W': W, 'clf': clf}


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
    def __init__(self, stream_name, marker_name=None, calib_path=CALIB_FILE,
                 umbral=UMBRAL, k=K_CONSEC, paso=PASO_S):
        super().__init__()
        self.stream_name = stream_name
        self.calib_path = calib_path
        self.eeg = EEGConGrafica()

        # Procesamiento en línea
        self.filtro = FiltroCausal(N_CH)                                  # mu/beta
        self.buf = {b: np.zeros((N_CH, N_WIN)) for b in BANDAS}           # ventana de features
        self.filtro_vis = FiltroCausal(N_CH, FS, {'vis': (5, 35)})        # solo visualización
        self.vis = np.zeros((N_CH, EEG_VENTANA))
        self.n_vis = 0
        self.t_ult = -np.inf                                              # timestamp última muestra
        self.R_ensayo = None                                              # baseline del ensayo actual
        self.decisor = DecisorMI(umbral, k, paso)

        # Calibración / modo
        self.calib = None
        if os.path.exists(calib_path):
            with open(calib_path, 'rb') as f:
                self.calib = pickle.load(f)
        self.modo = 'online' if self.calib else 'calibracion'
        self.raw, self.raw_ts, self.marcas, self.pend = [], [], [], []

        # Marcadores (entrada) y predicción (salida) por LSL
        self.mk_inlet = None
        res = (resolve_byprop('name', marker_name, timeout=2) if marker_name
               else resolve_byprop('type', 'Markers', timeout=2))
        if res:
            self.mk_inlet = StreamInlet(res[0])
        else:
            print('[LSL] No se encontró stream de marcadores')
        info = StreamInfo('MI_pred', 'Prediction', 2, 0, 'float32', 'mi_pred_uid')
        self.out = StreamOutlet(info)                                     # [clase, prob_MI]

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
        btn_ent = QtWidgets.QPushButton("Entrenar")
        btn_ent.setStyleSheet(estilo.format('#2EA043'))
        btn_ent.clicked.connect(self._entrenar)
        btn_det = QtWidgets.QPushButton("Detener EEG")
        btn_det.setStyleSheet(estilo.format('#E05555'))
        btn_det.clicked.connect(self.close)
        fila.addStretch(); fila.addWidget(btn_ent); fila.addWidget(btn_det); fila.addStretch()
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
        self.titulo.setText(f'EEG — {", ".join(CANALES)}   |   modo: {self.modo.upper()}')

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
            for b, y in self.filtro.process(x).items():              # features: filtro causal
                self.buf[b] = np.concatenate([self.buf[b], y], axis=1)[:, -N_WIN:]
            yv = self.filtro_vis.process(x)['vis']                   # visualización
            self.vis = np.concatenate([self.vis, yv], axis=1)[:, -EEG_VENTANA:]
            self.n_vis = min(self.n_vis + x.shape[1], EEG_VENTANA)
            self.t_ult = ts[-1]
            if self.modo == 'calibracion':
                self.raw.append(x)
                self.raw_ts.append(ts)
            self._graficar()

        if self.modo == 'online':                                    # decisión continua en la ventana
            res = self.decisor.tick(self.t_ult, self._prob)
            if res:
                self._publicar(*res)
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
            self.pend += [(ti, str(mi[0]).strip()) for mi, ti in zip(m, t)]
        # Solo se procesan marcadores cuyo EEG ya llegó (alineación por timestamp LSL)
        listos = [p for p in self.pend if p[0] <= self.t_ult]
        self.pend = [p for p in self.pend if p[0] > self.t_ult]
        for t, nombre in listos:
            if self.modo == 'calibracion':
                self.marcas.append((t, nombre))
            elif nombre == MK_BASE:      # reposo previo terminó: fija R con la ventana actual
                self.R_ensayo = {b: np.mean(self.buf[b] ** 2, axis=1) for b in BANDAS}
            elif nombre == MK_MI_START:  # abre la ventana de imaginación
                self.decisor.iniciar(t)
            elif nombre == MK_MI:        # fin de la ventana: si no hubo éxito, fallo
                res = self.decisor.terminar()
                if res:
                    self._publicar(*res)
                self.R_ensayo = None

    def _prob(self):
        R = self.R_ensayo or self.calib['R']   # respaldo: baseline de calibración
        f = caracteristicas(self.buf, R, self.calib['W'])
        return float(self.calib['clf'].predict_proba(f[None])[0, 1])

    def _publicar(self, clase, p):
        self.out.push_sample([float(clase), float(p)])
        print(f'[MI] {"EXITO" if clase else "FALLO"}  p(MI)={p:.2f}')

    # ── Calibración ──
    def _entrenar(self):
        if self.modo != 'calibracion' or not self.raw:
            print('[CAL] Solo disponible en modo calibración con datos')
            return
        try:
            datos = np.concatenate(self.raw, axis=1)
            ts = np.concatenate(self.raw_ts)
            self.calib = entrenar(datos, ts, self.marcas)
            with open(self.calib_path, 'wb') as f:
                pickle.dump(self.calib, f)
            self.modo = 'online'
            self.raw, self.raw_ts, self.marcas = [], [], []
            self._estado()
            print(f'[CAL] Guardado en {self.calib_path}')
        except Exception as e:
            print(f'[CAL] Error: {e}')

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
    ap.add_argument('--marcadores', default=None, help="nombre del stream LSL de marcadores")
    ap.add_argument('--calib', default=CALIB_FILE, help="archivo de calibración (.pkl)")
    ap.add_argument('--umbral', type=float, default=UMBRAL, help="p(MI) mínima por ventana")
    ap.add_argument('--k', type=int, default=K_CONSEC, help="ventanas consecutivas para decidir")
    ap.add_argument('--paso', type=float, default=PASO_S, help="segundos entre evaluaciones")
    args = ap.parse_args()

    app = QtWidgets.QApplication(sys.argv[:1])
    win = VentanaEEG(args.stream, args.marcadores, args.calib, args.umbral, args.k, args.paso)
    win.show()
    sys.exit(app.exec_())