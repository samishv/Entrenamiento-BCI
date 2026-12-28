# -*- coding: utf-8 -*-
"""
Cliente BCI para el juego: lanza bci_mi_online_integrated.py como proceso independiente y recibe
sus resultados por LSL (stream 'MI_pred' = [clase, prob_MI]) sin bloquear el bucle de pygame.

Uso desde el juego:
    bci = BCIProceso(script, modelo, 'streamTEST', 'Rappingu_Markers')
    bci.iniciar()                 # lanza el decodificador y el hilo que escucha MI_pred
    for clase, p in bci.resultados():   # cada frame: resultados nuevos (lista, puede estar vacía)
        ...
    bci.detener()                 # al cerrar el juego (también se llama solo con atexit)
"""
import atexit
import os
import queue
import subprocess
import sys
import threading

try:
    from pylsl import StreamInlet, resolve_byprop
except ImportError:
    StreamInlet = None
    resolve_byprop = None

NOMBRE_STREAM_PRED = 'MI_pred'


class BCIProceso:
    def __init__(self, script, modelo, stream_eeg, stream_marcadores,
                 retardo_s=0.0, umbral=None, k_consec=None, log=print, verbose=1):
        self.script = os.path.abspath(script)
        self.modelo = os.path.abspath(modelo)
        self.stream_eeg = stream_eeg
        self.stream_marcadores = stream_marcadores
        self.retardo_s = retardo_s
        self.umbral = umbral
        self.k_consec = k_consec
        self.log = log
        self.verbose = verbose
        self.proc = None
        self._cola = queue.Queue()
        self._parar = threading.Event()
        self._hilo = None

    # ── ciclo de vida ──
    def iniciar(self):
        """Lanza el decodificador (mismo intérprete de Python que el juego) y el hilo receptor.
        Devuelve False (y avisa) si no se puede iniciar; el juego decide qué hacer."""
        if StreamInlet is None:
            self.log('[BCI] pylsl no está instalado: no se puede recibir MI_pred')
            return False
        for ruta, que in ((self.script, 'script del decodificador'), (self.modelo, 'modelo .joblib')):
            if not os.path.isfile(ruta):
                self.log(f'[BCI] No se encontró el {que}: {ruta}')
                return False
        cmd = [sys.executable, '-u', self.script, self.stream_eeg,
               '--marcadores', self.stream_marcadores, '--modelo', self.modelo,
               '--retardo', str(self.retardo_s)]
        if self.umbral is not None:
            cmd += ['--umbral', str(self.umbral)]
        if self.k_consec is not None:
            cmd += ['--k', str(self.k_consec)]
        cmd += ['--verbose', str(self.verbose)]

        try:
            # cwd = carpeta del script, para que encuentre eeg_uhb
            # La salida se reenvía a la consola del juego (incluidos los errores)
            self.proc = subprocess.Popen(cmd, cwd=os.path.dirname(self.script),
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding='utf-8', errors='replace',
                                         env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        except OSError as error:
            self.log(f'[BCI] No se pudo lanzar el decodificador: {error}')
            return False
        atexit.register(self.detener)
        threading.Thread(target=self._reenviar_salida, args=(self.proc,), daemon=True).start()
        self._hilo = threading.Thread(target=self._escuchar, daemon=True)
        self._hilo.start()
        self.log(f'[BCI] Decodificador lanzado (pid {self.proc.pid})')
        return True

    def detener(self):
        self._parar.set()
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    @property
    def activo(self):
        return self.proc is not None and self.proc.poll() is None

    def _reenviar_salida(self, proc):
        for linea in proc.stdout:
            self.log(linea.rstrip())

    # ── resultados ──
    def _escuchar(self):
        """Hilo: espera a que el decodificador publique MI_pred (tarda en arrancar) y encola
        cada mensaje como (clase, p)."""
        inlet, avisado = None, False
        while not self._parar.is_set():
            if self.proc is not None and self.proc.poll() is not None and not avisado:
                self.log(f'[BCI] El decodificador terminó (código {self.proc.returncode})')
                avisado = True
            if inlet is None:
                res = resolve_byprop('name', NOMBRE_STREAM_PRED, timeout=1.0)
                if res:
                    inlet = StreamInlet(res[0])
                    self.log('[BCI] Conectado a MI_pred')
                continue
            muestra, _ = inlet.pull_sample(timeout=0.2)
            if muestra:
                self._cola.put((int(muestra[0]), float(muestra[1])))

    def resultados(self):
        """Resultados recibidos desde la última llamada: [(clase, p), ...] (clase 1 = éxito)."""
        salida = []
        while True:
            try:
                salida.append(self._cola.get_nowait())
            except queue.Empty:
                return salida

    def vaciar(self):
        self.resultados()