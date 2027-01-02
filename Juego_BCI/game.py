import os
import sys
import csv
import unicodedata
import future
import pygame
import asyncio
import threading
import math
import time
import array
import json
from datetime import datetime

try:
    from pylsl import StreamInfo, StreamOutlet, local_clock
except ImportError:
    StreamInfo = StreamOutlet = None
    local_clock = None
from bleak import BleakClient, BleakScanner

from scripts.utils import load_images, Animation
from scripts.entities import Player
from scripts.tilemap import Tilemap
from menu import MainMenu, ConfigMenu, LevelsMenu, LeaderboardMenu
from bci_cliente import BCIProceso

# =============================================================================
# CONFIGURACIÓN EXTERNA MODIFICABLE
# =============================================================================

ENTORNO = "vscode"   # "vscode" | "spyder"
MONITOR = 1
VIB_CURVA = 5.0   # 0 = lineal; mayor = más plano al inicio y más brusco al final

if ENTORNO == "vscode":
    try:
        _CARPETA_JUEGO = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        _CARPETA_JUEGO = os.path.abspath(os.path.join(os.getcwd(), "Juego"))
    os.chdir(_CARPETA_JUEGO)             
    if _CARPETA_JUEGO not in sys.path:       
        sys.path.insert(0, _CARPETA_JUEGO)

if sys.platform == "win32":
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

os.environ.pop("SDL_VIDEO_WINDOW_POS", None)
os.environ.pop("SDL_VIDEO_CENTERED", None)

# =============================================================================
# CONFIGURACIÓN INTERNA MODIFICABLE
# =============================================================================

# ===== JUGABILIDAD =====
AUTO_SPEED = 10                                                 # Velocidad del autorun (px por frame) ERA 2
FAIL_RETURN_SPEED = 1                                           # Velocidad del autorun mientras el jugador se recupera de un fallo ERA 1.2
TOTAL_CHALLENGES = 1                                            # Cantidad de desafíos (globos) por nivel
FIRST_STOP_TILE = 38                                            # Tile donde se detiene el jugador en el primer desafío
CHALLENGE_SPACING_TILES = 60                                    # Distancia (en tiles) entre un desafío y el siguiente
MAX_PRESSES = 1                                                 # Pulsaciones necesarias para reventar un globo
MAX_LIVES = 3                                                   # Vidas por partida
MAX_SCORE_PER_CHALLENGE = math.ceil(1000 / TOTAL_CHALLENGES)    # Puntos máximos por desafío (bajan conforme pasa el tiempo)
FPS = 60                                                        # Cuadros por segundo del juego

# ===== TIEMPO PARA PULSAR (segundos) =====
# Ajustes editables por nivel: segundos por desafio y probabilidad minima de MI.
LEVEL_SETTINGS = {
    1: {"time_limit": 10, "bci_umbral": 0.75},
    2: {"time_limit": 9,  "bci_umbral": 0.78},
    3: {"time_limit": 8,  "bci_umbral": 0.81},
    4: {"time_limit": 7,  "bci_umbral": 0.84},
    5: {"time_limit": 6,  "bci_umbral": 0.87},
    6: {"time_limit": 5,  "bci_umbral": 0.90},
}

# ===== COLORES DEL JUGADOR =====
PLAYER_COLOR_PALETTES = {
    "ORIGINAL":   ((177, 212, 128), (128, 184, 120), (101, 141, 120)),
    "MENTA":      ((181, 244, 187), (173, 235, 179), (159, 220, 165)),
    "VERDE":      ((0, 138, 63), (0, 119, 50), (0, 100, 38)),
    "TURQUESA":   ((88,  222, 217), (72,  209, 204), (55,  196, 192)),
    "CELESTE":    ((150, 228, 255), (144, 220, 247), (138, 212, 238)),
    "AZUL":       ((75,  153, 255), (30,  144, 255), (0,   135, 243)),
    "INDIGO":     ((95,  107, 243), (85,  100, 235), (75,  93,  227)),
    "MORADO":     ((148, 100, 255), (139, 92,  246), (130, 84,  237)),
    "BUGAMBILIA": ((218, 93, 230), (202, 75, 214), (184, 58, 196)),
    "CAFE":       ((153, 106, 100), (145, 99,  93),  (137, 92,  86)),
    "NEGRO":      ((39,  39,  39),  (31,  31,  31),  (25,  25,  25)),
    "GRIS":       ((188, 195, 197), (176, 183, 185), (164, 171, 173)),
    #"BLANCO":     ((248, 248, 255), (240, 240, 248), (232, 232, 240)),
    #"BEIGE":      ((255, 255, 240), (253, 245, 230), (243, 235, 220)),
    "GUINDA":     ((112, 43,  75),  (104, 36,  68),  (96,  29,  61)),
    "ROJO":       ((204, 29,  85),  (195, 11,  78),  (184, 0,   72)),
    "ROSA":       ((255, 194, 221), (255, 174, 212), (241, 161, 199)),
    "SALMON":     ((243, 161, 150), (231, 150, 139), (219, 139, 128)),
    "NARANJA":    ((255, 182, 87),  (255, 165, 0),   (239, 154, 0)),
    "AMARILLO":   ((245, 230, 0), (225, 210, 0), (205, 190, 0)),
    "LIMA":       ((201, 255, 118), (173, 255, 47),  (157, 239, 21)),
}

# ===== FONDO PARALLAX =====
PARALLAX_LAYER_SPEEDS = [0.05, 0.15, 0.25, 0.35]   # Factor de velocidad de cada capa móvil (01 a 04)
# PARALLAX_BASE_SPEED = 10.0                   # Velocidad base del fondo (px/s)
# PARALLAX_ACCEL = 50.0                        # Aceleración al arrancar
# PARALLAX_DECEL = 50.0                       # Desaceleración al detenerse

# ===== FADES (HUD / PANTALLA FINAL / MENSAJES), en segundos =====
FADE_HEARTS_IN_DURATION = 0.5
FADE_HEARTS_OUT_DURATION = 0.25
FADE_END_TITLE_DURATION = 1.0
FADE_MSG_DURATION = 0.5
# Niveles que utilizan letras blancas en TODA la pantalla final (WIN / GAME OVER).
END_SCREEN_WHITE_TEXT_LEVELS = (3, 5, 6)

# ===== ANIMACIÓN DE LA MANO (cierre y apertura de puño) =====
# Secuencia: [espera inicial] -> cierra -> [mano cerrada] -> abre -> [intervalo] -> repite
HAND_START_DELAY_S = 1.0           # Tiempo entre el beep (llegada al desafío) y el inicio de la primera animación (mano abierta visible)
HAND_FRAME_DURATION_S = 0.1        # Tiempo entre frames durante el cierre y la apertura
HAND_CLOSED_HOLD_S = 10.0            # Tiempo que la mano permanece cerrada
HAND_REPEAT_INTERVAL_S = 1.0        # Tiempo entre que termina una animación (mano abierta) y empieza la siguiente
HAND_CLOSED_FIRST_FRAME = 6         # Primer frame con la mano completamente cerrada (se cuenta desde 1)
HAND_CLOSED_LAST_FRAME = 9          # Último frame con la mano completamente cerrada (se cuenta desde 1)

# ===== MENSAJES DE PROGRESO =====
PROGRESS_MSG_INTERVALS = [                                              # Pantallas de Score actual y globos restantes
    (0, 18) if i == 0 else (60 + (i - 1) * 60, 78 + (i - 1) * 60)
    for i in range(TOTAL_CHALLENGES)
]

# ===== BLUETOOTH (ESP32) =====
DEVICE_NAME = "ESP32-DRV2605"
CHAR_WRITE_UUID = "abcd1234-ab12-cd34-ef56-abcdef123456"
CHAR_NOTIFY_UUID = "abcd1234-ab12-cd34-ef56-abcdef123457"
INTENSIDAD_ARIADNE = 50            # Intensidad de la vibración
DELAY_ARIADNE = 200                 # Duración / retardo de la vibración (ms)
BLE_SCAN_TIMEOUT = 10               # Segundos buscando el dispositivo
VIB_INT_MIN = 25          # intensidad con 1 TRUE acumulado
VIB_INT_MAX = 120         # intensidad con K_CONSEC TRUEs acumulados
VIB_FRAME_MS = 160        # duración de cada pulso (un cuadro = 100 ms)

# ===== CRONÓMETRO DE ETAPAS (CONSOLA) =====
STAGE_TIMER_PRINT = False            # Imprime en consola la duración de cada etapa (solo al terminar cada una)
STAGE_BASELINE_END = "HIDDEN"       # "HIDDEN": el baseline termina cuando el cuadro negro ya desapareció por completo
                                    # "FADING_OUT": termina cuando el cuadro empieza a desvanecerse

# ===== MARCADORES LSL PARA SINCRONIZACION EEG =====
LSL_MARKERS_ENABLED = True
LSL_MARKERS_PRINT = False             # True: muestra banderas en consola; False: las envia sin imprimir
LSL_MARKER_STREAM_NAME = "Rappingu_Markers"
LSL_MARKER_STREAM_TYPE = "Markers"
LSL_MARKER_SOURCE_ID = "rappingu-game-markers-v1"

# ===== INTEGRACIÓN BCI (decodificador de imaginación motora) =====
# El juego lanza bci_mi_online_integrated.py como proceso independiente, le envía los marcadores
# (LEVEL_START, CLASSIFICATION_START, CHALLENGE_END, LEVEL_END) y recibe su resultado por LSL ('MI_pred').
# El EEG (stream BCI_EEG_STREAM) llega directamente del Unicorn, no pasa por el juego.
USAR_BCI = False                     # True: el globo revienta con la clasificación exitosa; False: con la tecla ESPACIO (modo original)
BCI_SCRIPT = "bci_mi_online_integrated.py"                                   # ruta absoluta, o relativa a la carpeta del juego
# BCI_MODELO = os.path.join("modelos", r"C:\Users\lipsp\Documents\GitHub\Entrenamiento-BCI\Protocolo ERD_ERS\modelos_mi_finales\modelo_mi_SV3_logreg_combinado_reducido.joblib")   # paquete .joblib del participante
BCI_MODELO = os.path.join("modelos", r"D:\luiso\Documentos\Luis\UPIITA\TT\Entrenamiento-BCI\Protocolo ERD_ERS\modelos_mi_finales\modelo_mi_SV3_logreg_combinado_reducido.joblib")
BCI_EEG_STREAM = "streamTEST"       # nombre del stream LSL del Unicorn
BCI_RETARDO_INICIO_S = 0.0          # s tras CLASSIFICATION_START antes de evaluar (ese marcador cae ~4.8 s antes del beep de la tarea)
CHALLENGE_START_MARKER_DELAY_S = 1.0  # Segundos tras el beep para enviar CHALLENGE_START
BCI_UMBRAL = LEVEL_SETTINGS[1]["bci_umbral"]  # Valor inicial; cada nivel usa LEVEL_SETTINGS
BCI_K_CONSEC = 8                    # 5 cuadros consecutivos de 100 ms para validar MI
BCI_PRINT = True                    # Muestra en consola los resultados recibidos del decodificador
BCI_VERBOSE = 2

# ===== BEEP DE INICIO DE TAREA =====
BEEP_ENABLED = True
BEEP_FREQ_HZ = 700                  # Frecuencia del tono (Hz)
BEEP_DURATION_S = 0.3               # Duración del tono (s)
BEEP_VOLUME = 0.6                   # 0.0 a 1.0 (volumen dentro de la app; el volumen del sistema también influye)
BEEP_FADE_S = 0.005                 # Rampa de entrada/salida para evitar "clics" (s)
BEEP_SAMPLE_RATE = 44100            # Hz
BEEP_AUDIO_DEVICE = None            # None = salida de audio predeterminada del sistema (recomendado, no hay que elegir nada)
                                    # Para forzar otra salida: nombre exacto del dispositivo (str)

# ===== GUARDADO DE RESULTADOS =====
# ===== DIARIO NARRATIVO =====
# Duraciones independientes de las transiciones del diario (segundos).
JOURNAL_FADE_TO_BLACK_S = 0.7    # Pantalla de victoria -> negro
JOURNAL_FADE_TO_IMAGE_S = 0.7    # Negro -> imagen narrativa
JOURNAL_FADE_EXIT_S = 0.7        # Imagen narrativa -> negro
JOURNAL_FADE_TO_MENU_S = 0.7     # Negro -> menu principal
JOURNAL_WINS_REQUIRED = 5
JOURNAL_FOLDER = os.path.join("data", "images", "journal")
JOURNAL_NOTICE_TITLE = "IMAGEN DESBLOQUEADA"
JOURNAL_NOTICE_COLOR = (0, 0, 0)
JOURNAL_NOTICE_ALPHA = 100            # Fondo negro semitransparente (0-255)
JOURNAL_NOTICE_BORDER_COLOR = (255, 255, 255)
JOURNAL_NOTICE_BORDER_ALPHA_MIN = 20  # Borde tenue
JOURNAL_NOTICE_BORDER_ALPHA_MAX = 250 # Borde brillante
JOURNAL_NOTICE_BLINK_PERIOD_S = 1   # Segundos por ciclo completo
JOURNAL_NOTICE_BORDER_WIDTH = 2
JOURNAL_NOTICE_BORDER_RADIUS = 0      # Esquinas rectas, estilo pixel art
JOURNAL_NOTICE_RECT = (190, 235, 240, 30)  # x, y, ancho, alto; suelo y esquina derecha
JOURNAL_NOTICE_TEXT_SCALE = 1.0

SCORES_FOLDER_NAME = "scores"
SCORES_FILE_NAME = "historial_partidas_test.csv"
# SCORES_FILE_NAME = "historial_partidas_entrenamientos.csv"

SCORES_HEADERS = [
    "Fecha",
    "Hora",
    "Nickname",
    "Nivel",
    "Resultado",
    "Globos rotos",
    "Puntuación",
    "ARIADNE",
    "Modo",
    "Color",
]


class Game:
    # ===== ESTADOS DEL JUEGO =====
    RUNNING = 0
    WAITING = 1
    RESOLVED = 2
    FAILED = 3
    GAME_OVER = 5
    WIN = 6

    def __init__(self):
        pygame.init()
        self._init_beep()
        self.running, self.playing = True, False
        pygame.display.set_caption("Interfaz Gamificada ONLINE - Rappingu")
        
        window_icon_path = os.path.join("data","images","menu","icon_window.png")
        window_icon = pygame.image.load(window_icon_path)
        window_icon = pygame.transform.smoothscale(window_icon, (64, 64))
        pygame.display.set_icon(window_icon)

        # ===== VENTANA Y PANTALLA =====
        self.base_size = (480, 270)
        self.display = pygame.Surface(self.base_size)

        self.window_size = (1280, 720)
        self.fullscreen = False
        n_monitores = pygame.display.get_num_displays()
        self.monitor = MONITOR if 0 <= MONITOR < n_monitores else 0
        if self.monitor != MONITOR:
            print(f"[pantalla] MONITOR={MONITOR} no existe ({n_monitores} detectado(s)); se usa el 0")
        self.screen = pygame.display.set_mode(self.window_size, pygame.SCALED, display=self.monitor)

        # ===== FONDO DEL MENÚ =====
        menu_bg_path = os.path.join("data", "images", "background", "menu_b", "1.png")
        self.menu_bg = pygame.image.load(menu_bg_path).convert_alpha()
        self.menu_bg = pygame.transform.scale(self.menu_bg, self.base_size)

        self._recalc_scaling()
        self.clock = pygame.time.Clock()

        # ===== MENÚS =====
        self.main_menu = MainMenu(self)
        self.config_menu = ConfigMenu(self)
        self.levels_menu = LevelsMenu(self)
        self.leaderboard_menu = LeaderboardMenu(self)
        self.curr_menu = self.main_menu
        self.selected_level = 1

        # ===== TECLAS E INPUT DE TEXTO (MENÚ CONFIG) =====
        self.reset_keys()

        # ===== MODO DE MANO =====
        self.hand_mode = "SIN MANO"

        # ===== PERSONALIZACIÓN DE COLOR DEL JUGADOR =====
        self.player_color_names = list(PLAYER_COLOR_PALETTES)
        self.player_color_index = 0
        self.player_color = self.player_color_names[self.player_color_index]

        # ===== ASSETS =====
        self.original_player_images = {
            "run": load_images("entities/player/walk"),
            "idle": load_images("entities/player/idle"),
            "jump": load_images("entities/player/dive"),
        }

        self.assets = {
            "hand": load_images(self._get_hand_folder()),
            "heart": load_images("entities/heart"),
            "clock": load_images("entities/clock"),
            "solidwater": load_images("tiles/solidwater"),
            "balloon": load_images("entities/balloon/states"),
            "balloon/pop": load_images("entities/balloon/pop"),
            "player/frozen": Animation(load_images("entities/player/frozen"), img_dur=16),
            "player/damage": Animation(load_images("entities/player/damage"), img_dur=5),
        }
        self.apply_player_color()

        # ===== CORAZONES REESCALADOS =====
        self.heart_small = []
        for img in self.assets["heart"]:
            w, h = img.get_size()
            self.heart_small.append(pygame.transform.scale(img, (w // 2, h // 2)))

        self.clock_frames = self.assets["clock"]

        # ===== BLE =====
        self.bluetooth_enabled = False
        self.ble_client = None
        self.ble_loop = None
        self.ble_thread = None
        self._vib_consec = 0

        # Estados visibles desde el menú
        self.ble_status = "OFF"       # OFF, CONNECTING, CONNECTED, ERROR
        self.ble_error = None

        # Evita lanzar varios hilos simultáneamente
        self.ble_lock = threading.Lock()

        # ===== MARCADORES LSL =====
        self.marker_outlet = None
        self._level_end_marker_sent = False
        self._init_marker_stream()

        # ===== BCI (proceso independiente) =====
        self.bci = None

        # ===== BITMAP FONT =====
        self._font_metrics_cache = {}
        self.bitmap_charset = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789$¤+-*=%”’#@&_(),.;:?|{}<>[]§^~© "
        self.bitmap_spacing = 1
        self.bitmap_font = self.load_numbered_bitmap_font("data/fonts", self.bitmap_charset, start_index=1)
        self.bitmap_font_white = self.recolor_bitmap_font(self.bitmap_font, (255, 255, 255))

        self.bitmap_spacing_big = self.bitmap_spacing * self.BITMAP_SCALE_BIG
        self.bitmap_spacing_mid = self.bitmap_spacing * self.BITMAP_SCALE_MID
        self.bitmap_spacing_chibi = self.bitmap_spacing * self.BITMAP_SCALE_CHIBI
        self.bitmap_font_big = self._scale_font(self.bitmap_font, self.BITMAP_SCALE_BIG)
        self.bitmap_font_mid = self._scale_font(self.bitmap_font, self.BITMAP_SCALE_MID)
        self._end_font_big_white = self._scale_font(self.bitmap_font_white, self.BITMAP_SCALE_BIG)
        self._end_font_mid_white = self._scale_font(self.bitmap_font_white, self.BITMAP_SCALE_MID)
        self.bitmap_font_chibi = self._scale_font(self.bitmap_font, self.BITMAP_SCALE_CHIBI)
        self.bitmap_font_white_chibi = self._scale_font(self.bitmap_font_white, self.BITMAP_SCALE_CHIBI_2)

        # ===== GAMER TAG (lo asigna el menú de configuración) =====
        self.gamer_tag = ""

        # ===== ESTADO INICIAL DEL NIVEL 1 (mundo, jugador, retos, HUD) =====
        self.reset_level(1)

        # El decodificador (ventana de adquisición) se abre junto con el juego.
        # Va aquí porque necesita el stream de marcadores y el umbral del nivel 1.
        self._init_bci()

    # =========================================================================
    # VENTANA Y ESCALADO
    # =========================================================================
    def _recalc_scaling(self):
        sw, sh = self.screen.get_size()
        bw, bh = self.base_size
        scale = min(sw / bw, sh / bh)
        dw, dh = int(bw * scale), int(bh * scale)
        self.blit_size = (dw, dh)
        self.blit_offset = ((sw - dw) // 2, (sh - dh) // 2)

    def _toggle_fullscreen(self):
        # Con pygame.SCALED, toggle_fullscreen cambia el modo SIN recrear la
        # ventana ni cambiar la resolucion del monitor (pantalla completa a
        # tamano de escritorio): no mueve otras ventanas y no pierde el foco.
        # El juego sigue dibujando sobre "screen" de window_size y SDL lo
        # escala con barras negras.
        pygame.display.toggle_fullscreen()
        self.fullscreen = not self.fullscreen
        self.screen = pygame.display.get_surface()
        self._recalc_scaling()

    def _present_frame(self):
    
        self.screen.fill((0, 0, 0))
    
        # Renderizado habitual del videojuego.
        scaled = pygame.transform.scale(
            self.display,
            self.blit_size
        )
    
        self.screen.blit(
            scaled,
            self.blit_offset
        )
    
        # Dibujar la tarjeta en alta resolución.
        if (
            self.journal_open
            and self.journal_phase in (
                "ENTER_REVEAL",
                "VIEW",
                "EXIT_DARK"
            )
            and self.journal_image is not None
        ):
            self._draw_journal_image()
    
            # Mantener las transiciones sobre la tarjeta.
            if self.journal_phase != "VIEW":
    
                durations = {
                    "ENTER_REVEAL": JOURNAL_FADE_TO_IMAGE_S,
                    "EXIT_DARK": JOURNAL_FADE_EXIT_S
                }
    
                duration = max(
                    0.001,
                    durations[self.journal_phase]
                )
    
                elapsed = (
                    pygame.time.get_ticks()
                    - self.journal_phase_start_ms
                ) / 1000.0
    
                progress = min(
                    1.0,
                    max(0.0, elapsed / duration)
                )
    
                eased = progress * progress * (
                    3.0 - 2.0 * progress
                )
    
                if self.journal_phase == "ENTER_REVEAL":
                    opacity = round(255 * (1.0 - eased))
                else:
                    opacity = round(255 * eased)
    
                if opacity:
                    veil = pygame.Surface(
                        self.screen.get_size(),
                        pygame.SRCALPHA
                    )
    
                    veil.fill((0, 0, 0, opacity))
                    self.screen.blit(veil, (0, 0))
    
        pygame.display.update()
        self.clock.tick(FPS)

    # =========================================================================
    # FUENTE BITMAP
    # =========================================================================
    BITMAP_SCALE_BIG = 5
    BITMAP_SCALE_MID = 2.3
    BITMAP_SCALE_CHIBI = 0.8
    BITMAP_SCALE_CHIBI_2 = 0.7
    
    # # =============================================================
    # # MÉTRICAS VERTICALES DE LA FUENTE BITMAP
    # # =============================================================
    # BITMAP_REFERENCE_HEIGHT = 12
    # BITMAP_LOWERCASE_OFFSET = 3
    # BITMAP_ASCENDERS = "bdfhiklt"
    # BITMAP_DESCENDERS = "gjpqy"
    
    # =============================================================
    # MÉTRICAS ESTANDARIZADAS DE LA FUENTE BITMAP
    # =============================================================
    BITMAP_CELL_HEIGHT = 16
    BITMAP_CAP_HEIGHT = 12
    BITMAP_BASELINE = 12
    BITMAP_DESCENDERS = "gjpqy"
    BITMAP_BOTTOM_SYMBOLS = "_.,"
    BITMAP_TOP_SYMBOLS = "”’^"
    BITMAP_FULL_HEIGHT_SYMBOLS = "{}[]§@$"
    
    def _get_normalized_glyph_y(self, ch, glyph):
        glyph_height = glyph.get_height()
    
        # =========================================================
        # ESPACIO
        # =========================================================
        if ch == " ":
            return 0
    
        # =========================================================
        # MAYÚSCULAS Y NÚMEROS
        # =========================================================
        # Se alinean desde la parte superior.
        if ch.isupper() or ch.isdigit():
            return 0
    
        # =========================================================
        # MINÚSCULAS
        # =========================================================
        if ch.islower():
    
            # Las letras con ascendentes utilizan toda su altura
            # y comienzan en la parte superior.
            if ch in "bdfhiklt":
                return 0
    
            # Los descendentes conservan el cuerpo de la letra
            # a la altura de las demás minúsculas y sobresalen abajo.
            if ch in self.BITMAP_DESCENDERS:
                return 3
    
            # Las minúsculas normales terminan en la línea base.
            return self.BITMAP_BASELINE - glyph_height
    
        # =========================================================
        # PUNTUACIÓN INFERIOR
        # =========================================================
        if ch in self.BITMAP_BOTTOM_SYMBOLS:
    
            # El guion bajo ocupa la última fila de la línea principal.
            if ch == "_":
                return self.BITMAP_BASELINE - 1
    
            # El punto y la coma terminan en la línea base.
            return self.BITMAP_BASELINE - glyph_height
    
        # =========================================================
        # COMILLAS Y SÍMBOLOS SUPERIORES
        # =========================================================
        if ch in self.BITMAP_TOP_SYMBOLS:
            return 0
    
        # =========================================================
        # CARACTERES MÁS ALTOS QUE 12 PX
        # =========================================================
        if ch in self.BITMAP_FULL_HEIGHT_SYMBOLS:
            return max(
                0,
                (self.BITMAP_CELL_HEIGHT - glyph_height) // 2,
            )
    
        # =========================================================
        # RESTO DE LOS SÍMBOLOS
        # =========================================================
        # +, -, =, ¤, *, %, #, &, :, ;, ?, |, <, >, ~, ©...
        # se centran automáticamente dentro de la altura de 12 px.
        return max(
            0,
            (self.BITMAP_CAP_HEIGHT - glyph_height) // 2,
        )

    def _normalize_bitmap_glyph(self, ch, glyph):
        """
        Coloca un carácter dentro de una superficie transparente
        con una altura común de 16 px.
    
        Se conserva el ancho original del carácter.
        """
    
        cell_width = max(1, glyph.get_width())
    
        normalized = pygame.Surface(
            (
                cell_width,
                self.BITMAP_CELL_HEIGHT,
            ),
            pygame.SRCALPHA,
        )
    
        glyph_y = self._get_normalized_glyph_y(
            ch,
            glyph,
        )
    
        normalized.blit(
            glyph,
            (
                0,
                glyph_y,
            ),
        )
    
        return normalized.convert_alpha()

    def load_numbered_bitmap_font(
        self,
        folder,
        charset,
        start_index=1,
    ):
        """
        Carga los caracteres numerados y los normaliza dentro
        de una celda vertical común.
    
        Todos los caracteres resultantes tienen 16 px de alto,
        aunque conservan su ancho original.
        """
    
        font = {}
    
        for i, ch in enumerate(charset):
            file_number = start_index + i
    
            path = os.path.join(
                folder,
                f"{file_number:02d}.png",
            )
    
            try:
                original_glyph = pygame.image.load(
                    path,
                ).convert_alpha()
    
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"No se encontró {path}. "
                    f"Revisa que existan los archivos de la fuente."
                )
    
            font[ch] = self._normalize_bitmap_glyph(
                ch,
                original_glyph,
            )
    
        return font

    def recolor_bitmap_font(self, font, color=(255, 255, 255)):
        new_font = {}
        for ch, glyph in font.items():
            mask = pygame.mask.from_surface(glyph.convert_alpha())
            colored = mask.to_surface(setcolor=(*color, 255), unsetcolor=(0, 0, 0, 0))
            new_font[ch] = colored.convert_alpha()
        return new_font

    def _scale_font(self, font, scale):
        scaled_font = {}
        for ch, img in font.items():
            w, h = img.get_size()
            scaled_font[ch] = pygame.transform.scale(img, (max(1, round(w * scale)), max(1, round(h * scale))))
        return scaled_font

    def _get_glyph_vertical_offset(self, ch, font):
        """
        Los caracteres ya están normalizados al cargar la fuente,
        por lo que no requieren desplazamientos adicionales.
        """
    
        return 0

    def _get_font_metrics(self, font):
        key = id(font)
        if key not in self._font_metrics_cache:
            self._font_metrics_cache[key] = {ch: img.get_bounding_rect() for ch, img in font.items()}
        return self._font_metrics_cache[key]

    def _glyph(self, font, metrics, ch):
        """Devuelve (imagen, borde inferior) del carácter; usa el espacio si no existe."""
        img = font.get(ch) or font.get(' ')
        if img is None:
            return None, 0
        rect = metrics.get(ch) or metrics.get(' ')
        bottom = rect.bottom if (rect and rect.width and rect.height) else img.get_height()
        return img, bottom

    def _text_baseline(self, text, font, metrics):
        return max((self._glyph(font, metrics, ch)[1] for ch in text), default=0)
    
    def measure_bitmap_text(self, text, font, spacing=1):    
        if not text:
            return 0, 0
    
        width = 0
        height = 0
    
        for index, ch in enumerate(text):
            image = font.get(ch) or font.get(" ")
    
            if image is None:
                continue
    
            width += image.get_width()
            height = max(height, image.get_height())
    
            if index < len(text) - 1:
                width += spacing
    
        return width, height


    def draw_bitmap_text(
        self,
        surface,
        text,
        x,
        y,
        font,
        spacing=1,
        baseline=None,
    ):
        """
        Dibuja caracteres ya normalizados verticalmente.
        """
    
        if not text:
            return
    
        current_x = x
    
        for ch in text:
            image = font.get(ch) or font.get(" ")
    
            if image is None:
                current_x += spacing
                continue
    
            surface.blit(
                image,
                (
                    current_x,
                    y,
                ),
            )
    
            current_x += image.get_width() + spacing

    def render_bitmap_text_surface(
        self,
        text,
        font,
        spacing=1,
    ):
        """
        Genera una superficie con espacio suficiente para
        letras altas, minúsculas y descendentes.
        """
    
        width, height = self.measure_bitmap_text(
            text,
            font,
            spacing=spacing,
        )
    
        surface = pygame.Surface(
            (
                max(1, width),
                max(1, height),
            ),
            pygame.SRCALPHA,
        )
    
        self.draw_bitmap_text(
            surface,
            text,
            0,
            0,
            font,
            spacing=spacing,
        )
    
        return surface

    def _approach_alpha(self, alpha, target, duration, dt):
        if duration <= 0:
            return target
        step = 255.0 * (dt / duration)
        if alpha < target:
            return min(target, alpha + step)
        return max(target, alpha - step)

    def _approach_value(self, value, target, rate, dt):
        if rate <= 0:
            return target
        step = rate * dt
        if value < target:
            return min(target, value + step)
        return max(target, value - step)

    # =========================================================================
    # BLUETOOTH (ESP32)
    # =========================================================================
    def start_ble_if_needed(self, test_vibration=False):
        """
        Inicia BLE sin bloquear Pygame.

        test_vibration=True:
            manda una vibración cuando la conexión queda lista.
        """
        if not self.bluetooth_enabled:
            self.stop_ble()
            return False

        # Ya está conectado
        if self.ble_client is not None and self.ble_client.is_connected:
            self.ble_status = "CONNECTED"

            if test_vibration:
                self.send_vibration(
                    INTENSIDAD_ARIADNE,
                    DELAY_ARIADNE
                )

            return True

        # Ya hay un hilo buscando o conectando
        if self.ble_thread is not None and self.ble_thread.is_alive():
            return False

        self.ble_status = "CONNECTING"
        self.ble_error = None

        self.ble_thread = threading.Thread(
            target=self._ble_thread_runner,
            args=(test_vibration,),
            daemon=True
        )
        self.ble_thread.start()

        return True


    def stop_ble(self):
        """Solicita una desconexión limpia desde cualquier hilo."""
        self.bluetooth_enabled = False
        self.ble_status = "OFF"

        client = self.ble_client
        loop = self.ble_loop

        self.ble_client = None

        if client is not None and loop is not None and loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(
                    client.disconnect(),
                    loop
                )
            except Exception as error:
                print(f"[BLE] No se pudo solicitar la desconexion: {error}")


    def send_vibration(self, intensity: int, delay_ms: int):
        """
        Envía una vibración si la conexión BLE está completamente lista.
        Devuelve True si el comando fue programado.
        """
        client = self.ble_client
        loop = self.ble_loop

        if (
            not self.bluetooth_enabled
            or client is None
            or not client.is_connected
            or loop is None
            or not loop.is_running()
        ):
            print("[BLE] Vibracion omitida: ARIADNE no esta conectado")
            return False

        intensity = max(0, min(120, int(intensity)))
        delay_ms = max(0, int(delay_ms))

        cmd = f"{intensity},{delay_ms}"

        try:
            future = asyncio.run_coroutine_threadsafe(
                client.write_gatt_char(
                    CHAR_WRITE_UUID,
                    cmd.encode(),
                    response=True
                ),
                loop
            )

            # en send_vibration, reemplaza la línea del add_done_callback:
            future.add_done_callback(lambda f: self._on_vibration_sent(f, cmd))
            return True

        except Exception as error:
            print(f"[BLE] No se pudo programar la vibracion: {error}")
            return False


    def _on_vibration_sent(self, future, cmd):
        """Se ejecuta cuando termina la escritura BLE."""
        try:
            future.result()
            print(f"[BLE] Vibracion enviada: {cmd}")
        except Exception as error:
            print(f"[BLE] Error al enviar vibracion: {error}")


    def _ble_thread_runner(self, test_vibration=False):
        self.ble_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.ble_loop)

        try:
            self.ble_loop.run_until_complete(
                self._ble_task(test_vibration)
            )
        except Exception as error:
            self.ble_error = str(error)
            self.ble_status = "ERROR"
            self.ble_client = None
            print(f"[BLE] Error: {error}")
        finally:
            pending = asyncio.all_tasks(self.ble_loop)

            for task in pending:
                task.cancel()

            if pending:
                self.ble_loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )

            self.ble_loop.close()
            self.ble_loop = None


    async def _ble_task(self, test_vibration=False):
        print(f"[BLE] Buscando {DEVICE_NAME}...")
        self.ble_status = "CONNECTING"

        device = await BleakScanner.find_device_by_name(
            DEVICE_NAME,
            timeout=BLE_SCAN_TIMEOUT
        )

        if device is None:
            self.ble_status = "ERROR"
            self.ble_error = "ESP32 no encontrado"
            self.bluetooth_enabled = False
            print("[BLE] ESP32 no encontrado")
            return

        print(f"[BLE] Conectando con {DEVICE_NAME}...")

        async with BleakClient(device) as client:
            self.ble_client = client

            await client.start_notify(
                CHAR_NOTIFY_UUID,
                self._on_notify
            )

            self.ble_status = "CONNECTED"
            self.ble_error = None
            print(f"[BLE] {DEVICE_NAME} conectado")

            # La prueba se manda aquí, no inmediatamente después de iniciar
            # el hilo, porque aquí la conexión ya está lista.
            if test_vibration and self.bluetooth_enabled:
                cmd = f"{INTENSIDAD_ARIADNE},{DELAY_ARIADNE}"

                await client.write_gatt_char(
                    CHAR_WRITE_UUID,
                    cmd.encode(),
                    response=True
                )

                print("[BLE] Vibracion de prueba enviada")

            while self.bluetooth_enabled and client.is_connected:
                await asyncio.sleep(0.1)

            try:
                await client.stop_notify(CHAR_NOTIFY_UUID)
            except Exception:
                pass

        self.ble_client = None

        if self.bluetooth_enabled:
            self.ble_status = "ERROR"
            self.ble_error = "Conexion perdida"
        else:
            self.ble_status = "OFF"

    def _on_notify(self, sender, data):
        print(f"[ESP32] {data.decode()}")

    # =========================================================================
    # MARCADORES LSL PARA EEG / CLASIFICADOR
    # =========================================================================
    def _marker_print(self, text):
        if LSL_MARKERS_PRINT:
            print(text)

    def _init_marker_stream(self):
        if not LSL_MARKERS_ENABLED:
            self._marker_print("[LSL] Marcadores desactivados")
            return
        if StreamInfo is None:
            self._marker_print("[LSL] pylsl no esta instalado; el juego continua sin enviar marcadores")
            return
        try:
            info = StreamInfo(
                LSL_MARKER_STREAM_NAME, LSL_MARKER_STREAM_TYPE,
                1, 0, "string", LSL_MARKER_SOURCE_ID
            )
            self.marker_outlet = StreamOutlet(info)
            self._marker_print(f"[LSL] Stream listo: {LSL_MARKER_STREAM_NAME}")
        except Exception as error:
            self.marker_outlet = None
            self._marker_print(f"[LSL] No se pudo crear el stream: {error}")

    def send_marker(self, event, umbral=None, **_ignored):
        elapsed_s = round(self._stage_level_time(), 3) if hasattr(self, "_stage_level_t0") else 0.0
        datos = {"event": event, "time_s": elapsed_s}
        if umbral is not None:
            datos["umbral"] = umbral
        text = json.dumps(
            datos,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if getattr(self, "marker_outlet", None) is not None:
            try:
                timestamp = local_clock() if local_clock else 0.0
                self.marker_outlet.push_sample([text], timestamp)
                self._marker_print(f"[LSL -> EEG] {text}")
                return True
            except Exception as error:
                self._marker_print(f"[LSL] Error al enviar {event}: {error}")
                return False
        self._marker_print(f"[LSL SIMULADO -> EEG] {text}")
        return False

    def _send_level_end_once(self, reason):
        if self._level_end_marker_sent:
            return
        self._level_end_marker_sent = True
        self.send_marker("LEVEL_END")

    # =========================================================================
    # BCI: DECODIFICADOR COMO PROCESO INDEPENDIENTE
    # =========================================================================
    def _bci_print(self, text):
        if BCI_PRINT:
            print(text)

    def _init_bci(self):
        """Lanza el decodificador. Debe llamarse DESPUÉS de crear el stream de marcadores, porque el
        decodificador lo busca al arrancar. Si no puede iniciarse, el juego sigue con la tecla ESPACIO.
        Si ya está abierto se reutiliza; el umbral de cada nivel viaja en los marcadores."""
        if not USAR_BCI:
            return
        if self.bci is not None:
            if self.bci.activo:
                return
            self.detener_bci()              # la ventana se cerró: se vuelve a lanzar
        if self.marker_outlet is None:
            print("[BCI] Sin stream de marcadores (pylsl / LSL_MARKERS_ENABLED): se usa la tecla ESPACIO")
            return
        base = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
        bci = BCIProceso(
            os.path.join(base, BCI_SCRIPT), os.path.join(base, BCI_MODELO),
            BCI_EEG_STREAM, LSL_MARKER_STREAM_NAME,
            retardo_s=BCI_RETARDO_INICIO_S, umbral=self.bci_umbral, k_consec=BCI_K_CONSEC, log=print,verbose=BCI_VERBOSE
        )
        if bci.iniciar():
            self.bci = bci
        else:
            print("[BCI] No se pudo iniciar el decodificador: se usa la tecla ESPACIO")

    def detener_bci(self):
        if self.bci is not None:
            try:
                self.bci.detener()
            finally:
                self.bci = None

    def _procesar_resultados_bci(self):
        """Aplica los resultados del decodificador (llamar una vez por frame)."""
        if self.bci is None:
            return
        for clase, p in self.bci.resultados():
            if clase == 2:
                self._on_bci_frame(True)
                continue
            if clase == 3:
                self._on_bci_frame(False)
                continue
            if clase != 1:
                self._bci_print(f"[BCI] ventana cerrada sin exito (p={p:.2f})")
            elif self.state == self.WAITING and self.active_challenge:
                self._bci_print(f"[BCI] EXITO (p={p:.2f})")
                self._on_bci_success(p)
            else:
                self._bci_print(f"[BCI] exito ignorado (p={p:.2f}): el desafio no esta en espera")


    def _on_bci_frame(self, es_true):
        """Vibra en cada TRUE; la intensidad crece con los TRUEs consecutivos y se reinicia con un FALSE."""
        if self.state != self.WAITING or not self.active_challenge:
            self._vib_consec = 0
            return
        if not es_true:
            self._vib_consec = 0
            return
        self._vib_consec += 1
        k = max(BCI_K_CONSEC, 2)
        n = min(self._vib_consec, k)
        x = (n - 1) / (k - 1)                                   # 0 a 1
        f = (math.exp(VIB_CURVA * x) - 1) / (math.exp(VIB_CURVA) - 1) if VIB_CURVA > 0 else x
        intensidad = VIB_INT_MIN + f * (VIB_INT_MAX - VIB_INT_MIN)
        if self.bluetooth_enabled:
            self.send_vibration(intensidad, VIB_FRAME_MS)
    # =========================================================================
    # JUGADOR: COLOR Y MODO DE MANO
    # =========================================================================
    ORIGINAL_PLAYER_PALETTE = (
        (177, 212, 128), 
        (128, 184, 120), 
        (101, 141, 120), 
    )

    HAND_MODES = ("DIESTRO", "ZURDO", "SIN MANO")

    def _get_hand_folder(self):
        if self.hand_mode == "ZURDO":
            return "entities/hand_left"
        elif self.hand_mode == "SIN MANO":
            return "entities/hand_zero"
        return "entities/hand_right"

    def set_hand_mode(self, mode):
        """Cambia el modo de mano y vuelve a cargar las imágenes correspondientes."""
        mode = mode.upper()
        if mode not in self.HAND_MODES:
            raise ValueError("El modo debe ser DIESTRO, ZURDO o SIN MANO")

        self.hand_mode = mode
        self.assets["hand"] = load_images(self._get_hand_folder())
        self.hand_frames = self.assets["hand"]
        self._hand_restart()

    def toggle_hand_mode(self, step=1):
        """Avanza o retrocede entre DIESTRO -> ZURDO -> SIN MANO."""
        idx = self.HAND_MODES.index(self.hand_mode) if self.hand_mode in self.HAND_MODES else 0
        next_mode = self.HAND_MODES[(idx + step) % len(self.HAND_MODES)]
        self.set_hand_mode(next_mode)

    PLAYER_ANIMATIONS = (("run", 5), ("idle", 16), ("jump", 5))

    def _recolor_player_image(self, original_image, color_name):
        """Copia la imagen sustituyendo los tres tonos verdes originales por los de la paleta."""
        recolored_image = original_image.copy()
        target_palette = PLAYER_COLOR_PALETTES[color_name]
        pixel_array = pygame.PixelArray(recolored_image)
        for original_color, target_color in zip(self.ORIGINAL_PLAYER_PALETTE, target_palette):
            pixel_array.replace(recolored_image.map_rgb(original_color),recolored_image.map_rgb(target_color))
        pixel_array.close()
        return recolored_image

    def _recolor_player_images(self, original_images, color_name):
        return [self._recolor_player_image(image, color_name) for image in original_images]

    def apply_player_color(self):
        """Genera las animaciones run, idle y jump con el color seleccionado."""
        for name, img_dur in self.PLAYER_ANIMATIONS:
            self.assets[f"player/{name}"] = Animation(
                self._recolor_player_images(self.original_player_images[name], self.player_color),
                img_dur=img_dur
            )

    def next_player_color(self):
        """Avanza al siguiente color de la rueda y actualiza las animaciones."""
        self.player_color_index = (self.player_color_index + 1) % len(self.player_color_names)
        self.player_color = self.player_color_names[self.player_color_index]
        self.apply_player_color()
        
    def previous_player_color(self):
        """Retrocede al color anterior de la rueda y actualiza las animaciones."""
        self.player_color_index = (
            self.player_color_index - 1
        ) % len(self.player_color_names)
    
        self.player_color = self.player_color_names[self.player_color_index]
        self.apply_player_color()

    def get_player_menu_color(self):
        """Color 2 de la gama seleccionada (bloque detrás del nombre del color en el menú)."""
        return PLAYER_COLOR_PALETTES[self.player_color][1]

    def _get_hand_folder(self):
        if self.hand_mode == "ZURDO":
            return "entities/hand_left"
        if self.hand_mode == "SIN MANO":
            return "entities/hand_zero"
        return "entities/hand_right"

    def set_hand_mode(self, mode):
        """Actualiza una sola vez el modo y sus imagenes."""
        mode = mode.upper()
        if mode not in self.HAND_MODES:
            raise ValueError("El modo debe ser DIESTRO, ZURDO o SIN MANO")
        self.hand_mode = mode
        self.assets["hand"] = load_images(self._get_hand_folder())
        self.hand_frames = self.assets["hand"]
        self._hand_restart()

    def toggle_hand_mode(self, step=1):
        idx = self.HAND_MODES.index(self.hand_mode)
        self.set_hand_mode(self.HAND_MODES[(idx + step) % len(self.HAND_MODES)])

    # =========================================================================
    # TEMA DE NIVEL Y FONDO PARALLAX
    # =========================================================================
    def apply_level_theme(self, level_id: int):
        self.current_level_theme = level_id
        self._reload_level_tiles(level_id)

        bg_level_folder = f"level{level_id}"
        self._load_parallax_background(os.path.join("data", "images", "background", bg_level_folder))

    def _reload_level_tiles(self, level_id: int):
        """Carga los tiles propios del nivel, conservando las claves ice y water.

        solidwater permanece compartido y se carga una sola vez en __init__.
        """
        for key in ("ice", "water"):
            folder = f"tiles/{key}_lvl{level_id}"
            full_path = os.path.join("data", "images", folder)
            if not os.path.isdir(full_path):
                raise FileNotFoundError(
                    f"No se encontro la carpeta de tiles para el nivel {level_id}: {full_path}"
                )
            self.assets[key] = load_images(folder)

    def _load_parallax_background(self, folder_path: str):
        self.bg_folder = folder_path
        bg_layers = []
    
        for i in range(1, 5):
            img = pygame.image.load(os.path.join(folder_path, f"{i:02d}.png")).convert_alpha()
            bg_layers.append(pygame.transform.scale(img, self.base_size))
    
        self.bg_moving = bg_layers
        self.bg_offsets = [0.0] * len(self.bg_moving)

    def _update_parallax(self, camera_delta_x):
        """
        Mueve las capas según el desplazamiento real de la cámara.
    
        camera_delta_x:
            Cantidad de píxeles que avanzó la cámara durante
            el fotograma actual.
        """
        if abs(camera_delta_x) < 0.0001:
            return
    
        for i, layer in enumerate(self.bg_moving):
            layer_speed = PARALLAX_LAYER_SPEEDS[i]
    
            self.bg_offsets[i] = (
                self.bg_offsets[i] + camera_delta_x * layer_speed
            ) % layer.get_width()

    def _draw_parallax(self):
        screen_width = self.base_size[0]
        for i, layer in enumerate(self.bg_moving):
            layer_width = layer.get_width()
            start_x = -int(self.bg_offsets[i])
            x = start_x
            while x < screen_width:
                self.display.blit(layer, (x, 0))
                x += layer_width - 1

    # =========================================================================
    # DESAFÍOS: PARADAS, GLOBO, MANO Y BLOQUE DE HIELO FLOTANTE
    # =========================================================================
    BALLOON_OFFSET_TILES_X = 7           # Tiles entre la parada y el globo
    BALLOON_WORLD_Y = 32                 # Altura del globo en el mundo (px)
    BALLOON_POP_FRAME_DURATION = 0.1     # Segundos por cuadro de la animación de reventar

    HAND_OFFSET_TILES_Y = 8.5            # Altura de la mano respecto al globo (en tiles)

    BRIDGE_W_TILES = 10                  # Ancho del bloque de hielo (tiles)
    BRIDGE_H_TILES = 3                   # Alto del bloque de hielo (tiles)
    BRIDGE_OFFSET_Y = 32                 # Distancia (px) bajo el globo donde flota el bloque
    BRIDGE_GRAVITY = 400.0               # Gravedad del bloque al caer
    BRIDGE_VARIANTS = [                  # Índice de tile de hielo para cada celda del bloque
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 2],
        [7, 8, 8, 8, 8, 8, 8, 8, 8, 3],
        [6, 5, 5, 5, 5, 5, 5, 5, 5, 4],
    ]

    def _setup_stops(self):
        self.stop_tiles = [FIRST_STOP_TILE + i * CHALLENGE_SPACING_TILES for i in range(TOTAL_CHALLENGES)]
        self.stop_index = 0
        self.stop_x_px = self.stop_tiles[self.stop_index] * self.tile_size
        self.active_challenge = True

    def _build_challenges(self):
        ts = self.tile_size
        challenges = []
        for stop_tile in self.stop_tiles:
            balloon_tile_x = stop_tile + self.BALLOON_OFFSET_TILES_X
            bridge_tile_x0 = balloon_tile_x - (self.BRIDGE_W_TILES // 2)

            challenges.append({
                "balloon_tile_x": balloon_tile_x,
                "balloon_world_y": self.BALLOON_WORLD_Y,
                "hand_world_y": self.BALLOON_WORLD_Y + (self.HAND_OFFSET_TILES_Y * ts),
                "balloon_visible": True,
                "balloon_is_popping": False,
                "balloon_pop_frame": 0,
                "balloon_pop_timer": 0.0,
                "press_count": 0,
                "scored": False,
                "bridge_tile_x0": bridge_tile_x0,
                "bridge_world_x": bridge_tile_x0 * ts,
                "bridge_world_y": self.BALLOON_WORLD_Y + self.BRIDGE_OFFSET_Y,
                "bridge_visible": True,
                "bridge_state": "FLOATING",
                "bridge_vel_y": 0.0,
                "bridge_target_top_tile_y": None,
                "bridge_done": False,
            })
        return challenges

    def current_challenge(self):
        if 0 <= self.stop_index < len(self.challenges):
            return self.challenges[self.stop_index]
        return None

    def advance_stop(self):
        self.stop_index += 1
        if self.stop_index < len(self.stop_tiles):
            self.stop_x_px = self.stop_tiles[self.stop_index] * self.tile_size
        else:
            self.stop_x_px = float("inf")
            self.active_challenge = False

    def _find_water_top_y_for_bridge(self, bridge_tile_x0):
        x0 = bridge_tile_x0
        x1 = bridge_tile_x0 + self.BRIDGE_W_TILES - 1
        water_ys = [
            tile["pos"][1]
            for tile in self.tilemap.tilemap.values()
            if tile.get("type") == "water" and x0 <= tile["pos"][0] <= x1
        ]
        return min(water_ys, default=None)

    def _rect_touches_tile_type(self, rect, tile_type):
        ts = self.tilemap.tile_size
        for tx in range(rect.left // ts, (rect.right - 1) // ts + 1):
            for ty in range(rect.top // ts, (rect.bottom - 1) // ts + 1):
                tile = self.tilemap.tilemap.get(f"{tx};{ty}")
                if tile and tile.get("type") == tile_type:
                    return True
        return False

    # =========================================================================
    # REINICIO DE NIVEL
    # =========================================================================
    TILE_SIZE = 16
    MAP_FILE = "map.json"
    PLAYER_START_POS = (-10*16, 175)
    PLAYER_SIZE = (32, 48)

    def reset_level(self, level_id: int):
        if level_id not in LEVEL_SETTINGS:
            raise ValueError(f"Nivel no configurado: {level_id}")
        self.apply_level_theme(level_id)
        
        self.result_saved = False
        self.journal_available = False
        self.journal_open = False
        self.journal_image = None
        self.journal_phase = "NONE"  # NONE, ENTER_DARK, ENTER_REVEAL, VIEW, EXIT_DARK, EXIT_REVEAL
        self.journal_phase_start_ms = 0
        self.journal_previous_frame = None
        self._level_end_marker_sent = False
        self.balloons_broken = 0

        self.time_limit = LEVEL_SETTINGS[level_id]["time_limit"]
        self.bci_umbral = LEVEL_SETTINGS[level_id]["bci_umbral"]
        self.time_left = self.time_limit

        self.tilemap = Tilemap(self, tile_size=self.TILE_SIZE)
        self.tilemap.load(self.MAP_FILE)
        self.tile_size = self.tilemap.tile_size

        self.player = Player(self, self.PLAYER_START_POS, self.PLAYER_SIZE)
        self.scroll = [0.0, 0.0]
        self.fixed_scroll_y = None
        self.camera_delta_x = 0.0
        self._snap_camera_to_player()      # <-- NUEVO

        self.auto_speed = AUTO_SPEED
        self.auto_speed_normal = self.auto_speed
        self.fail_return_active = False

        now = pygame.time.get_ticks()
        self.last_time = now
        self.anim_last_time = now

        self.lives = MAX_LIVES
        self.score = 0

        self._setup_stops()
        self.challenges = self._build_challenges()

        self.state = self.RUNNING

        self.hand_frames = self.assets["hand"]
        self._hand_restart()
        self.hand_active = False

        self.hearts_alpha = 0
        self.hearts_fading_in = True
        self.hearts_fading_out = False
        self.end_title_alpha = 0
        self.end_title_fade_in = False
        self.prev_show_end = False

        self.msg_alpha = 0
        self.msg_state = "HIDDEN"
        self.msg_interval_index = 0

        self.recovering = False
        self.escape_started = False
        self.escape_x_px = None
        self.escape_target_y = None
        self.pending_life_loss = False
        self.go_phase = "NONE"
        self.go_walk_end_x = None

        # self.bg_speed_current = 0.0

        self.pending_challenge_marker_time = None
        self.pending_challenge_number = None

        self._stage_reset()

    # =========================================================================
    # BUCLE PRINCIPAL
    # =========================================================================
    CAMERA_ANCHOR_X = 0.23                   # Posición horizontal del jugador en pantalla (0 a 1)
    CAMERA_SMOOTHING = 20                    # Mayor valor = cámara más suave
    CAMERA_STOP_SMOOTHING = 20               # Suavizado utilizado cuando el personaje acaba de detenerse.
    CAMERA_STOP_EPSILON = 0.05               # Distancia mínima para considerar que la cámara ya llegó.

    ESCAPE_END_OFFSET_TILES = 11             # Tiles tras la parada fallida donde el jugador salta fuera del agua
    ESCAPE_JUMP_TILES = 6                    # Altura del salto de escape (tiles)
    ESCAPE_JUMP_VELOCITY = -5                # Impulso vertical inicial del salto de escape
    GAME_OVER_WALK_TILES = 8                 # Tiles que camina el jugador tras salir del agua en Game Over
    WIN_END_TILE = TOTAL_CHALLENGES*60 + 8   # Tile de la meta del nivel

    def run(self):
        """Navegacion entre menus y partidas, con cierre limpio."""
        try:
            while self.running:
                self.playing = False
                self.curr_menu.display_menu()
                if not self.running:
                    break
                if self.playing:
                    self._run_selected_level()
        finally:
            self.detener_bci()
            self.stop_ble()
            pygame.quit()

    def _run_selected_level(self):
        self.start_ble_if_needed()
        self.reset_level(self.selected_level)
        self._init_bci()
        if self.bci is not None:
            list(self.bci.resultados())     # descarta resultados acumulados mientras se estaba en el menú
        self._vib_consec = 0
        self.send_marker("LEVEL_START", umbral=self.bci_umbral)
        try:
            self._game_loop()
        finally:
            self._send_level_end_once("PARTIDA_FINALIZADA")
            self.playing = False
            self.curr_menu = self.main_menu

    def _is_end_screen(self):
        return self.state == self.WIN or (self.state == self.GAME_OVER and self.go_phase == "STOP")
    
    def _get_scores_file_path(self):
        game_directory = os.path.dirname(os.path.abspath(__file__))
        scores_directory = os.path.join(game_directory,SCORES_FOLDER_NAME)
        scores_file_path = os.path.join(scores_directory,SCORES_FILE_NAME)
        return scores_directory, scores_file_path
    
    @staticmethod
    def _journal_normalize(value):
        """Compara nombres y resultados sin diferencias de mayúsculas o espacios."""
        return " ".join(unicodedata.normalize("NFKC", str(value or "")).split()).casefold()

    def _journal_win_count(self):
        """Cuenta las victorias históricas del nickname en el nivel actual."""
        _, path = self._get_scores_file_path()
        if not os.path.isfile(path):
            return 0
        nickname = self._journal_normalize(self.gamer_tag.strip() or "SIN_NOMBRE")
        level = self._journal_normalize(f"NIVEL {self.selected_level}")
        count = 0
        try:
            with open(path, "r", newline="", encoding="utf-8-sig") as file:
                sample = file.read(4096)
                file.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
                    reader = csv.DictReader(file, dialect=dialect)
                except csv.Error:
                    file.seek(0)
                    reader = csv.DictReader(file)
                def header(value):
                    value = unicodedata.normalize("NFKD", str(value or ""))
                    return "".join(ch for ch in value if not unicodedata.combining(ch)).strip().casefold()
                fields = {header(x) for x in (reader.fieldnames or [])}
                if not {"nickname", "nivel", "resultado"}.issubset(fields):
                    print("[JOURNAL] Faltan columnas Nickname, Nivel o Resultado en el CSV")
                    return 0
                for raw in reader:
                    row = {header(k): v for k, v in raw.items() if k is not None}
                    if (self._journal_normalize(row.get("nickname")) == nickname
                            and self._journal_normalize(row.get("nivel")) == level
                            and self._journal_normalize(row.get("resultado")) == "nivel completado"):
                        count += 1
        except (OSError, UnicodeError, csv.Error) as error:
            print(f"[JOURNAL] No se pudo leer el historial: {error}")
        return count

    def _prepare_journal(self):
        """Se ejecuta tras guardar una victoria, incluida la quinta."""
        self.journal_available = False
        self.journal_image = None
    
        if self._journal_win_count() < JOURNAL_WINS_REQUIRED:
            return
    
        path = os.path.join(
            JOURNAL_FOLDER,
            f"{self.selected_level:02d}.png"
        )
    
        try:
            # Conserva la resolución original de la tarjeta.
            self.journal_image = pygame.image.load(path).convert_alpha()
            self.journal_available = True
    
        except (OSError, pygame.error) as error:
            print(f"[JOURNAL] No se pudo cargar {path}: {error}")
            
    def _draw_journal_image(self):
        """Dibuja la tarjeta directamente sobre la pantalla real."""
    
        if self.journal_image is None:
            return
    
        # Dimensiones reales de la superficie de presentación.
        screen_w, screen_h = self.screen.get_size()
    
        image_w, image_h = self.journal_image.get_size()
    
        # Mantener la relación de aspecto original.
        factor = min(
            screen_w / image_w,
            screen_h / image_h
        )
    
        new_w = max(1, round(image_w * factor))
        new_h = max(1, round(image_h * factor))
    
        # Redimensionar directamente desde la imagen original.
        if (new_w, new_h) == (image_w, image_h):
            scaled_image = self.journal_image
        else:
            scaled_image = pygame.transform.smoothscale(
                self.journal_image,
                (new_w, new_h)
            )
    
        # Centrar la imagen.
        x = (screen_w - new_w) // 2
        y = (screen_h - new_h) // 2
    
        self.screen.blit(scaled_image, (x, y))

    def _draw_journal_notice(self):
        if not (self.state == self.WIN and self.journal_available):
            return
        rect = pygame.Rect(JOURNAL_NOTICE_RECT)
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(panel, (*JOURNAL_NOTICE_COLOR, JOURNAL_NOTICE_ALPHA),
                         panel.get_rect(), border_radius=JOURNAL_NOTICE_BORDER_RADIUS)
        # Pulso suave continuo: la opacidad del borde oscila sin desaparecer.
        period_ms = max(100, int(JOURNAL_NOTICE_BLINK_PERIOD_S * 1000))
        phase = (pygame.time.get_ticks() % period_ms) / period_ms
        pulse = (1.0 - math.cos(2.0 * math.pi * phase)) / 2.0
        border_alpha = round(JOURNAL_NOTICE_BORDER_ALPHA_MIN + pulse *
                             (JOURNAL_NOTICE_BORDER_ALPHA_MAX - JOURNAL_NOTICE_BORDER_ALPHA_MIN))
        pygame.draw.rect(panel, (*JOURNAL_NOTICE_BORDER_COLOR, border_alpha),
                         panel.get_rect(), JOURNAL_NOTICE_BORDER_WIDTH,
                         border_radius=JOURNAL_NOTICE_BORDER_RADIUS)
        self.display.blit(panel, rect.topleft)
        surface = self.render_bitmap_text_surface(JOURNAL_NOTICE_TITLE,
                                                  self.bitmap_font_white,
                                                  spacing=self.bitmap_spacing)
        # Ajusta el texto al ancho disponible sin salir del recuadro.
        scale = min(JOURNAL_NOTICE_TEXT_SCALE,
                    (rect.width - 12) / max(1, surface.get_width()),
                    (rect.height - 6) / max(1, surface.get_height()))
        size = (max(1, round(surface.get_width() * scale)),
                max(1, round(surface.get_height() * scale)))
        surface = pygame.transform.scale(surface, size)
        self.display.blit(surface, surface.get_rect(center=(rect.centerx, rect.centery + 2)))

    def _save_finished_game_result(self):
        if self.result_saved: return
        if self.state == self.WIN: result = "NIVEL COMPLETADO"
        elif self.state == self.GAME_OVER and self.go_phase == "STOP": result = "GAME OVER"
        else: return
    
        now = datetime.now()
        nickname = self.gamer_tag.strip() or "SIN_NOMBRE"
        level_name = f"NIVEL {self.selected_level}"
        ariadne_status = "ON" if self.bluetooth_enabled else "OFF"
    
        row = [now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), nickname, level_name, result, self.balloons_broken, self.score, ariadne_status, self.hand_mode, self.player_color]
    
        try:
            scores_directory, scores_file_path = self._get_scores_file_path()
            os.makedirs(scores_directory, exist_ok=True)
            write_headers = not os.path.exists(scores_file_path) or os.path.getsize(scores_file_path) == 0
    
            with open(scores_file_path, mode="a", newline="", encoding="utf-8-sig") as csv_file:
                writer = csv.writer(csv_file)
                if write_headers: writer.writerow(SCORES_HEADERS)
                writer.writerow(row)
                csv_file.flush()
                os.fsync(csv_file.fileno())
    
            self.result_saved = True
            if self.state == self.WIN:
                self._prepare_journal()
            print(f"[CSV] Resultado guardado correctamente en: {scores_file_path}")
        except (OSError, csv.Error) as error:
            print(f"[CSV] No se pudo guardar el resultado de la partida: {error}")
        except Exception as error:
            print(f"[CSV] Error inesperado al guardar el resultado: {error}")


    def _start_journal_phase(self, phase):
        self.journal_phase = phase
        self.journal_phase_start_ms = pygame.time.get_ticks()

    def _draw_main_menu_for_journal(self):
        """Dibuja el mismo menú principal durante el fade, sin activar su navegación."""
        menu = self.main_menu
        self.display.blit(self.menu_bg, (0, 0))
        menu._draw_title()
        menu._draw_title_decoration()
        rects = [
            menu._draw_card(menu.LEVELS_CARD_X, menu.map_image, "NIVELES"),
            menu._draw_card(menu.CONFIG_CARD_X, menu.gear_image, "CONFIG."),
            menu._draw_card(menu.LEADERBOARD_CARD_X, menu.leaderboard_image, "RANK"),
        ]
        menu.draw_cursor(rects[menu.index])
        menu._draw_controls()

    def _render_journal_transition(self):
        """Transiciones sin bloquear el bucle ni actualizar el nivel terminado."""
        phase = self.journal_phase
        if phase == "VIEW":
            self.display.fill((0, 0, 0))
            return
        durations = {
            "ENTER_DARK": JOURNAL_FADE_TO_BLACK_S,
            "ENTER_REVEAL": JOURNAL_FADE_TO_IMAGE_S,
            "EXIT_DARK": JOURNAL_FADE_EXIT_S,
            "EXIT_REVEAL": JOURNAL_FADE_TO_MENU_S,
        }
        duration = max(0.001, durations[phase])
        elapsed = (pygame.time.get_ticks() - self.journal_phase_start_ms) / 1000.0
        progress = min(1.0, max(0.0, elapsed / duration))
        # Curva suave al inicio y al final, sin salto de luminosidad.
        eased = progress * progress * (3.0 - 2.0 * progress)
        if phase == "ENTER_DARK":
            self.display.blit(self.journal_previous_frame, (0, 0))
            opacity = round(255 * eased)
        elif phase == "ENTER_REVEAL":
            self.display.fill((0, 0, 0))
            opacity = round(255 * (1.0 - eased))
        elif phase == "EXIT_DARK":
            self.display.fill((0, 0, 0))
            opacity = round(255 * eased)
        else:  # EXIT_REVEAL
            self._draw_main_menu_for_journal()
            opacity = round(255 * (1.0 - eased))
        if opacity and phase not in ("ENTER_REVEAL", "EXIT_DARK"):
            veil = pygame.Surface(self.base_size, pygame.SRCALPHA)
            veil.fill((0, 0, 0, opacity))
            self.display.blit(veil, (0, 0))
        if progress >= 1.0:
            if phase == "ENTER_DARK":
                self._start_journal_phase("ENTER_REVEAL")
            elif phase == "ENTER_REVEAL":
                self._start_journal_phase("VIEW")
            elif phase == "EXIT_DARK":
                self._start_journal_phase("EXIT_REVEAL")
            else:
                self.playing = False

    def _game_loop(self):
        while self.playing and self.running:
            now_anim = pygame.time.get_ticks()
            frame_dt = min(
                (now_anim - self.anim_last_time) / 1000.0,
                1.0 / 30.0
            )
            self.anim_last_time = now_anim

            if not self._handle_events():
                return
            if not self.playing:
                return
            if self.journal_open:
                self._render_journal_transition()
                self._present_frame()
                continue
            self._procesar_resultados_bci()

            self._update_camera()
            self._update_background(frame_dt)
            render_scroll = (math.floor(self.scroll[0]), math.floor(self.scroll[1]))

            # ===== RENDER: JUGADOR, TILEMAP, BLOQUES Y MANO =====
            self.player.render(self.display, offset=render_scroll)
            self.tilemap.render(self.display, offset=render_scroll)
            self._render_bridges(render_scroll)
            self._update_and_render_hand(frame_dt, render_scroll)

            # ===== MOVIMIENTO Y ESTADOS DEL JUGADOR =====
            move_x = self._compute_move_x()
            self._start_escape_jump()
            self.player.update(self.tilemap, (move_x, 0))            
            self._apply_life_loss()
            self._finish_escape_jump()
            self._update_game_over_walk()
            self._update_waiting_timer()
            self._update_pending_challenge_marker()

            # ===== ANIMACIONES DE LOS DESAFÍOS =====
            self._update_balloon_pops(frame_dt)
            self._update_falling_bridges(frame_dt)
            self._render_balloons(render_scroll)
            self._check_win()
            self._save_finished_game_result()

            # ===== HUD Y PANTALLA FINAL =====
            show_end = self._is_end_screen()
            self._update_fades(show_end, frame_dt)
            self._update_progress_messages(show_end, frame_dt)
            self._update_stage_timer(show_end)
            self._draw_hud(show_end)
            self._draw_progress_messages(show_end)
            if show_end:
                self._draw_end_screen()
                self._draw_journal_notice()
            self._present_frame()

    # ----- Eventos -----
    def _handle_events(self):
        """Procesa los eventos del juego. Devuelve False si se cerró la ventana."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._send_level_end_once("WINDOW_CLOSED")
                self.running = False
                self.playing = False
                return False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    # ENTER solo abre la imagen desde la pantalla de victoria.
                    if not self.journal_open and self.state == self.WIN and self.journal_available:
                        self.journal_previous_frame = self.display.copy()
                        self.journal_open = True
                        self._start_journal_phase("ENTER_DARK")
                    continue
                if event.key == pygame.K_F11:
                    self._toggle_fullscreen()
                if event.key == pygame.K_ESCAPE:
                    if self.journal_open:
                        # ESC es la unica tecla que cierra la imagen.
                        # Durante la entrada se permite cancelar suavemente.
                        if self.journal_phase not in ("EXIT_DARK", "EXIT_REVEAL"):
                            self._start_journal_phase("EXIT_DARK")
                    else:
                        self._send_level_end_once("ESC_TO_MENU")
                        self.playing = False
                if event.key == pygame.K_SPACE and self.bci is None and not self.journal_open:
                    self._on_space_pressed()
        return True

    def _on_space_pressed(self):
        if self.state != self.WAITING or not self.active_challenge:
            return

        if self.bluetooth_enabled:
            self.send_vibration(INTENSIDAD_ARIADNE, DELAY_ARIADNE)
        cur = self.current_challenge()
        if not cur:
            return

        cur["press_count"] += 1
        if cur["press_count"] < MAX_PRESSES:
            return

        self._resolver_desafio("espacio pulsado (globo reventado)")

    def mapear_constrain(self, x, in_min=None, in_max=1, out_min=80, out_max=120):
        if in_min is None:
            in_min = self.bci_umbral
        if in_max <= in_min:
            raise ValueError("in_max debe ser mayor que in_min")
        x_limitado = max(min(x, in_max), in_min)  
        # Calcular el mapeo usando división entera 
        return (x_limitado - in_min) * (out_max - out_min) // (in_max - in_min) + out_min


    def _on_bci_success(self, p):
        if self.state != self.WAITING or not self.active_challenge:
            return
        self._vib_consec = 0
        if not self.current_challenge():
            return
        self._resolver_desafio(f"clasificacion exitosa p(MI)={p:.2f} (globo reventado)")

    def _resolver_desafio(self, motivo):
        cur = self.current_challenge()
        self.state = self.RESOLVED
        self.hand_active = False
        self.send_marker("CHALLENGE_END", result="COMPLETED")
        self._stage_event(motivo)
        if not cur["scored"]:
            elapsed = max(0.0, self.time_limit - self.time_left)
            gained = int(max(0.0, (self.time_limit - elapsed)) * MAX_SCORE_PER_CHALLENGE / self.time_limit)
            gained = max(0, min(gained, MAX_SCORE_PER_CHALLENGE))
            self.score += gained
            self.balloons_broken += 1
            cur["scored"] = True
        cur["balloon_is_popping"] = True
        cur["bridge_state"] = "FALLING"
        cur["bridge_vel_y"] = 0.0
        cur["bridge_target_top_tile_y"] = self._find_water_top_y_for_bridge(cur["bridge_tile_x0"])

    # ----- Cámara y fondo -----
    def _update_camera(self):
        """
        Actualiza la cámara y calcula su desplazamiento horizontal.
    
        Mientras el personaje avanza, se utiliza el suavizado normal.
        Cuando el personaje se detiene, la cámara desacelera brevemente
        hasta alcanzar el encuadre final del desafío.
        """
    
        if self.fixed_scroll_y is None:
            self.fixed_scroll_y = self.scroll[1]
    
        previous_scroll_x = self.scroll[0]
    
        # Posición exacta en la que debe quedar la cámara.
        target_scroll_x = (
            self.player.rect().centerx
            - self.display.get_width() * self.CAMERA_ANCHOR_X
        )
    
        if self._is_camera_motion_active():
            # Movimiento normal durante la carrera.
            smoothing = self.CAMERA_SMOOTHING
    
        else:
            # Desaceleración corta al detenerse.
            smoothing = self.CAMERA_STOP_SMOOTHING
    
        distance_to_target = target_scroll_x - self.scroll[0]
    
        # Si la cámara ya está prácticamente en su posición final,
        # se ajusta exactamente para evitar movimientos residuales.
        if (
            not self._is_camera_motion_active()
            and abs(distance_to_target) <= self.CAMERA_STOP_EPSILON
        ):
            self.scroll[0] = target_scroll_x
    
        else:
            self.scroll[0] += distance_to_target / smoothing
    
        self.scroll[1] = self.fixed_scroll_y
    
        # Movimiento real de la cámara durante este fotograma.
        # Este mismo desplazamiento será utilizado por el parallax.
        self.camera_delta_x = (
            self.scroll[0] - previous_scroll_x
        )
    
    def _snap_camera_to_player(self):
        """Coloca la cámara directamente en su encuadre final, sin deslizamiento inicial."""
        self.scroll[0] = (
            self.player.rect().centerx
            - self.display.get_width() * self.CAMERA_ANCHOR_X
        )
        self.camera_delta_x = 0.0
    
    def _update_background(self, frame_dt):
        """
        Actualiza y dibuja el fondo parallax.
        """
        self._update_parallax(self.camera_delta_x)
        self.display.fill((0, 0, 0))
        self._draw_parallax()
            
    def _is_camera_motion_active(self):
        return (
            self.state in (self.RUNNING, self.FAILED)
            or (
                self.state == self.GAME_OVER
                and self.go_phase != "STOP"
            )
        )

    # ----- Render del mundo -----
    def _render_bridges(self, render_scroll):
        ts = self.tilemap.tile_size
        ice = self.assets["ice"]
        for ch in self.challenges:
            if not ch["bridge_visible"]:
                continue
            for ix in range(self.BRIDGE_W_TILES):
                for iy in range(self.BRIDGE_H_TILES):
                    wx = ch["bridge_world_x"] + ix * ts
                    wy = ch["bridge_world_y"] + iy * ts
                    ice_img = ice[self.BRIDGE_VARIANTS[iy][ix]]
                    self.display.blit(ice_img, (wx - render_scroll[0], wy - render_scroll[1]))

    # ----- Animación de la mano -----
    def _hand_restart(self):
        """Reinicia la secuencia: la mano aparece abierta y espera HAND_START_DELAY_S."""
        self.hand_phase = "DELAY"
        self.hand_frame_idx = 0
        self.hand_timer = 0.0

    def _hand_closed_range(self):
        """Índices (desde 0) del primer y último frame con la mano cerrada."""
        n = len(self.hand_frames)
        first = max(0, min(n - 1, HAND_CLOSED_FIRST_FRAME - 1))
        last = max(first, min(n - 1, HAND_CLOSED_LAST_FRAME - 1))
        return first, last

    def _hand_enter(self, phase):
        """Cambia de fase y coloca el frame inicial de esa fase."""
        n = len(self.hand_frames)
        first, last = self._hand_closed_range()
        if phase == "CLOSING" and first == 0:
            phase = "HOLD"
        if phase == "OPENING" and last + 1 >= n:
            phase = "REST"
        self.hand_phase = phase
        self.hand_frame_idx = {
            "DELAY": 0,
            "CLOSING": 0,
            "HOLD": first,
            "OPENING": last + 1,
            "REST": 0,
        }[phase]

    def _update_hand_animation(self, dt):
        """
        Fases: DELAY (mano abierta) -> CLOSING (frames hasta antes del puño)
               -> HOLD (puño cerrado) -> OPENING (frames de apertura)
               -> REST (mano abierta) -> CLOSING ...
        """
        n = len(self.hand_frames)
        first, _last = self._hand_closed_range()
        frame_dur = max(HAND_FRAME_DURATION_S, 0.001)
        durations = {
            "DELAY": max(HAND_START_DELAY_S, 0.0),
            "CLOSING": frame_dur,
            "HOLD": max(HAND_CLOSED_HOLD_S, 0.0),
            "OPENING": frame_dur,
            "REST": max(HAND_REPEAT_INTERVAL_S, 0.0),
        }

        self.hand_timer += dt

        # El for acota las iteraciones (evita bucles infinitos si todas las duraciones fueran 0).
        for _ in range(50):
            phase = self.hand_phase
            if self.hand_timer < durations[phase]:
                break
            self.hand_timer -= durations[phase]

            if phase == "DELAY":
                self._hand_enter("CLOSING")
            elif phase == "CLOSING":
                if self.hand_frame_idx + 1 < first:
                    self.hand_frame_idx += 1
                else:
                    self._hand_enter("HOLD")
            elif phase == "HOLD":
                self._hand_enter("OPENING")
            elif phase == "OPENING":
                if self.hand_frame_idx + 1 < n:
                    self.hand_frame_idx += 1
                else:
                    self._hand_enter("REST")
            else:  # REST
                self._hand_enter("CLOSING")

    def _update_and_render_hand(self, frame_dt, render_scroll):
        """Actualiza y dibuja la animación de cierre/apertura de la mano (ver constantes HAND_*)."""

        # La mano solamente aparece mientras el jugador espera
        # una respuesta en un desafío activo.
        if not (
            self.state == self.WAITING
            and self.hand_active
            and self.active_challenge
        ):
            return

        # Protección por si la carpeta de la mano no contiene imágenes.
        if not self.hand_frames:
            return

        self._update_hand_animation(frame_dt)

        # =========================================================
        # DIBUJADO DE LA MANO
        # =========================================================
        cur = self.current_challenge()
    
        if cur is None:
            return
    
        hand_img = self.hand_frames[self.hand_frame_idx]
    
        hand_world_x = (
            cur["balloon_tile_x"]
            * self.tilemap.tile_size
        )
    
        hand_screen_x = int(
            hand_world_x
            - render_scroll[0]
            - hand_img.get_width() // 2
        )
    
        hand_screen_y = int(
            cur["hand_world_y"]
            - render_scroll[1]
            - hand_img.get_height() // 2
        )
    
        self.display.blit(
            hand_img,
            (hand_screen_x, hand_screen_y)
        )

    def _render_balloons(self, render_scroll):
        ts = self.tilemap.tile_size
        pop_frames = self.assets["balloon/pop"]
        for ch in self.challenges:
            if not ch["balloon_visible"]:
                continue

            if ch["balloon_is_popping"]:
                img = pop_frames[ch["balloon_pop_frame"]] if ch["balloon_pop_frame"] < len(pop_frames) else None
            else:
                img = self.assets["balloon"][min(ch["press_count"], 2)]

            if img:
                balloon_screen_x = ch["balloon_tile_x"] * ts - render_scroll[0]
                balloon_screen_y = ch["balloon_world_y"] - render_scroll[1]
                self.display.blit(
                    img,
                    (int(balloon_screen_x - img.get_width() // 2),
                     int(balloon_screen_y - img.get_height() // 2)))

    # ----- Movimiento y estados del jugador -----
    def _compute_move_x(self):
        move_x = self.auto_speed

        if self.state == self.RUNNING:
            player_right_now = self.player.pos[0] + self.player.size[0]
            player_right_next = player_right_now + move_x

            if player_right_now < self.stop_x_px <= player_right_next:
                move_x = self.stop_x_px - player_right_now

                cur = self.current_challenge()
                if cur:
                    cur["press_count"] = 0
                
                    self.hand_active = True
                    self._hand_restart()

                self.state = self.WAITING
                self.time_left = self.time_limit
                self.last_time = pygame.time.get_ticks()

                # Inicio real del desafío: la mano comienza a mostrarse y suena el beep.
                # Desde esta bandera el decodificador puede contar y enviar resultados.
                # Reemplaza esto:
                self.play_beep()
                self.pending_challenge_number = self.stop_index + 1
                self.pending_challenge_marker_time = pygame.time.get_ticks() + int(CHALLENGE_START_MARKER_DELAY_S * 1000)

                #self.play_beep()

        if self.state in (self.WAITING, self.WIN) or (self.state == self.GAME_OVER and self.go_phase == "STOP"):
            move_x = 0
        elif self.state == self.RESOLVED:
            cur = self.current_challenge()
            move_x = self.auto_speed if (cur and cur["bridge_done"]) else 0

        return move_x

    def _start_escape_jump(self):
        """Salto para salir del agua cuando el jugador llega al tile de escape."""
        if self.state not in (self.FAILED, self.GAME_OVER) or not self.recovering or self.escape_started:
            return

        if self.player.pos[0] + self.player.size[0] >= self.escape_x_px:
            self.escape_started = True
            self.escape_target_y = self.player.pos[1] - (self.ESCAPE_JUMP_TILES * self.tile_size)
            if self.state == self.GAME_OVER:
                self.go_phase = "RISE"
            self.player.velocity[1] = self.ESCAPE_JUMP_VELOCITY

    def _apply_life_loss(self):
        """Al tocar el agua se pierde una vida; sin vidas es Game Over."""
        if self.pending_life_loss and self._rect_touches_tile_type(self.player.rect(), "water"):
            self.pending_life_loss = False
            self.lives = max(0, self.lives - 1)

            if self.lives == 0:
                self.state = self.GAME_OVER
                self.go_phase = "NONE"

    def _finish_escape_jump(self):
        """Termina el salto de escape al alcanzar la altura objetivo."""
        if not (self.state in (self.FAILED, self.GAME_OVER) and self.recovering
                and self.escape_started and self.escape_target_y is not None):
            return
        if self.player.pos[1] > self.escape_target_y:
            return

        self.player.pos[1] = self.escape_target_y
        self.player.velocity[1] = 0

        self.recovering = False
        self.escape_started = False
        self.escape_target_y = None

        if self.state == self.GAME_OVER:
            self.go_phase = "WALK2"
            self.go_walk_end_x = self.player.pos[0] + (self.GAME_OVER_WALK_TILES * self.tile_size)
        else:
            self.state = self.RUNNING

        if self.fail_return_active:
            self.auto_speed = self.auto_speed_normal
            self.fail_return_active = False

    def _update_game_over_walk(self):
        if self.state == self.GAME_OVER and self.go_phase == "WALK2" and self.player.pos[0] >= self.go_walk_end_x:
            self.go_phase = "STOP"
            self.auto_speed = 0
            self._send_level_end_once("GAME_OVER")

    def _update_waiting_timer(self):
        """Cuenta regresiva mientras se espera la pulsación; al agotarse el desafío se falla."""
        if self.state != self.WAITING:
            return

        now = pygame.time.get_ticks()
        dt = (now - self.last_time) / 1000.0
        self.last_time = now

        self.time_left -= dt
        if self.time_left > 0:
            return

        if not self.fail_return_active:
            self.fail_return_active = True
            self.auto_speed = FAIL_RETURN_SPEED

        self.state = self.FAILED
        self.hand_active = False
        self.send_marker("CHALLENGE_END", result="FAILED_TIMEOUT")
        self._stage_event("tiempo agotado (sin pulsacion)")
        failed_stop_tile = self.stop_tiles[self.stop_index]
        self.escape_x_px = (failed_stop_tile + self.ESCAPE_END_OFFSET_TILES) * self.tile_size

        cur = self.current_challenge()
        if cur and cur["bridge_state"] == "FLOATING":
            cur["bridge_state"] = "STUCK"

        if not self.recovering:
            self.pending_life_loss = True
            self.recovering = True
            self.escape_started = False
            self.escape_target_y = None

        self.advance_stop()

    def _update_pending_challenge_marker(self):
        if self.pending_challenge_marker_time is None:
            return

        # Si el desafío ya terminó o falló antes de los 1.4 s, se cancela
        if self.state != self.WAITING:
            self.pending_challenge_marker_time = None
            self.pending_challenge_number = None
            return

        if pygame.time.get_ticks() >= self.pending_challenge_marker_time:
            self.send_marker("CHALLENGE_START", challenge=self.pending_challenge_number)
            self.pending_challenge_marker_time = None
            self.pending_challenge_number = None

    def _check_win(self):
        if self.state in (self.GAME_OVER, self.WIN):
            return
        if self.stop_index >= TOTAL_CHALLENGES and self.lives > 0:
            if self.player.pos[0] + self.player.size[0] >= self.WIN_END_TILE * self.tile_size:
                self.state = self.WIN
                self.auto_speed = 0
                self._send_level_end_once("LEVEL_COMPLETED")

    # ----- Animaciones de los desafíos -----
    def _update_balloon_pops(self, frame_dt):
        pop_frame_count = len(self.assets["balloon/pop"])
        for ch in self.challenges:
            if not (ch["balloon_is_popping"] and ch["balloon_visible"]):
                continue

            ch["balloon_pop_timer"] += frame_dt
            while ch["balloon_pop_timer"] >= self.BALLOON_POP_FRAME_DURATION:
                ch["balloon_pop_timer"] -= self.BALLOON_POP_FRAME_DURATION
                ch["balloon_pop_frame"] += 1
                if ch["balloon_pop_frame"] >= pop_frame_count:
                    ch["balloon_is_popping"] = False
                    ch["balloon_visible"] = False
                    break

    def _update_falling_bridges(self, frame_dt):
        ts = self.tilemap.tile_size
        for ch in self.challenges:
            if ch["bridge_state"] != "FALLING":
                continue

            if ch["bridge_target_top_tile_y"] is None:
                ch["bridge_state"] = "STUCK"
                continue

            ch["bridge_vel_y"] += self.BRIDGE_GRAVITY * frame_dt
            ch["bridge_world_y"] += ch["bridge_vel_y"] * frame_dt

            target_top_y_px = ch["bridge_target_top_tile_y"] * ts
            if ch["bridge_world_y"] < target_top_y_px:
                continue

            ch["bridge_world_y"] = target_top_y_px
            ch["bridge_state"] = "LANDED"
            ch["bridge_done"] = True

            x0 = ch["bridge_tile_x0"]
            y0 = ch["bridge_target_top_tile_y"]
            for dy in range(self.BRIDGE_H_TILES):
                for dx in range(self.BRIDGE_W_TILES):
                    x, y = x0 + dx, y0 + dy
                    self.tilemap.tilemap[f"{x};{y}"] = {
                        "type": "ice",
                        "variant": self.BRIDGE_VARIANTS[dy][dx],
                        "pos": [x, y]}

            ch["bridge_visible"] = False

            if ch is self.current_challenge():
                self.state = self.RUNNING
                self.advance_stop()
                self.hand_active = False

    # =========================================================================
    # BEEP DE INICIO DE TAREA
    # =========================================================================
    def _init_beep(self):
        """
        Reinicia el mezclador de audio con parámetros fijos y genera el beep en memoria.
        No usa archivos ni selección de bocinas: sale por el dispositivo predeterminado del SO.
        """
        self.beep_sound = None
        if not BEEP_ENABLED:
            return
        try:
            if pygame.mixer.get_init():
                pygame.mixer.quit()
            kwargs = dict(frequency=BEEP_SAMPLE_RATE, size=-16, channels=2, buffer=512)
            if BEEP_AUDIO_DEVICE:
                kwargs["devicename"] = BEEP_AUDIO_DEVICE
            try:
                pygame.mixer.init(allowedchanges=0, **kwargs)   # fuerza el formato pedido en cualquier equipo
            except TypeError:
                pygame.mixer.init(**kwargs)
            rate, _fmt, channels = pygame.mixer.get_init()
            self.beep_sound = self._build_beep_sound(rate, channels)
            print(f"[beep] Audio listo ({rate} Hz, {channels} canales, "
                  f"dispositivo: {BEEP_AUDIO_DEVICE or 'predeterminado del sistema'}). "
                  f"Tono: {BEEP_FREQ_HZ} Hz, {BEEP_DURATION_S} s")
        except Exception as error:
            self.beep_sound = None
            print(f"[beep] No se pudo inicializar el audio; el juego continua sin beep: {error}")

    def _build_beep_sound(self, rate, channels):
        """Sintetiza una onda senoidal de 16 bits con rampa de entrada/salida."""
        n = max(1, int(rate * BEEP_DURATION_S))
        fade = max(1, int(rate * BEEP_FADE_S))
        amp = 0.9 * 32767
        samples = array.array("h")
        for i in range(n):
            env = min(1.0, i / fade, (n - 1 - i) / fade)
            v = int(amp * env * math.sin(2.0 * math.pi * BEEP_FREQ_HZ * i / rate))
            samples.extend([v] * channels)
        sound = pygame.mixer.Sound(buffer=samples.tobytes())
        sound.set_volume(max(0.0, min(1.0, BEEP_VOLUME)))
        return sound

    def play_beep(self):
        """Reproduce el beep sin bloquear el juego. Devuelve True si se reprodujo."""
        if self.beep_sound is None:
            return False
        try:
            self.beep_sound.play()
            return True
        except pygame.error as error:
            print(f"[beep] Error al reproducir: {error}")
            return False

    # =========================================================================
    # CRONÓMETRO DE ETAPAS (CONSOLA)
    #   INICIO -> BASELINE -> ATENCION -> TAREA -> REPOSO -> BASELINE -> ...
    #   BASELINE : mientras el cuadro negro con el mensaje está visible
    #   ATENCION : cuadro desaparecido, el jugador avanza hasta el desafío
    #   TAREA    : desde que el jugador se detiene en el desafío (suena el beep)
    #              hasta que vuelve a avanzar (incluye globo, puente o fallo)
    #   REPOSO   : avanza hasta que vuelve a aparecer el mensaje (o termina el nivel)
    # =========================================================================
    _STAGES_WITH_CYCLE = ("BASELINE", "ATENCION", "TAREA", "REPOSO")

    def _stage_reset(self):
        self._stage = None                  # se arranca en la primera llamada del bucle
        self._stage_cycle = 0               # número de desafío (0 = antes del primer baseline)
        self._stage_t0 = 0.0
        self._stage_level_t0 = time.perf_counter()
        self._stage_durations = {}          # {desafío: {etapa: segundos}}

    def _stage_level_time(self):
        return time.perf_counter() - self._stage_level_t0

    def _stage_print(self, text):
        if STAGE_TIMER_PRINT:
            print(text)

    def _baseline_message_active(self):
        if STAGE_BASELINE_END == "FADING_OUT":
            return self.msg_state in ("FADING_IN", "SHOWN")
        return self.msg_state != "HIDDEN"

    def _compute_stage(self, show_end):
        if show_end:
            return "FIN"
        if self.state == self.RUNNING:
            if self._baseline_message_active():
                return "BASELINE"
            if self._stage == "BASELINE":
                return "ATENCION"
            if self._stage == "TAREA":
                return "REPOSO"
            return self._stage
        if self.state in (self.WAITING, self.RESOLVED, self.FAILED):
            return "TAREA"
        return self._stage

    def _update_stage_timer(self, show_end):
        now = time.perf_counter()

        if self._stage is None:
            self._stage = "INICIO"
            self._stage_t0 = now
            self._stage_print("")
            self._stage_print(f"===== NIVEL {self.selected_level}: cronometro de etapas "
                              f"(tiempo relativo por etapa | absoluto por nivel) =====")
            self._stage_print(f"[nivel {0.0:7.2f} s] INICIO")
            return

        new_stage = self._compute_stage(show_end)
        if new_stage != self._stage:
            self._change_stage(new_stage, now)

    def _change_stage(self, new_stage, now):
        old_stage = self._stage
        duration = now - self._stage_t0
        self._stage_durations.setdefault(self._stage_cycle, {})[old_stage] = duration

        if new_stage == "BASELINE":
            self._stage_cycle += 1

        self._stage = new_stage
        self._stage_t0 = now

        label = f"(desafio {self._stage_cycle}/{TOTAL_CHALLENGES})" if new_stage in self._STAGES_WITH_CYCLE else ""
        line = (f"[nivel {self._stage_level_time():7.2f} s] {new_stage:<9} inicia {label} "
                f"| {old_stage} duro {duration:.2f} s")

        if new_stage == "TAREA":
            line += f" | BEEP {BEEP_FREQ_HZ} Hz, {BEEP_DURATION_S} s"
        self._stage_print(line)

        if new_stage == "FIN":
            self._print_stage_summary()

    def _stage_event(self, text):
        """Marca un evento puntual (pulsación, tiempo agotado) con el tiempo transcurrido en la etapa actual."""
        if self._stage is None:
            return
        elapsed = time.perf_counter() - self._stage_t0
        self._stage_print(f"[nivel {self._stage_level_time():7.2f} s]    * {text} "
                          f"-> {elapsed:.2f} s desde que inicio {self._stage}")

    def _print_stage_summary(self):
        if not STAGE_TIMER_PRINT:
            return
        d = self._stage_durations
        stages = self._STAGES_WITH_CYCLE
        print("-" * 56)
        print("RESUMEN DE ETAPAS (segundos)")
        if "INICIO" in d.get(0, {}):
            print(f"INICIO (hasta el primer baseline): {d[0]['INICIO']:.2f}")
        print(f"{'desafio':<9}" + "".join(f"{s:>11}" for s in stages))
        for cycle in sorted(c for c in d if c > 0):
            cells = [f"{d[cycle][s]:.2f}" if s in d[cycle] else "-" for s in stages]
            print(f"{cycle:<9}" + "".join(f"{c:>11}" for c in cells))
        print(f"Tiempo total del nivel: {self._stage_level_time():.2f} s")
        print("-" * 56)

    # ----- Fades y mensajes -----
    def _update_fades(self, show_end, frame_dt):
        if show_end and not self.prev_show_end:
            self.hearts_fading_out = True
            self.hearts_fading_in = False

            self.end_title_alpha = 0
            self.end_title_fade_in = True

        self.prev_show_end = show_end

        if self.hearts_fading_in:
            self.hearts_alpha = self._approach_alpha(self.hearts_alpha, 255, FADE_HEARTS_IN_DURATION, frame_dt)
            if self.hearts_alpha >= 255:
                self.hearts_fading_in = False

        if self.hearts_fading_out:
            self.hearts_alpha = self._approach_alpha(self.hearts_alpha, 0, FADE_HEARTS_OUT_DURATION, frame_dt)
            if self.hearts_alpha <= 0:
                self.hearts_fading_out = False

        if self.end_title_fade_in:
            self.end_title_alpha = self._approach_alpha(self.end_title_alpha, 255, FADE_END_TITLE_DURATION, frame_dt)
            if self.end_title_alpha >= 255:
                self.end_title_fade_in = False

    def _update_progress_messages(self, show_end, frame_dt):
        if not (self.state == self.RUNNING and not show_end and self.msg_interval_index < len(PROGRESS_MSG_INTERVALS)):
            self.msg_state = "HIDDEN"
            self.msg_alpha = 0
            return

        player_right_tile = int((self.player.pos[0] + self.player.size[0]) // self.tile_size)
        start_t, end_t = PROGRESS_MSG_INTERVALS[self.msg_interval_index]

        if self.msg_state == "HIDDEN" and player_right_tile >= start_t:
            self.msg_state = "FADING_IN"
            self.msg_alpha = 0

        if self.msg_state in ("FADING_IN", "SHOWN") and player_right_tile >= end_t:
            self.msg_state = "FADING_OUT"

        if self.msg_state == "FADING_IN":
            self.msg_alpha = self._approach_alpha(self.msg_alpha, 255, FADE_MSG_DURATION, frame_dt)
            if self.msg_alpha >= 255:
                self.msg_state = "SHOWN"

        elif self.msg_state == "FADING_OUT":
            self.msg_alpha = self._approach_alpha(self.msg_alpha, 0, FADE_MSG_DURATION, frame_dt)
            if self.msg_alpha <= 0:
                finished_interval = self.msg_interval_index
                self.msg_state = "HIDDEN"
                self.msg_interval_index += 1
                self.send_marker(
                    "CLASSIFICATION_START",
                    umbral=self.bci_umbral,
                    challenge=finished_interval + 1,
                )

    # ----- HUD y pantalla final -----
    HUD_MARGIN = 8
    HUD_CLOCK_PADDING = 8
    
    # ===== PANEL DE MENSAJES DE PROGRESO =====
    PROGRESS_PANEL_COLOR = (0, 0, 0)       # Color negro
    PROGRESS_PANEL_ALPHA = 100             # Transparencia: 0 invisible, 255 opaco
    PROGRESS_PANEL_RADIUS = 8              # Redondeado de las esquinas
    PROGRESS_PANEL_PADDING_X = 10          # Espacio horizontal entre texto y borde
    PROGRESS_PANEL_PADDING_Y = 8           # Espacio vertical entre texto y borde

    def _draw_hud(self, show_end):
        margin = self.HUD_MARGIN
        hud_visible = self.hearts_alpha > 0 and (not show_end or self.hearts_fading_out)

        # ===== GAMER TAG =====
        tag_height = 0
        if hud_visible:
            tag_surf = self.render_bitmap_text_surface(
                self.gamer_tag, self.bitmap_font_chibi, spacing=self.bitmap_spacing_chibi
            )
            tag_surf.set_alpha(int(self.hearts_alpha))
            self.display.blit(tag_surf, (margin, margin))
            tag_height = tag_surf.get_height()

        # ===== RELOJ =====
        if self.state == self.WAITING:
            progress = (self.time_limit - self.time_left) / self.time_limit
            progress = max(0.0, min(progress, 0.9999))
            clock_img = self.clock_frames[int(progress * len(self.clock_frames))]

            cy = margin + tag_height + (self.HUD_CLOCK_PADDING if tag_height > 0 else 0)
            self.display.blit(clock_img, (margin, cy))

        # ===== VIDAS =====
        if hud_visible:
            heart_idx = max(0, min(MAX_LIVES - self.lives, 3))
            heart_img = self.heart_small[heart_idx].copy()
            heart_img.set_alpha(int(self.hearts_alpha))
            self.display.blit(heart_img, (self.base_size[0] - heart_img.get_width() - margin, margin))

    def _draw_progress_messages(self, show_end):
        if not (
            self.state == self.RUNNING
            and self.msg_alpha > 0
            and not show_end
        ):
            return
    
        # --- TEXTOS DEL MENSAJE
        remaining = max(0, TOTAL_CHALLENGES - self.stop_index)
    
        texts = (
            "GLOBOS RESTANTES",
            str(remaining),
            "PUNTUACION",
            str(self.score),
        )
    
        s1_label, s1_val, s2_label, s2_val = [
            self.render_bitmap_text_surface(
                text,
                self.bitmap_font_white,
                spacing=self.bitmap_spacing,
            )
            for text in texts
        ]
    
        # --- DISTRIBUCIÓN CENTRADA DEL CONTENIDO
        center_x = self.base_size[0] // 2
        center_y = self.base_size[1] // 4
    
        row_gap = 6
        column_gap = 80
    
        label_column_width = max(
            s1_label.get_width(),
            s2_label.get_width(),
        )
    

        value_column_width = max(
            s1_val.get_width(),
            s2_val.get_width(),
        )
    
        content_width = (
            label_column_width
            + column_gap
            + value_column_width
        )
    
        content_left = center_x - content_width // 2
    
        x_label = content_left
    
        values_right = content_left + content_width
    
        x1_val = values_right - s1_val.get_width()
        x2_val = values_right - s2_val.get_width()
    
        row1_height = max(
            s1_label.get_height(),
            s1_val.get_height(),
        )
        row2_height = max(
            s2_label.get_height(),
            s2_val.get_height(),
        )
    
        content_height = row1_height + row_gap + row2_height
        content_top = center_y - content_height // 2
    
        y1_label = content_top + (
            row1_height - s1_label.get_height()
        ) // 2
    
        y1_val = content_top + (
            row1_height - s1_val.get_height()
        ) // 2
    
        second_row_top = content_top + row1_height + row_gap
    
        y2_label = second_row_top + (
            row2_height - s2_label.get_height()
        ) // 2
    
        y2_val = second_row_top + (
            row2_height - s2_val.get_height()
        ) // 2
    
        # --- RECTÁNGULOS DE LOS TEXTOS
        text_rects = [
            s1_label.get_rect(topleft=(x_label, y1_label)),
            s1_val.get_rect(topleft=(x1_val, y1_val)),
            s2_label.get_rect(topleft=(x_label, y2_label)),
            s2_val.get_rect(topleft=(x2_val, y2_val)),
        ]
    
        # --- PANEL TRANSPARENTE CENTRADO
        panel_rect = text_rects[0].unionall(text_rects[1:])
    
        panel_rect.inflate_ip(
            self.PROGRESS_PANEL_PADDING_X * 2,
            self.PROGRESS_PANEL_PADDING_Y * 2,
        )
    
        panel_surface = pygame.Surface(
            panel_rect.size,
            pygame.SRCALPHA,
        )
    
        panel_alpha = int(
            self.PROGRESS_PANEL_ALPHA
            * (self.msg_alpha / 255.0)
        )
    
        pygame.draw.rect(
            panel_surface,
            (
                self.PROGRESS_PANEL_COLOR[0],
                self.PROGRESS_PANEL_COLOR[1],
                self.PROGRESS_PANEL_COLOR[2],
                panel_alpha,
            ),
            panel_surface.get_rect(),
            border_radius=self.PROGRESS_PANEL_RADIUS,
        )
    
        self.display.blit(
            panel_surface,
            panel_rect.topleft,
        )
    
        # --- TRANSPARENCIA DE LOS TEXTOS
        for surface in (
            s1_label,
            s1_val,
            s2_label,
            s2_val,
        ):
            surface.set_alpha(int(self.msg_alpha))

        # --- DIBUJADO DE LOS TEXTOS
        self.display.blit(
            s1_label,
            (x_label, y1_label),
        )
    
        self.display.blit(
            s1_val,
            (x1_val, y1_val),
        )
    
        self.display.blit(
            s2_label,
            (x_label, y2_label),
        )
    
        self.display.blit(
            s2_val,
            (x2_val, y2_val),
        )

    def _draw_end_screen(self):
        """Pantalla final (WIN / GAME OVER) estilo Minecraft."""
        end_alpha = int(self.end_title_alpha)
        completed = sum(1 for ch in self.challenges if ch["scored"])

        # La fuente blanca se aplica solo a los niveles indicados arriba.
        # Se mantienen tamaños, posiciones y animación de transparencia.
        render = self.render_bitmap_text_surface
        white_text = self.selected_level in END_SCREEN_WHITE_TEXT_LEVELS
        font_normal = self.bitmap_font_white if white_text else self.bitmap_font
        font_big = self._end_font_big_white if white_text else self.bitmap_font_big
        font_mid = self._end_font_mid_white if white_text else self.bitmap_font_mid
        s_gr = render("GLOBOS ROTOS", font_normal, spacing=self.bitmap_spacing)
        s_completed = render(str(completed), font_normal, spacing=self.bitmap_spacing)
        s_pts = render("PUNTUACION", font_normal, spacing=self.bitmap_spacing)
        s_score = render(str(self.score), font_normal, spacing=self.bitmap_spacing)

        for s in (s_gr, s_completed, s_pts, s_score):
            s.set_alpha(end_alpha)
        
        # --- POSICIONES DE LOS RESULTADOS FINALES
        labels_left = 11 * 16
        values_right = 27 * 16
        
        row1_y = 11 * 16
        row2_y = 12 * 16
        
        completed_x = values_right - s_completed.get_width()
        score_x = values_right - s_score.get_width()
        
        self.display.blit(s_gr, (labels_left, row1_y))
        self.display.blit(s_pts, (labels_left, row2_y))
        self.display.blit(s_completed, (completed_x, row1_y))
        self.display.blit(s_score, (score_x, row2_y))

        # --- Títulos grandes
        if self.state == self.WIN:
            t1 = render("NIVEL", font_big, spacing=self.bitmap_spacing_big)
            t2 = render("COMPLETADO", font_mid, spacing=self.bitmap_spacing_mid)
        else:
            t1 = render("GAME", font_big, spacing=self.bitmap_spacing_big)
            t2 = render("OVER", font_big, spacing=self.bitmap_spacing_big)

        t1.set_alpha(end_alpha)
        t2.set_alpha(end_alpha)
        self.display.blit(t1, (11 * 16, 1 * 16))
        self.display.blit(t2, (11 * 16, 6 * 16))

    # =========================================================================
    # ENTRADA PARA LOS MENÚS
    # =========================================================================
    _MENU_KEY_FLAGS = {
        pygame.K_UP: "UP_KEY",
        pygame.K_DOWN: "DOWN_KEY",
        pygame.K_LEFT: "LEFT_KEY",
        pygame.K_RIGHT: "RIGHT_KEY",
        pygame.K_RETURN: "START_KEY",
        pygame.K_ESCAPE: "BACK_KEY",
    }

    def reset_keys(self):
        self.UP_KEY = False
        self.DOWN_KEY = False
        self.LEFT_KEY = False
        self.RIGHT_KEY = False
        self.START_KEY = False
        self.BACK_KEY = False

        self.TEXT_INPUT = ""
        self.BACKSPACE = False

    def check_events(self):
        self.reset_keys()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                self.playing = False
                return

            if event.type == pygame.TEXTINPUT:
                self.TEXT_INPUT += event.text

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F11:
                    self._toggle_fullscreen()
                elif event.key in self._MENU_KEY_FLAGS:
                    setattr(self, self._MENU_KEY_FLAGS[event.key], True)
                elif event.key in (pygame.K_BACKSPACE, pygame.K_DELETE):
                    self.BACKSPACE = True


# ===== EJECUTABLE =====

if __name__ == "__main__":
    Game().run()