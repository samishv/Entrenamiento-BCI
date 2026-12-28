import os
import sys
import pygame
import csv
import re
import unicodedata
from collections import defaultdict

ENTORNO = "vscode"   # "vscode" | "spyder"

if ENTORNO == "vscode":
    try:
        _CARPETA_JUEGO = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        _CARPETA_JUEGO = os.path.abspath(os.path.join(os.getcwd(), "Juego"))
    os.chdir(_CARPETA_JUEGO)            
    if _CARPETA_JUEGO not in sys.path:      
        sys.path.insert(0, _CARPETA_JUEGO)
        

class Menu:
    def __init__(self, game):
        self.game = game
        self.run_display = True
        self.state = None

        # ===== CONSTANTE DE DESPLAZAMIENTO VERTICAL (SIN ESTO NO CUADRAN LOS PX) =====
        self.offset_y = 5

    def _scale_pixel_surface(self, surface, scale):
        """Escala texto o imagen sin suavizado para conservar el pixel art."""
        scale = max(0.01, float(scale))
        width = max(1, round(surface.get_width() * scale))
        height = max(1, round(surface.get_height() * scale))
        return pygame.transform.scale(surface, (width, height))

    def _load_menu_image(self, image_path, image_size):
        """Carga una imagen del menu y evita cerrar el juego si no existe."""
        try:
            image = pygame.image.load(image_path).convert_alpha()
            return pygame.transform.scale(image, image_size)
        except (FileNotFoundError, pygame.error) as error:
            print(f"[MENU] No se pudo cargar la imagen {image_path}: {error}")
            return pygame.Surface(image_size, pygame.SRCALPHA)

    def _draw_secondary_title(self, text):
        """Dibuja un titulo secundario, dos lineas y un copo de nieve."""
        mid_w, _ = self.game.display.get_rect().center
        title = self.game.render_bitmap_text_surface(text, self.game.bitmap_font_white, spacing=self.game.bitmap_spacing,)
        title = self._scale_pixel_surface(title, self.TITLE_SCALE)
        self.game.display.blit(title, title.get_rect(center=(mid_w, self.TITLE_Y + self.offset_y)),)
        line_y = self.DECORATION_LINE_Y + self.offset_y
        pygame.draw.line(self.game.display, (255, 255, 255), (self.LEFT_LINE_START_X, line_y), (self.LEFT_LINE_END_X, line_y), self.DECORATION_LINE_WIDTH,)
        pygame.draw.line(self.game.display, (255, 255, 255), (self.RIGHT_LINE_START_X, line_y), (self.RIGHT_LINE_END_X, line_y), self.DECORATION_LINE_WIDTH,)
        snowflake_rect = self.snowflake_image.get_rect(center=(mid_w, line_y))
        self.game.display.blit(self.snowflake_image, snowflake_rect)

    def _draw_scaled_back_option(self, center_x):
        """Dibuja VOLVER con la escala propia del menu."""
        volver = self.game.render_bitmap_text_surface(
            "VOLVER", self.game.bitmap_font_white, spacing=self.game.bitmap_spacing,
        )
        volver = self._scale_pixel_surface(volver, self.BACK_TEXT_SCALE)
        volver_rect = volver.get_rect(center=(center_x, self.BACK_Y))
        self.game.display.blit(volver, volver_rect)
        return volver_rect

    def draw_cursor(self, option_rect):
        cursor = self.game.render_bitmap_text_surface(
            ">", self.game.bitmap_font_white, spacing=self.game.bitmap_spacing
        )
        cursor_rect = cursor.get_rect(midright=(option_rect.left - 10, option_rect.centery))
        self.game.display.blit(cursor, cursor_rect)

    def blit_screen(self):
        self.game.screen.fill((0, 0, 0))
        scaled = pygame.transform.scale(self.game.display, self.game.blit_size)
        self.game.screen.blit(scaled, self.game.blit_offset)
        pygame.display.update()
        self.game.reset_keys()
        self.game.clock.tick(60)


# ===== MENU PRINCIPAL =====
class MainMenu(Menu):

    # =========================================================
    # DISTRIBUCION VISUAL DEL MENU PRINCIPAL
    # =========================================================
    # --- TITULO
    TITLE_X = 240
    TITLE_Y = 28
    TITLE_SCALE = 2 

    # --- DECORACION DEBAJO DEL TITULO
    MOUNTAIN_X = 240
    MOUNTAIN_Y = 50
    MOUNTAIN_WIDTH = 20
    MOUNTAIN_HEIGHT = 20
    LEFT_LINE_START_X = 140
    LEFT_LINE_END_X = 225
    RIGHT_LINE_START_X = 255
    RIGHT_LINE_END_X = 340
    DECORATION_LINE_Y = 50
    DECORATION_LINE_WIDTH = 2

    # --- TARJETAS
    LEVELS_CARD_X = 85
    CONFIG_CARD_X = 240
    LEADERBOARD_CARD_X = 395
    CARDS_Y = 85
    CARD_WIDTH = 120
    CARD_HEIGHT = 130
    
    CARD_BACKGROUND_COLOR = (40, 70, 100)
    # CARD_BACKGROUND_COLOR = (0, 0, 0)
    CARD_BACKGROUND_ALPHA = 120
    
    CARD_BORDER_COLOR = (255, 255, 255)
    CARD_BORDER_ALPHA = 200
    CARD_BORDER_WIDTH = 2

    # --- IMAGENES DENTRO DE LAS TARJETAS
    CARD_IMAGE_Y = 137
    CARD_IMAGE_WIDTH = 80
    CARD_IMAGE_HEIGHT = 80

    # --- NOMBRES DE LAS OPCIONES
    CARD_LABEL_Y = 195

    # --- INDICACIONES INFERIORES
    CONTROLS_TEXT_SCALE = 0.7
    CONTROLS_Y = 245
    MOVE_CONTROL_X = 200
    ACCEPT_CONTROL_X = 280

    # ===== CIERRE MANTENIENDO ESC EN MENU PRINCIPAL =====
    EXIT_HOLD_SECONDS = 1        # Tiempo necesario para salir
    EXIT_PANEL_CENTER_X = 240      # Posicion horizontal del centro
    EXIT_PANEL_CENTER_Y = 135      # Posicion vertical del centro
    EXIT_PANEL_WIDTH = 250
    EXIT_PANEL_HEIGHT = 50
    EXIT_PANEL_COLOR = (0, 0, 0)
    EXIT_PANEL_ALPHA = 175         # 0 transparente, 255 opaco
    EXIT_PANEL_RADIUS = 5
    EXIT_TEXT = "MANTEN ESC PARA SALIR"
    EXIT_TEXT_SCALE = 1.0
    EXIT_TEXT_OFFSET_Y = -10        # Respecto al centro del panel
    EXIT_TEXT_COLOR = (255, 255, 255)
    EXIT_BAR_WIDTH = 210
    EXIT_BAR_HEIGHT = 10
    EXIT_BAR_OFFSET_Y = 10          # Respecto al centro del panel
    EXIT_BAR_BACKGROUND = (35, 55, 75)
    EXIT_BAR_FILL = (125, 215, 245)
    EXIT_BAR_BORDER = (255, 255, 255)
    EXIT_BAR_BORDER_WIDTH = 1

    # =========================================================
    # RUTAS DE LAS IMAGENES
    # =========================================================
    MAP_IMAGE_PATH = os.path.join("data", "images", "menu", "map.png")
    GEAR_IMAGE_PATH = os.path.join("data", "images", "menu", "gear.png")
    LEADERBOARD_IMAGE_PATH = os.path.join("data", "images", "menu", "leaderboard.png")
    MOUNTAIN_IMAGE_PATH = os.path.join("data", "images", "menu", "snowflake.png")

    def __init__(self, game):
        super().__init__(game)
        self.options = ["NIVELES", "CONFIG.", "LEADERBOARD"]
        self.index = 0
        self.exit_hold_start_ms = None
        self.exit_esc_down = False
        self.exit_text_font = None

        self.map_image = self._load_menu_image(self.MAP_IMAGE_PATH,(self.CARD_IMAGE_WIDTH, self.CARD_IMAGE_HEIGHT),)
        self.gear_image = self._load_menu_image(self.GEAR_IMAGE_PATH,(self.CARD_IMAGE_WIDTH, self.CARD_IMAGE_HEIGHT),)
        self.leaderboard_image = self._load_menu_image(self.LEADERBOARD_IMAGE_PATH,(self.CARD_IMAGE_WIDTH, self.CARD_IMAGE_HEIGHT),)
        self.mountain_image = self._load_menu_image(self.MOUNTAIN_IMAGE_PATH,(self.MOUNTAIN_WIDTH, self.MOUNTAIN_HEIGHT),)

    def _load_menu_image(self, image_path, image_size):
        """Carga y escala una imagen del menu."""
        try:
            image = pygame.image.load(image_path).convert_alpha()
            image = pygame.transform.scale(image, image_size,)
            return image

        except (FileNotFoundError, pygame.error) as error:
            print(f"[MENU] No se pudo cargar la imagen {image_path}: {error}")
            return pygame.Surface(image_size, pygame.SRCALPHA,)

    def _scale_pixel_surface(self, surface, scale):
        """Escala una superficie sin utilizar suavizado."""
        scale = max(0.01, float(scale))
        scaled_width = max(1, round(surface.get_width() * scale))
        scaled_height = max(1, round(surface.get_height() * scale))
        return pygame.transform.scale(surface, (scaled_width, scaled_height))

    def _get_card_rect(self, center_x):
        """Devuelve el rectángulo de una tarjeta a partir de su centro horizontal."""
        return pygame.Rect(center_x - self.CARD_WIDTH // 2, self.CARDS_Y, self.CARD_WIDTH, self.CARD_HEIGHT)

    def _draw_title(self):
        """Dibuja RAPPINGU al doble sin aplicar suavizado."""
        title = self.game.render_bitmap_text_surface(
            "RAPPINGU", self.game.bitmap_font_white, spacing=self.game.bitmap_spacing
        )
        title = self._scale_pixel_surface(title, self.TITLE_SCALE)
        title_rect = title.get_rect(center=(self.TITLE_X, self.TITLE_Y + self.offset_y))
        self.game.display.blit(title, title_rect)

    def _draw_title_decoration(self):
        """Dibuja: -------- [montaña] --------"""
        line_y = self.DECORATION_LINE_Y + self.offset_y
        pygame.draw.line(self.game.display, (255, 255, 255), (self.LEFT_LINE_START_X, line_y), (self.LEFT_LINE_END_X, line_y), self.DECORATION_LINE_WIDTH)
        pygame.draw.line(self.game.display, (255, 255, 255), (self.RIGHT_LINE_START_X, line_y), (self.RIGHT_LINE_END_X, line_y), self.DECORATION_LINE_WIDTH)
        mountain_rect = self.mountain_image.get_rect(center=(self.MOUNTAIN_X, self.MOUNTAIN_Y + self.offset_y))
        self.game.display.blit(self.mountain_image, mountain_rect)

    def _draw_card(self, center_x, image, label_text):
        """Dibuja una tarjeta completa (Fondo, Icono, Nombre, Borde)."""
        card_rect = self._get_card_rect(center_x)
        # Fondo con transparencia
        fondo = pygame.Surface(card_rect.size, pygame.SRCALPHA)
        fondo.fill((*self.CARD_BACKGROUND_COLOR, self.CARD_BACKGROUND_ALPHA))
        self.game.display.blit(fondo, card_rect.topleft)
        # Imagen
        image_rect = image.get_rect(center=(center_x, self.CARD_IMAGE_Y))
        self.game.display.blit(image, image_rect)
        # Nombre
        label = self.game.render_bitmap_text_surface(
            label_text,
            self.game.bitmap_font_white,
            spacing=self.game.bitmap_spacing
        )
        label_rect = label.get_rect(center=(center_x, self.CARD_LABEL_Y))
        self.game.display.blit(label, label_rect)
        # Borde con transparencia independiente
        borde = pygame.Surface(card_rect.size, pygame.SRCALPHA)
        pygame.draw.rect(
            borde,
            (*self.CARD_BORDER_COLOR, self.CARD_BORDER_ALPHA),
            borde.get_rect(),
            self.CARD_BORDER_WIDTH
        )
        self.game.display.blit(borde, card_rect.topleft)
        return card_rect.union(label_rect)

    def _draw_controls(self):
        """Dibuja las indicaciones inferiores."""
        move_text = self.game.render_bitmap_text_surface("<> MOVER", self.game.bitmap_font_white, spacing=self.game.bitmap_spacing)
        accept_text = self.game.render_bitmap_text_surface("ENTER", self.game.bitmap_font_white, spacing=self.game.bitmap_spacing)

        move_text = self._scale_pixel_surface(move_text, self.CONTROLS_TEXT_SCALE)
        accept_text = self._scale_pixel_surface(accept_text, self.CONTROLS_TEXT_SCALE)

        move_rect = move_text.get_rect(center=(self.MOVE_CONTROL_X, self.CONTROLS_Y))
        accept_rect = accept_text.get_rect(center=(self.ACCEPT_CONTROL_X, self.CONTROLS_Y))

        self.game.display.blit(move_text, move_rect)
        self.game.display.blit(accept_text, accept_rect)

    def _update_exit_hold(self):
        """Detecta ESC continuo y cancela si se suelta o pierde el foco."""
        if not pygame.key.get_focused():
            self.exit_hold_start_ms = None
            self.exit_esc_down = False
            return
        if not self.exit_esc_down or not pygame.key.get_pressed()[pygame.K_ESCAPE]:
            self.exit_hold_start_ms = None
            self.exit_esc_down = False
            return
        if self.exit_hold_start_ms is None:
            self.exit_hold_start_ms = pygame.time.get_ticks()
        if pygame.time.get_ticks() - self.exit_hold_start_ms >= max(0.1, self.EXIT_HOLD_SECONDS) * 1000:
            self.game.running = False
            self.run_display = False

    def _draw_exit_indicator(self):
        if self.exit_hold_start_ms is None:
            return
        duration_ms = max(100, self.EXIT_HOLD_SECONDS * 1000)
        progress = max(0.0, min(1.0, (pygame.time.get_ticks() - self.exit_hold_start_ms) / duration_ms))
        panel = pygame.Rect(0, 0, max(1, self.EXIT_PANEL_WIDTH), max(1, self.EXIT_PANEL_HEIGHT))
        panel.center = (self.EXIT_PANEL_CENTER_X, self.EXIT_PANEL_CENTER_Y)
        overlay = pygame.Surface(panel.size, pygame.SRCALPHA)
        pygame.draw.rect(overlay, (*self.EXIT_PANEL_COLOR, max(0, min(255, self.EXIT_PANEL_ALPHA))),
                         overlay.get_rect(), border_radius=max(0, self.EXIT_PANEL_RADIUS))
        self.game.display.blit(overlay, panel.topleft)
        # Se reutiliza la fuente bitmap existente y se colorea sin suavizado.
        text = self.game.render_bitmap_text_surface(self.EXIT_TEXT, self.game.bitmap_font_white,
                                                     spacing=self.game.bitmap_spacing)
        text = self._scale_pixel_surface(text, self.EXIT_TEXT_SCALE)
        if self.EXIT_TEXT_COLOR != (255, 255, 255):
            mask = pygame.mask.from_surface(text)
            text = mask.to_surface(setcolor=(*self.EXIT_TEXT_COLOR, 255), unsetcolor=(0, 0, 0, 0)).convert_alpha()
        self.game.display.blit(text, text.get_rect(center=(panel.centerx, panel.centery + self.EXIT_TEXT_OFFSET_Y)))
        bar = pygame.Rect(0, 0, max(1, self.EXIT_BAR_WIDTH), max(1, self.EXIT_BAR_HEIGHT))
        bar.center = (panel.centerx, panel.centery + self.EXIT_BAR_OFFSET_Y)
        pygame.draw.rect(self.game.display, self.EXIT_BAR_BACKGROUND, bar)
        fill_width = round(bar.width * progress)
        if fill_width:
            pygame.draw.rect(self.game.display, self.EXIT_BAR_FILL,
                             (bar.x, bar.y, fill_width, bar.height))
        if self.EXIT_BAR_BORDER_WIDTH > 0:
            pygame.draw.rect(self.game.display, self.EXIT_BAR_BORDER, bar, self.EXIT_BAR_BORDER_WIDTH)

    def display_menu(self):
        self.run_display = True
        self.exit_hold_start_ms = None
        self.exit_esc_down = False
        while self.run_display and self.game.running:
            self.game.check_events()
            if not self.game.running:
                break
            # BACK_KEY no se usa en este menu: ESC solo inicia la salida prolongada.
            if self.game.BACK_KEY and pygame.key.get_focused():
                self.exit_esc_down = True
            self._update_exit_hold()
            if not self.game.running:
                break
            self.check_input()

            self.game.display.blit(self.game.menu_bg, (0, 0))
            self._draw_title()
            self._draw_title_decoration()

            levels_option_rect = self._draw_card(center_x=self.LEVELS_CARD_X, image=self.map_image, label_text="NIVELES")
            config_option_rect = self._draw_card(center_x=self.CONFIG_CARD_X, image=self.gear_image, label_text="CONFIG.")

            leaderboard_option_rect = self._draw_card(center_x=self.LEADERBOARD_CARD_X, image=self.leaderboard_image, label_text="RANK")
            option_rects = [levels_option_rect, config_option_rect, leaderboard_option_rect]
            self.draw_cursor(option_rects[self.index])
            self._draw_controls()
            self._draw_exit_indicator()
            self.blit_screen()

    def check_input(self):
        """Navegacion circular entre las tres tarjetas."""
        if self.game.RIGHT_KEY or self.game.DOWN_KEY:
            self.index = (self.index + 1) % len(self.options)
        elif self.game.LEFT_KEY or self.game.UP_KEY:
            self.index = (self.index - 1) % len(self.options)
        if self.game.START_KEY:
            choice = self.options[self.index]
            if choice == "NIVELES":
                self.game.curr_menu = self.game.levels_menu
            elif choice == "CONFIG.":
                self.game.curr_menu = self.game.config_menu
            else:
                self.game.curr_menu = self.game.leaderboard_menu
            self.run_display = False


# ===== VENTANA MENU DE CONFIG =====
class ConfigMenu(Menu):
    # ===== DISTRIBUCION VISUAL DEL MENU DE CONFIGURACION =====
    TITLE_Y = 20
    TITLE_SCALE = 1.5
    DECORATION_LINE_Y = 40
    DECORATION_LINE_WIDTH = 2
    LEFT_LINE_START_X = 115
    LEFT_LINE_END_X = 225
    RIGHT_LINE_START_X = 255
    RIGHT_LINE_END_X = 365
    SNOWFLAKE_SIZE = 16
    SNOWFLAKE_IMAGE_PATH = os.path.join("data", "images", "menu", "snowflake.png")
    NICKNAME_Y = 82
    NICKNAME_LINE = (280, 440)
    OPTIONS_X = 120
    BT_Y = 132
    MODE_Y = 172
    COLOR_Y = 212
    BACK_TEXT_SCALE = 0.7
    BACK_Y = 250

    # =========================================================
    # TARJETA DE PREVISUALIZACION
    # =========================================================
    PREVIEW_RECT = pygame.Rect(300, 107, 120, 120)
    COLOR_PREVIEW_FRAME_MS = 300
    HAND_PREVIEW_FRAME_MS = 100
    ARIADNE_PREVIEW_FRAME_MS = 17

    # =========================================================
    # ESCALAS DE LAS ANIMACIONES
    # =========================================================
    COLOR_PREVIEW_SCALE = 2.0
    HAND_PREVIEW_SCALE = 1.0
    ARIADNE_PREVIEW_SCALE = 1.0
    HAND_RIGHT_PREVIEW_FOLDER = os.path.join("data", "images", "entities", "hand_right")
    HAND_ZERO_PREVIEW_FOLDER = os.path.join("data", "images", "entities", "hand_zero")
    HAND_LEFT_PREVIEW_FOLDER = os.path.join("data", "images", "entities", "hand_left")
    ARIADNE_PREVIEW_FOLDER = os.path.join("data", "images", "entities", "disp_vib")
    ARIADNE_OFF_IMAGE_PATH = os.path.join("data", "images", "menu", "disp_vib_off.png")

    def __init__(self, game):
        super().__init__(game)
        self.state = "VOLVER"
        self.nickname_buffer = ""
        self.max_nickname_len = 20
        self.cursor_blink_ms = 500
        self.snowflake_image = self._load_menu_image(self.SNOWFLAKE_IMAGE_PATH,(self.SNOWFLAKE_SIZE, self.SNOWFLAKE_SIZE),)

        # =========================================================
        # ESTADO DE LA PREVISUALIZACION
        # =========================================================
        self.preview_state = "COLOR"
        self.preview_animation_key = None
        self.preview_animation_start_ms = pygame.time.get_ticks()
        self.preview_color = None
        self.preview_idle_frames = []
        self.preview_external_frames_loaded = False
        self.preview_hand_right_frames = []
        self.preview_hand_left_frames = []
        self.preview_hand_zero_frames = [] 
        self.preview_ariadne_frames = []
        self.preview_ariadne_off_frames = []

    def display_menu(self):
        self.run_display = True
        pygame.key.start_text_input()
        pygame.key.set_repeat(300, 35)
        self.nickname_buffer = self.game.gamer_tag

        while self.run_display:
            self.game.check_events()
            if self.game.TEXT_INPUT:
                self.nickname_buffer += self.game.TEXT_INPUT
            if self.game.BACKSPACE and len(self.nickname_buffer) > 0:
                self.nickname_buffer = self.nickname_buffer[:-1]
            allowed = set(self.game.bitmap_charset)
            self.nickname_buffer = "".join(ch for ch in self.nickname_buffer if ch in allowed)
            self.nickname_buffer = self.nickname_buffer[:self.max_nickname_len]
            self.check_input()
            self._update_preview_state()
            self.game.display.blit(self.game.menu_bg, (0, 0))
            mid_w, _ = self.game.display.get_rect().center

            self._draw_secondary_title("CONFIGURACION")

            nick_label = self.game.render_bitmap_text_surface("NICKNAME", self.game.bitmap_font_white, spacing=self.game.bitmap_spacing,)
            self.game.display.blit(nick_label, nick_label.get_rect(center=(self.OPTIONS_X, self.NICKNAME_Y-1)),)
            self._draw_nickname_field()

            bt_rect = self._draw_bt_switch(self.OPTIONS_X, self.BT_Y)
            mode_rect = self._draw_hand_mode(self.OPTIONS_X, self.MODE_Y)
            color_rect = self._draw_player_color(self.OPTIONS_X, self.COLOR_Y)

            self._draw_player_preview()

            volver_rect = self._draw_scaled_back_option(mid_w)
            option_rects = {"BT": bt_rect, "MODO": mode_rect, "COLOR": color_rect, "VOLVER": volver_rect,}
            self.draw_cursor(option_rects[self.state])
            self.blit_screen()

        pygame.key.stop_text_input()
        pygame.key.set_repeat()

    def _draw_nickname_field(self):
        """Dibuja el nickname sobre una linea, como en el boceto."""
        line_left, line_right = self.NICKNAME_LINE
        y = self.NICKNAME_Y
        pygame.draw.line(self.game.display, (255, 255, 255), (line_left, y + 9), (line_right, y + 9), 1,)

        if self.nickname_buffer:
            nickname = self.game.render_bitmap_text_surface(self.nickname_buffer, self.game.bitmap_font_white, spacing=self.game.bitmap_spacing,)
            nickname_rect = nickname.get_rect(midbottom=((line_left + line_right) // 2, y + 7))
            self.game.display.blit(nickname, nickname_rect)
        else:
            nickname_rect = None

        if (pygame.time.get_ticks() // self.cursor_blink_ms) % 2 == 0:
            caret = self.game.render_bitmap_text_surface("|", self.game.bitmap_font_white, spacing=self.game.bitmap_spacing,)
            if nickname_rect:
                caret_rect = caret.get_rect(midleft=(nickname_rect.right + 2, nickname_rect.centery))
            else:
                caret_rect = caret.get_rect(center=((line_left + line_right) // 2, y-3))
            self.game.display.blit(caret, caret_rect)

    def _load_preview_folder(self, folder_path):
        """ Carga todas las imagenes PNG """
        if not os.path.isdir(folder_path):
            print("[MENU] No se encontro la carpeta de previsualizacion:",folder_path,)
            return []

        image_names = sorted(file_name for file_name in os.listdir(folder_path) if file_name.lower().endswith(".png"))
        frames = []

        for image_name in image_names:
            image_path = os.path.join(folder_path, image_name)
            try:
                frame = pygame.image.load(image_path).convert_alpha()
                frames.append(frame)
            except pygame.error as error:
                print(f"[MENU] No se pudo cargar {image_path}: {error}")
        return frames


    def _load_external_preview_frames(self):
        """Carga una sola vez las animaciones y la imagen estática de ARIADNE."""
        if self.preview_external_frames_loaded:
            return
        self.preview_hand_right_frames = self._load_preview_folder(self.HAND_RIGHT_PREVIEW_FOLDER)
        self.preview_hand_left_frames = self._load_preview_folder(self.HAND_LEFT_PREVIEW_FOLDER)
        self.preview_hand_zero_frames = self._load_preview_folder(self.HAND_ZERO_PREVIEW_FOLDER)
        self.preview_ariadne_frames = self._load_preview_folder(self.ARIADNE_PREVIEW_FOLDER)
        try:
            ariadne_off_image = pygame.image.load(self.ARIADNE_OFF_IMAGE_PATH).convert_alpha()
            self.preview_ariadne_off_frames = [ariadne_off_image]
    
        except (FileNotFoundError, pygame.error) as error:
            print(f"[MENU] No se pudo cargar " f"{self.ARIADNE_OFF_IMAGE_PATH}: {error}")
            self.preview_ariadne_off_frames = []
        self.preview_external_frames_loaded = True

    def _update_preview_state(self):
        """ Actualiza el contenido de la tarjeta segun la opcion """
        if self.state in ("BT", "MODO", "COLOR"):
            self.preview_state = self.state

    def _get_current_preview_animation(self):
        """ Devuelve: animation_key, frames, frame_duration_ms, preview_scale """
        if self.preview_state == "COLOR":
            self._refresh_preview_frames()
            animation_key = ("COLOR", self.game.player_color,)
            return (animation_key, self.preview_idle_frames, self.COLOR_PREVIEW_FRAME_MS, self.COLOR_PREVIEW_SCALE,)

        if self.preview_state == "MODO":
            if self.game.hand_mode == "ZURDO":
                animation_key = ("MODO", "ZURDO")
                frames = self.preview_hand_left_frames
            elif self.game.hand_mode == "SIN MANO":
                animation_key = ("MODO", "SIN MANO")
                frames = self.preview_hand_zero_frames
            else:
                animation_key = ("MODO", "DIESTRO")
                frames = self.preview_hand_right_frames
            return (animation_key, frames, self.HAND_PREVIEW_FRAME_MS, self.HAND_PREVIEW_SCALE,)

        if self.preview_state == "BT":
            if getattr(self.game, "ble_status", "OFF") in (
                "CONNECTING",
                "CONNECTED"
            ):
                animation_key = ("BT", "ON")
                frames = self.preview_ariadne_frames
                frame_duration_ms = self.ARIADNE_PREVIEW_FRAME_MS
            else:
                animation_key = ("BT", "OFF")
                frames = self.preview_ariadne_off_frames
                frame_duration_ms = 1000
            return (animation_key,frames,frame_duration_ms,self.ARIADNE_PREVIEW_SCALE,)
        
        self._refresh_preview_frames()
        return (("COLOR", self.game.player_color),self.preview_idle_frames, self.COLOR_PREVIEW_FRAME_MS, self.COLOR_PREVIEW_SCALE,)

    def _refresh_preview_frames(self):
        """Recolorea el idle solo cuando cambia el color seleccionado."""
        if self.preview_color == self.game.player_color and self.preview_idle_frames:
            return

        self.preview_idle_frames = self.game._recolor_player_images(self.game.original_player_images["idle"],self.game.player_color,)
        self.preview_color = self.game.player_color

    def _draw_player_preview(self):
        """Dibuja la tarjeta de previsualizacion."""
        preview_rect = self.PREVIEW_RECT
        self._load_external_preview_frames()
        preview_bg = pygame.Surface(preview_rect.size, pygame.SRCALPHA)
        preview_bg.fill((40, 70, 100, 120))
        self.game.display.blit(preview_bg, preview_rect.topleft)
        pygame.draw.rect(self.game.display, (255, 255, 255), preview_rect, 2)
        animation_key, frames, frame_duration_ms, preview_scale = self._get_current_preview_animation()
        
        if animation_key != self.preview_animation_key:
            self.preview_animation_key = animation_key
            self.preview_animation_start_ms = pygame.time.get_ticks()
            
        if not frames:
            return
            
        frame_duration_ms = max(1, frame_duration_ms)
        elapsed_ms = pygame.time.get_ticks() - self.preview_animation_start_ms
        frame_index = (elapsed_ms // frame_duration_ms) % len(frames)
        frame = frames[frame_index]
        frame_width = frame.get_width()
        frame_height = frame.get_height()
        
        if frame_width <= 0 or frame_height <= 0:
            return
            
        preview_scale = max(0.01, preview_scale)
        scaled_width = max(1, round(frame_width * preview_scale))
        scaled_height = max(1, round(frame_height * preview_scale))
        preview_frame = pygame.transform.scale(frame, (scaled_width, scaled_height))
        frame_rect = preview_frame.get_rect(center=preview_rect.center)
        self.game.display.blit(preview_frame, frame_rect)

    def _draw_bt_switch(self, x, y):
        """Dibuja ARIADNE junto con su estado ON/OFF."""
        status = getattr(self.game, "ble_status", "OFF")

        if status == "CONNECTED":
            text_str = "ON"
            box_color = (0, 200, 80)

        elif status == "CONNECTING":
            text_str = "..."
            box_color = (220, 150, 0)

        elif status == "ERROR":
            text_str = "ERROR"
            box_color = (200, 40, 40)

        else:
            text_str = "OFF"
            box_color = (0, 0, 0)

        label = self.game.render_bitmap_text_surface("ARIADNE", self.game.bitmap_font_white, spacing=self.game.bitmap_spacing)
        switch_text = self.game.render_bitmap_text_surface(text_str, self.game.bitmap_font_white, spacing=self.game.bitmap_spacing)

        spacing_between = 4
        padding_x, padding_y = 4, 2
        
        box_w = switch_text.get_width() + (padding_x * 2)
        box_h = switch_text.get_height() + (padding_y * 2)
        total_width = label.get_width() + spacing_between + box_w
        start_x = x - total_width // 2

        label_rect = label.get_rect(midleft=(start_x, y))
        box_rect = pygame.Rect(label_rect.right + spacing_between, y - box_h // 2, box_w, box_h)
        
        self.game.display.blit(label, label_rect)
        pygame.draw.rect(self.game.display, box_color, box_rect, border_radius=3)
        self.game.display.blit(switch_text, switch_text.get_rect(center=box_rect.center))
        
        return label_rect.union(box_rect)

    def _draw_hand_mode(self, x, y):
        """Dibuja unicamente DIESTRO o ZURDO."""
        mode_surface = self.game.render_bitmap_text_surface(self.game.hand_mode,self.game.bitmap_font_white, spacing=self.game.bitmap_spacing,)
        mode_rect = mode_surface.get_rect(center=(x, y))
        self.game.display.blit(mode_surface, mode_rect)
        return mode_rect

    def _draw_player_color(self, x, y):
        """Dibuja el nombre del color sobre su cuadro de color."""
        color_surface = self.game.render_bitmap_text_surface(self.game.player_color, self.game.bitmap_font_white, spacing=self.game.bitmap_spacing,)
        padding_x, padding_y = 4, 2
        color_box_rect = pygame.Rect(
            x - (color_surface.get_width() + padding_x * 2) // 2,
            y - (color_surface.get_height() + padding_y * 2) // 2,
            color_surface.get_width() + padding_x * 2,
            color_surface.get_height() + padding_y * 2,
        )
        pygame.draw.rect(self.game.display, self.game.get_player_menu_color(), color_box_rect, border_radius=3,)
        self.game.display.blit(color_surface, color_surface.get_rect(center=color_box_rect.center),)
        return color_box_rect

    def check_input(self):
        """ Navegacion vertical: ARIADNE -> MODO -> COLOR -> VOLVER """
        options = ["BT", "MODO", "COLOR", "VOLVER"]
        current_index = options.index(self.state)

        if self.game.DOWN_KEY:
            self.state = options[(current_index + 1) % len(options)]
        elif self.game.UP_KEY:
            self.state = options[(current_index - 1) % len(options)]

        if self.state == "BT":
            if (
                self.game.LEFT_KEY
                or self.game.RIGHT_KEY
                or self.game.START_KEY
            ):
                new_state = not self.game.bluetooth_enabled
                self.game.bluetooth_enabled = new_state

                if new_state:
                    # Empieza a buscar/conectar desde el menú.
                    # Cuando conecte, enviará una vibración de prueba.
                    self.game.start_ble_if_needed(
                        test_vibration=True
                    )
                else:
                    self.game.stop_ble()
                
        elif self.state == "MODO":
            if self.game.RIGHT_KEY or self.game.START_KEY:
                self.game.toggle_hand_mode(1)
            elif self.game.LEFT_KEY:
                self.game.toggle_hand_mode(-1)
                
        elif self.state == "COLOR":
            if self.game.RIGHT_KEY or self.game.START_KEY:
                self.game.next_player_color()
            elif self.game.LEFT_KEY:
                self.game.previous_player_color()
                
        elif self.state == "VOLVER":
            if self.game.START_KEY:
                self._save_and_return()

        if self.game.BACK_KEY:
            self._save_and_return()

    def _save_and_return(self):
        cleaned = self.nickname_buffer.strip()
        if cleaned:
            self.game.gamer_tag = cleaned
        self.game.curr_menu = self.game.main_menu
        self.run_display = False

# ===== VENTANA NIVELES =====
class LevelsMenu(Menu):
    """Seis niveles distribuidos en dos filas de tres tarjetas."""
    TITLE_Y = 20
    TITLE_SCALE = 1.5
    DECORATION_LINE_Y = 40
    DECORATION_LINE_WIDTH = 2
    LEFT_LINE_START_X = 175
    LEFT_LINE_END_X = 225
    RIGHT_LINE_START_X = 255
    RIGHT_LINE_END_X = 305
    SNOWFLAKE_SIZE = 16
    SNOWFLAKE_IMAGE_PATH = os.path.join("data", "images", "menu", "snowflake.png")
    LEVEL_CENTERS_X = (90, 240, 390)
    LEVEL_ROWS_Y = (65-1, 153+1)
    LEVEL_CARD_WIDTH = 128
    LEVEL_CARD_HEIGHT = 72
    LEVEL_CARD_PADDING = 5
    LEVEL_LABEL_OFFSET_Y = 80
    BACK_TEXT_SCALE = 0.7
    BACK_Y = 255
    CARD_BACKGROUND_COLOR = (40, 70, 100)
    CARD_BACKGROUND_ALPHA = 120
    CARD_BORDER_COLOR = (255, 255, 255)
    CARD_BORDER_ALPHA = 200
    CARD_BORDER_WIDTH = 2

    def __init__(self, game):
        super().__init__(game)
        self.options = [f"NIVEL {i}" for i in range(1, 7)] + ["VOLVER"]
        self.index = 0
        self.snowflake_image = self._load_menu_image(
            self.SNOWFLAKE_IMAGE_PATH, (self.SNOWFLAKE_SIZE, self.SNOWFLAKE_SIZE))
        self.level_preview_layers = {
            level: self._load_level_preview_layers(level) for level in range(1, 7)
        }

    def _load_level_preview_layers(self, level_id):
        folder = os.path.join("data", "images", "background", f"level{level_id}")
        size = (self.LEVEL_CARD_WIDTH - 2 * self.LEVEL_CARD_PADDING,
                self.LEVEL_CARD_HEIGHT - 2 * self.LEVEL_CARD_PADDING)
        layers = []
        for number in range(1, 5):
            path = os.path.join(folder, f"{number:02d}.png")
            layers.append(self._load_menu_image(path, size))
        return layers

    def _option_rect(self, level_id):
        row, col = divmod(level_id - 1, 3)
        cx = self.LEVEL_CENTERS_X[col]
        y = self.LEVEL_ROWS_Y[row]
        card = pygame.Rect(cx - self.LEVEL_CARD_WIDTH // 2, y,
                           self.LEVEL_CARD_WIDTH, self.LEVEL_CARD_HEIGHT)
        # Fondo azul con transparencia, detras de la previsualizacion.
        background = pygame.Surface(card.size, pygame.SRCALPHA)
        background.fill((*self.CARD_BACKGROUND_COLOR, self.CARD_BACKGROUND_ALPHA))
        self.game.display.blit(background, card.topleft)
        inner = card.inflate(-2 * self.LEVEL_CARD_PADDING, -2 * self.LEVEL_CARD_PADDING)
        for layer in self.level_preview_layers[level_id]:
            self.game.display.blit(layer, inner.topleft)
        # Borde blanco con transparencia independiente sobre la imagen.
        border = pygame.Surface(card.size, pygame.SRCALPHA)
        pygame.draw.rect(border,
                         (*self.CARD_BORDER_COLOR, self.CARD_BORDER_ALPHA),
                         border.get_rect(), self.CARD_BORDER_WIDTH)
        self.game.display.blit(border, card.topleft)
        label = self.game.render_bitmap_text_surface(
            f"Dia {level_id}", self.game.bitmap_font_white_chibi,
            spacing=self.game.bitmap_spacing)
        label_rect = label.get_rect(center=(cx, y + self.LEVEL_LABEL_OFFSET_Y))
        self.game.display.blit(label, label_rect)
        return card.union(label_rect)

    def display_menu(self):
        self.run_display = True
        while self.run_display and self.game.running:
            self.game.check_events()
            if not self.game.running:
                break
            self.check_input()
            self.game.display.blit(self.game.menu_bg, (0, 0))
            self._draw_secondary_title("NIVELES")
            rects = [self._option_rect(i) for i in range(1, 7)]
            rects.append(self._draw_scaled_back_option(self.game.display.get_width() // 2))
            self.draw_cursor(rects[self.index])
            self.blit_screen()

    def check_input(self):
        if self.game.BACK_KEY:
            self.game.curr_menu = self.game.main_menu
            self.run_display = False
            return
        if self.game.DOWN_KEY:
            self.index = 6 if self.index >= 3 else self.index + 3
        elif self.game.UP_KEY:
            self.index = 3 if self.index == 6 else max(0, self.index - 3)
        elif self.game.RIGHT_KEY and self.index < 6:
            self.index = (self.index // 3) * 3 + (self.index + 1) % 3
        elif self.game.LEFT_KEY and self.index < 6:
            self.index = (self.index // 3) * 3 + (self.index - 1) % 3
        if self.game.START_KEY:
            if self.index == 6:
                self.game.curr_menu = self.game.main_menu
            else:
                self.game.selected_level = self.index + 1
                self.game.playing = True
            self.run_display = False


# ===== LEADERBOARD =====
class LeaderboardMenu(Menu):
    """Clasificacion historica, calculada al entrar a este submenu."""
    TITLE_Y = 20
    TITLE_SCALE = 1.5
    DECORATION_LINE_Y = 40
    DECORATION_LINE_WIDTH = 2
    LEFT_LINE_START_X = 112
    LEFT_LINE_END_X = 225
    RIGHT_LINE_START_X = 255
    RIGHT_LINE_END_X = 368
    SNOWFLAKE_SIZE = 16
    SNOWFLAKE_IMAGE_PATH = os.path.join("data", "images", "menu", "snowflake.png")
    SELECTOR_Y = 75
    SELECTOR_SCALE = 1.0
    TABLE_X = 8
    TABLE_Y = 90
    TABLE_WIDTH = 464
    HEADER_HEIGHT = 23
    ROW_HEIGHT = 27
    TABLE_TEXT_SCALE = 1.0
    BACK_TEXT_SCALE = 0.7
    BACK_Y = 270
    CARD_BACKGROUND_COLOR = (40, 70, 100)
    CARD_BACKGROUND_ALPHA = 120
    CARD_BORDER_COLOR = (255, 255, 255)
    CARD_BORDER_ALPHA = 200
    HEADER_SEPARATOR_WIDTH = 2
    HEADER_TEXT_SCALE = 0.9
    HEADER_LINE_GAP = 1
    FIRST_ROW_GAP = 7
    MODES = ["GENERAL"] + [f"NIVEL {i}" for i in range(1, 7)]

    def __init__(self, game):
        super().__init__(game)
        self.mode_index = 0
        self.rows = []
        self.error = None
        self.snowflake_image = self._load_menu_image(
            self.SNOWFLAKE_IMAGE_PATH, (self.SNOWFLAKE_SIZE, self.SNOWFLAKE_SIZE))

    @staticmethod
    def _normalized(value):
        value = unicodedata.normalize("NFKC", str(value or "")).strip()
        return " ".join(value.split()).casefold()

    @staticmethod
    def _number(value):
        try:
            return float(str(value).strip().replace(",", "."))
        except (ValueError, TypeError):
            return None

    def _reload_scores(self):
        """Lee el CSV de nuevo, sin mantener cache de partidas entre visitas."""
        self.rows = []
        self.error = None
        _, path = self.game._get_scores_file_path()
        if not os.path.isfile(path):
            return
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as file:
                sample = file.read(4096)
                file.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
                    reader = csv.DictReader(file, dialect=dialect)
                except csv.Error:
                    file.seek(0)
                    reader = csv.DictReader(file)
                if not reader.fieldnames:
                    return
                # Encabezados con o sin acentos, y espacios adicionales.
                def clean_header(text):
                    text = unicodedata.normalize("NFKD", str(text or ""))
                    return "".join(c for c in text if not unicodedata.combining(c)).strip().casefold()
                required = {"nickname", "nivel", "resultado", "globos rotos", "puntuacion"}
                if not required.issubset({clean_header(x) for x in reader.fieldnames}):
                    self.error = "COLUMNAS CSV NO VALIDAS"
                    return
                for raw in reader:
                    row = {clean_header(k): v for k, v in raw.items() if k is not None}
                    nickname = " ".join(str(row.get("nickname") or "").split())
                    level_text = str(row.get("nivel") or "").strip().upper()
                    match = re.fullmatch(r"NIVEL\s*([1-6])", level_text)
                    score = self._number(row.get("puntuacion"))
                    balloons = self._number(row.get("globos rotos"))
                    if not nickname or not match or score is None or balloons is None:
                        continue
                    self.rows.append({"name": nickname, "key": self._normalized(nickname),
                                      "level": int(match.group(1)), "score": score,
                                      "balloons": balloons,
                                      "won": self._normalized(row.get("resultado")) == "nivel completado"})
        except (OSError, UnicodeError, csv.Error) as exc:
            self.error = "NO SE PUDO LEER EL CSV"
            print(f"[LEADERBOARD] {exc}")

    def _ranking(self):
        groups = defaultdict(list)
        for row in self.rows:
            if self.mode_index and row["level"] != self.mode_index:
                continue
            groups[row["key"]].append(row)
        ranked = []
        for key, records in groups.items():
            name = records[0]["name"]
            average = sum(r["score"] for r in records) / len(records)
            if self.mode_index:
                best = max(r["score"] for r in records)
                success = 100 * sum(r["won"] for r in records) / len(records)
                balloons = sum(r["balloons"] for r in records) / len(records)
                values = [name, self._fmt(best), self._fmt(average, 1),
                          f"{success:.1f}", self._fmt(balloons, 1), str(len(records))]
                rank_key = (-best, -average, -success, -balloons, len(records), key)
            else:
                records_by_level = [[r for r in records if r["level"] == level]
                                    for level in range(1, 7)]
                bests = [max((r["score"] for r in part), default=0) for part in records_by_level]
                distinct = sum(any(r["won"] for r in part) for part in records_by_level)
                total = sum(bests)
                values = [name] + [self._fmt(bests[i]) if records_by_level[i] else "-"
                                   for i in range(6)] + [self._fmt(total)]
                rank_key = (-total, -distinct, *(-v for v in reversed(bests)), -average, key)
            ranked.append((rank_key, values))
        ranked.sort(key=lambda item: item[0])
        return [[str(index)] + values for index, (_, values) in enumerate(ranked[:5], 1)]

    @staticmethod
    def _fmt(value, digits=0):
        return f"{value:.{digits}f}"

    def _text(self, text, rect, scale=None, color=None):
        """Fuente bitmap nativa 1x, sin reducciones que deformen los pixeles."""
        surface = self.game.render_bitmap_text_surface(
            str(text), self.game.bitmap_font_white, spacing=self.game.bitmap_spacing)
        # Escalado sin suavizado para conservar el aspecto pixel art.
        if scale is not None and scale != 1.0:
            surface = self._scale_pixel_surface(surface, scale)
        if color is not None:
            mask = pygame.mask.from_surface(surface)
            surface = mask.to_surface(setcolor=(*color, 255),
                                      unsetcolor=(0, 0, 0, 0)).convert_alpha()
        # Si un nickname excede su celda, se recorta, nunca se comprime.
        old_clip = self.game.display.get_clip()
        self.game.display.set_clip(rect.inflate(-2, -1))
        self.game.display.blit(surface, surface.get_rect(center=rect.center))
        self.game.display.set_clip(old_clip)

    def _draw_table(self):
        if self.mode_index == 0:
            # POS, JUGADOR, N1-N6, TOTAL
            widths = [24, 136, 42, 42, 42, 42, 42, 42, 52]
            headers = ["P", "PLAYER", "N1", "N2", "N3", "N4", "N5", "N6", "TOTAL"]
        else:
            # POS, JUGADOR, PT MAX, PT PROM, % E, GB PROM, INT
            widths = [24, 140, 60, 70, 60, 60, 50]
            headers = ["P", "PLAYER", "MAX", "PROM", "%E", "GLOB", "INT"]

        ranking = self._ranking()
        table_height = (self.HEADER_HEIGHT + self.HEADER_LINE_GAP
                        + self.HEADER_SEPARATOR_WIDTH + self.FIRST_ROW_GAP
                        + 5 * self.ROW_HEIGHT)
        table_width = sum(widths)

        # Un solo fondo semitransparente para toda la tabla.
        background = pygame.Surface((table_width, table_height), pygame.SRCALPHA)
        background.fill((*self.CARD_BACKGROUND_COLOR, self.CARD_BACKGROUND_ALPHA))
        self.game.display.blit(background, (self.TABLE_X, self.TABLE_Y))

        # Unica linea: separa encabezados de registros.
        separator = pygame.Surface((table_width, max(1, self.HEADER_SEPARATOR_WIDTH)), pygame.SRCALPHA)
        separator.fill((*self.CARD_BORDER_COLOR, self.CARD_BORDER_ALPHA))
        self.game.display.blit(separator, (self.TABLE_X, self.TABLE_Y + self.HEADER_HEIGHT + self.HEADER_LINE_GAP))

        x = self.TABLE_X
        for width, label in zip(widths, headers):
            rect = pygame.Rect(x, self.TABLE_Y, width, self.HEADER_HEIGHT)
            self._text(label, rect, scale=self.HEADER_TEXT_SCALE)
            x += width

        if not ranking:
            self._text(self.error or "SIN REGISTROS", pygame.Rect(20, 170, 440, 30))
            return

        for i, values in enumerate(ranking):
            y = (self.TABLE_Y + self.HEADER_HEIGHT + self.HEADER_LINE_GAP
                 + self.HEADER_SEPARATOR_WIDTH + self.FIRST_ROW_GAP
                 + i * self.ROW_HEIGHT)
            if y + self.ROW_HEIGHT > self.game.display.get_height():
                break
            x = self.TABLE_X
            for width, value in zip(widths, values):
                rect = pygame.Rect(x, y, width, self.ROW_HEIGHT)
                self._text(value, rect)
                x += width
    def display_menu(self):
        self.run_display = True
        self.mode_index = 0
        self._reload_scores()
        while self.run_display and self.game.running:
            self.game.check_events()
            if not self.game.running:
                break
            if self.game.BACK_KEY:
                self._return()
                break
            if self.game.RIGHT_KEY:
                self.mode_index = (self.mode_index + 1) % len(self.MODES)
            elif self.game.LEFT_KEY:
                self.mode_index = (self.mode_index - 1) % len(self.MODES)
            self.game.display.blit(self.game.menu_bg, (0, 0))
            self._draw_secondary_title("RANKING")
            selector = pygame.Rect(145, self.SELECTOR_Y - 12, 190, 24)
            self._text(f"< {self.MODES[self.mode_index]} >", selector, self.SELECTOR_SCALE)
            self._draw_table()
            self.blit_screen()

    def _return(self):
        self.game.curr_menu = self.game.main_menu
        self.run_display = False
