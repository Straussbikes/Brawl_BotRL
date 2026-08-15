import cv2
import numpy as np
import mss
import pygetwindow as gw
import time
from typing import Optional, Tuple, Dict, Any

class ScreenCapture:
    """
    Módulo de captura de tela de alta velocidade (60+ FPS) utilizando MSS.
    Suporta rastreamento dinâmico da janela do emulador (BlueStacks 5).
    """

    def __init__(self, window_title: str = "BlueStacks", fallback_monitor: int = 1):
        self.window_title = window_title
        self.fallback_monitor = fallback_monitor
        self.sct = mss.mss()
        self.monitor_region = None
        self.window_handle = None
        self._update_window_bounds()

    def _update_window_bounds(self) -> bool:
        """
        Localiza a janela do emulador pelo título e define a região de captura.
        """
        try:
            windows = gw.getWindowsWithTitle(self.window_title)
            if windows:
                win = windows[0]
                # Verifica se a janela tem dimensões válidas e não está minimizada
                if win.width > 100 and win.height > 100:
                    self.monitor_region = {
                        "top": win.top,
                        "left": win.left,
                        "width": win.width,
                        "height": win.height
                    }
                    self.window_handle = win
                    return True
        except Exception as e:
            print(f"[ScreenCapture] Erro ao localizar janela '{self.window_title}': {e}")
        
        # Fallback: Capturar o monitor inteiro especificado se a janela não for encontrada
        if self.fallback_monitor <= len(self.sct.monitors):
            self.monitor_region = self.sct.monitors[self.fallback_monitor]
            print(f"[ScreenCapture] Janela '{self.window_title}' não encontrada. Usando monitor {self.fallback_monitor}.")
            return False
        else:
            self.monitor_region = self.sct.monitors[1]
            return False

    def get_frame(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Captura um quadro (frame) da região configurada e retorna em formato BGR (OpenCV).
        
        Returns:
            frame (np.ndarray): Imagem BGR.
            region_info (dict): Coordenadas da região capturada.
        """
        if self.monitor_region is None:
            self._update_window_bounds()

        # Captura usando MSS (ultra-rápido)
        sct_img = self.sct.grab(self.monitor_region)
        
        # Converte de BGRA para BGR (3 canais)
        frame = np.array(sct_img, dtype=np.uint8)[:, :, :3]
        
        return frame, self.monitor_region

    def get_window_center(self) -> Tuple[int, int]:
        """
        Retorna o centro da janela do jogo (usado como referência do jogador principal).
        """
        if self.monitor_region:
            center_x = self.monitor_region["width"] // 2
            center_y = self.monitor_region["height"] // 2
            return center_x, center_y
        return 640, 360

    def close(self):
        """
        Libera os recursos da captura.
        """
        self.sct.close()
