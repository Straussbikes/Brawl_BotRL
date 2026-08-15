import time
import pydirectinput
from typing import Dict, Tuple, Optional

# Desativa o delay de segurança por padrão do pydirectinput para resposta instantânea
pydirectinput.PAUSE = 0.005

class BrawlController:
    """
    Controlador de automação do emulador usando pydirectinput.
    Gerencia teclas WASD, disparo do ataque principal e ativação do Super.
    """

    def __init__(self, key_config: Dict[str, str] = None):
        self.config = key_config or {
            "move_up": "w",
            "move_down": "s",
            "move_left": "a",
            "move_right": "d",
            "attack": "space",
            "super": "e",
            "gadget": "f"
        }
        
        self.currently_pressed = set()
        self.last_attack_time = 0.0

    def apply_movement(self, direction: str):
        """
        Aplica o estado das teclas de movimento WASD de acordo com a direção desejada.
        Libera automaticamente teclas que não estão mais na direção ativa.
        """
        direction_map = {
            "UP": {self.config["move_up"]},
            "DOWN": {self.config["move_down"]},
            "LEFT": {self.config["move_left"]},
            "RIGHT": {self.config["move_right"]},
            "UP_LEFT": {self.config["move_up"], self.config["move_left"]},
            "UP_RIGHT": {self.config["move_up"], self.config["move_right"]},
            "DOWN_LEFT": {self.config["move_down"], self.config["move_left"]},
            "DOWN_RIGHT": {self.config["move_down"], self.config["move_right"]},
            "STOP": set()
        }

        target_keys = direction_map.get(direction, set())

        # Libera teclas que não devem ser mantidas
        keys_to_release = self.currently_pressed - target_keys
        for k in keys_to_release:
            pydirectinput.keyUp(k)

        # Pressiona novas teclas
        keys_to_press = target_keys - self.currently_pressed
        for k in keys_to_press:
            pydirectinput.keyDown(k)

        self.currently_pressed = target_keys

    def attack(self, target_pos: Optional[Tuple[int, int]] = None, cooldown_sec: float = 0.25):
        """
        Executa disparo de ataque normal (Quick fire com tecla Espaço ou tiro direcionado).
        """
        now = time.time()
        if now - self.last_attack_time < cooldown_sec:
            return

        # Pressiona o botão de ataque rápido
        pydirectinput.press(self.config["attack"])
        self.last_attack_time = now

    def use_super(self, target_pos: Optional[Tuple[int, int]] = None):
        """
        Executa o ataque Super do Brawler.
        """
        pydirectinput.press(self.config["super"])
        time.sleep(0.02)
     

    def stop_all(self):
        """
        Solta todas as teclas ativas imediatamente (Modo de emergência).
        """
        for k in list(self.currently_pressed):
            pydirectinput.keyUp(k)
        self.currently_pressed.clear()

    def click_point(self, x: int, y: int):
        """
        Move o rato para a coordenada (x, y) e clica no botão esquerdo.
        Usado primariamente para interação com a UI (Lobby / Fim de Jogo).
        """
        pydirectinput.click(x, y)
