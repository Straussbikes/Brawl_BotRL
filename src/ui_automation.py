import time
import pydirectinput
from typing import Dict, Any, Tuple

class BrawlUIAutomator:
    """
    Módulo responsável por identificar estados de interface (Lobby, Fim de Partida)
    e executar cliques automáticos para reiniciar o ciclo do jogo de forma autônoma.
    """

    def __init__(self, config: Dict[str, Any], controller):
        self.config = config.get("ui_automation", {})
        self.enabled = self.config.get("enabled", False)
        self.auto_play = self.config.get("auto_play", False)
        self.auto_play_again = self.config.get("auto_play_again", False)
        self.click_cooldown = self.config.get("click_cooldown_sec", 2.5)

        self.play_btn_rel = self.config.get("play_button_rel", [0.88, 0.86])
        self.play_again_btn_rel = self.config.get("play_again_button_rel", [0.85, 0.86])
        self.proceed_btn_rel = self.config.get("proceed_button_rel", [0.50, 0.90])

        self.controller = controller
        self.last_click_time = 0.0

        # Contadores para confirmação de estado estático (evitar falsos positivos durante lag)
        self._no_action_frames = 0
        self._required_idle_frames = 60  # ~2 segundos a 30fps sem ver inimigos/cubos/bolas

    def process(self, frame, region_info: Dict[str, int], detections: Dict[str, Any], current_state: str):
        """
        Analisa o estado atual e decide se deve executar cliques na UI.
        Retorna True se interagiu com a UI (clicou nalgum botão), False caso contrário.
        """
        if not self.enabled:
            return False

        # Verifica cooldown de segurança entre cliques
        now = time.time()
        if now - self.last_click_time < self.click_cooldown:
            return False

        # Verifica se o ecrã está "vazio" de elementos de combate (inimigos, cubos, bolas, etc.)
        by_class = detections.get("by_class", {})
        has_combat_targets = any(len(by_class.get(c, [])) > 0 for c in [ "power_cube", "power_box", "gem", "ball"])

        if current_state == "SEARCHING" and not has_combat_targets:
            self._no_action_frames += 1
        else:
            self._no_action_frames = 0
            return False

        # Se estivermos em SEARCHING sem ver absolutamente nada por X frames seguidos,
        # assumimos que ou o jogo terminou (ecrã de vitória/derrota) ou estamos no Lobby.
        if self._no_action_frames > self._required_idle_frames:
            # TODO: Melhoria futura -> Verificar cores dos pixeis exatos para distinguir Lobby de Fim de Jogo.
            # Por agora, assumimos que no ecrã de Fim de Jogo o botão 'JOGAR DE NOVO' e 'CONTINUAR' estão lá.
            # E no Lobby, o botão 'JOGAR' está lá. Como a posição de 'JOGAR' e 'JOGAR DE NOVO'
            # é quase idêntica (canto inferior direito), podemos unificá-los para um clique de "Avançar".

            window_x = region_info["left"]
            window_y = region_info["top"]
            window_w = region_info["width"]
            window_h = region_info["height"]

            if self.auto_play_again or self.auto_play:
                # Tenta clicar no botão "JOGAR DE NOVO" (ou "JOGAR" se for no Lobby)
                btn_x = window_x + int(window_w * self.play_again_btn_rel[0])
                btn_y = window_y + int(window_h * self.play_again_btn_rel[1])
                print(f"[UI Automator] Detetada inatividade prolongada. A clicar em JOGAR/JOGAR DE NOVO: ({btn_x}, {btn_y})")
                self.controller.click_point(btn_x, btn_y)
                
                # Tenta também clicar no botão "CONTINUAR" (centro inferior) caso seja o ecrã que não tem "JOGAR DE NOVO"
                time.sleep(0.5)
                btn_c_x = window_x + int(window_w * self.proceed_btn_rel[0])
                btn_c_y = window_y + int(window_h * self.proceed_btn_rel[1])
                self.controller.click_point(btn_c_x, btn_c_y)

                self.last_click_time = time.time()
                self._no_action_frames = 0
                return True

        return False
