import math
import numpy as np
from typing import Dict, Any, Tuple, Optional, List


class BrawlDecisionEngine:
    """
    Motor de Tomada de Decisão tático para Brawl Stars.

    Suporta dois modos de combate, definidos por 'combat_mode':
      - "melee":  persegue até perto, ataca corpo a corpo
      - "ranged": ataca à distância, mantém-se afastado do inimigo

    Prioridade de estados:
      1. BALL — interagir com a bola (Brawl Ball)
      2. ATTACKING — inimigo dentro do alcance de ataque
      3. PURSUING — inimigo detectado mas fora do alcance
      4. RETREATING — (ranged) inimigo demasiado perto, recuar
      5. SEARCHING — nada detectado
    """

    def __init__(
        self,
        combat_mode: str = "melee",
        # ── Melee ──────────────────────────────────────────────
        melee_range: float = 160.0,
        melee_pursue_stop: float = 30.0,
        # ── Ranged ─────────────────────────────────────────────
        ranged_attack_range: float = 380.0,
        ranged_keep_distance: float = 250.0,
        # ── Brawl Ball ──────────────────────────────────────────
        ball_pickup_range: float = 60.0,
        ball_defend_y_ratio: float = 0.55,
        ball_shoot_y_ratio: float = 0.15,
        ball_goal_x: float = 0.5,
        # Parâmetros legados mantidos para compatibilidade
        safe_dist: float = 0.0,
        attack_range: float = 0.0,
        flee_hp: float = 0.0,
        # ── Map Awareness ───────────────────────────────────────
        map_enabled: bool = False,
        obstacle_avoidance: bool = True,
        bush_tactics: bool = True,
        pathfinding_step: int = 40,
        max_avoid_angle: float = 70.0,
        # ── Funcionalidades Táticas ──────────────────────────────
        collect_items: bool = True,
        attack_power_boxes: bool = True,
        check_wall_los: bool = True,
        gas_evasion_enabled: bool = True,
        gas_danger_margin_px: float = 100.0,
    ):
        self.combat_mode = combat_mode.lower()

        if self.combat_mode == "ranged":
            self._attack_range = ranged_attack_range
            self._stop_range = ranged_keep_distance
        else:  # melee (default)
            self._attack_range = melee_range
            self._stop_range = melee_pursue_stop

        # Ball parameters
        self.ball_pickup_range = ball_pickup_range
        self.ball_defend_y_ratio = ball_defend_y_ratio
        self.ball_shoot_y_ratio = ball_shoot_y_ratio
        self.ball_goal_x = ball_goal_x

        self.current_state = "SEARCHING"

        # ── Map Awareness ───────────────────────────────────────
        self.map_enabled = map_enabled
        self.obstacle_avoidance = obstacle_avoidance
        self.bush_tactics = bush_tactics
        self.pathfinding_step = pathfinding_step
        self.max_avoid_angle = max_avoid_angle

        # ── Funcionalidades Táticas ──────────────────────────────
        self.collect_items = collect_items
        self.attack_power_boxes = attack_power_boxes
        self.check_wall_los = check_wall_los
        self.gas_evasion_enabled = gas_evasion_enabled
        self.gas_danger_margin_px = gas_danger_margin_px

        # Memória de alvos para evitar oscilação rápida (histerese de detecção)
        self._last_cube_target: Optional[Tuple[int, int]] = None
        self._cube_memory_frames: int = 0
        self._last_enemy_target: Optional[Tuple[int, int]] = None
        self._enemy_memory_frames: int = 0
        self._is_retreating: bool = False

        # Referência ao BrawlDetector — injetada via set_detector()
        # para usar os métodos de pathfinding (find_clear_path, should_use_bush, is_line_of_sight_blocked, is_in_gas)
        self._detector = None

        print(f"[DecisionEngine] Modo de combate: {self.combat_mode.upper()} "
              f"(attack_range={self._attack_range:.0f}px, stop_range={self._stop_range:.0f}px)")
        if self.map_enabled:
            print(f"[DecisionEngine] Map Awareness ATIVADO "
                  f"(obstacle_avoid={self.obstacle_avoidance}, bush_tactics={self.bush_tactics})")

    # ------------------------------------------------------------------
    # Injeção do Detector (para pathfinding)
    # ------------------------------------------------------------------

    def set_detector(self, detector) -> None:
        """
        Injeta a referência ao BrawlDetector para usar os métodos de
        pathfinding (find_clear_path, should_use_bush, is_position_blocked, is_line_of_sight_blocked, is_in_gas).
        Chamado pelo main.py após a inicialização.
        """
        self._detector = detector

    # ------------------------------------------------------------------
    # Map Awareness & Gás
    # ------------------------------------------------------------------

    def _calculate_gas_evasion(
        self, cx: int, cy: int, detections: Dict[str, Any]
    ) -> Tuple[float, float, bool]:
        """
        Calcula o vetor de fuga da névoa tóxica (gás) com PRIORIDADE 1 ABSOLUTA.

        Returns:
            (move_dx, move_dy, in_danger):
            in_danger = True se o jogador estiver dentro do gás ou a menos de gas_danger_margin_px do gás.
        """
        if not self.gas_evasion_enabled:
            return 0.0, 0.0, False

        by_map = detections.get("by_map_class", {})
        gases = by_map.get("gas", [])
        gas_mask = detections.get("gas_mask")

        # Verifica se o jogador está diretamente dentro do gás
        in_gas = False
        if gas_mask is not None:
            w, h = detections["frame_size"]
            x1 = max(0, cx - 10)
            x2 = min(w, cx + 10)
            y1 = max(0, cy - 10)
            y2 = min(h, cy + 10)
            if gas_mask[y1:y2, x1:x2].any():
                in_gas = True

        if not gases and not in_gas:
            return 0.0, 0.0, False

        repulse_x = 0.0
        repulse_y = 0.0
        min_gas_dist = float("inf")

        for gas in gases:
            gx, gy = gas["center"]
            dist = math.hypot(cx - gx, cy - gy)
            min_gas_dist = min(min_gas_dist, dist)

            if dist < 1.0:
                dist = 1.0

            # Vetor apontando para LONGE do gás, ponderado pelo inverso da distância ao quadrado
            weight = 1.0 / (dist * dist)
            repulse_x += (cx - gx) * weight
            repulse_y += (cy - gy) * weight

        # Se o bot está dentro do gás ou próximo da distância de perigo
        is_danger = in_gas or (min_gas_dist <= self.gas_danger_margin_px)

        if is_danger:
            if math.hypot(repulse_x, repulse_y) < 1e-5:
                # Se rodeado de gás por todos os lados ou vetor nulo, move-se para o centro do ecrã
                screen_w, screen_h = detections["frame_size"]
                repulse_x = (screen_w // 2) - cx
                repulse_y = (screen_h // 2) - cy
                if repulse_x == 0 and repulse_y == 0:
                    repulse_x, repulse_y = 10.0, 10.0

            # Normaliza e escala o vetor de fuga para um movimento vigoroso
            magnitude = math.hypot(repulse_x, repulse_y)
            if magnitude > 0:
                repulse_x = (repulse_x / magnitude) * 150.0
                repulse_y = (repulse_y / magnitude) * 150.0

            return repulse_x, repulse_y, True

        return 0.0, 0.0, False

    def _apply_map_avoidance(
        self,
        move_dx: float, move_dy: float,
        cx: int, cy: int,
        detections: Dict[str, Any],
    ) -> Tuple[float, float]:
        """
        Ajusta o vetor de movimento para evitar obstáculos do mapa.
        Usa o pathfinding do BrawlDetector se disponível.
        """
        if not self.obstacle_avoidance:
            return move_dx, move_dy

        target = (cx + int(move_dx), cy + int(move_dy))

        if self._detector is not None:
            # Usa pathfinding com avoidance
            adj_dx, adj_dy = self._detector.find_clear_path(
                (cx, cy), target, detections,
                step=self.pathfinding_step,
                max_angle=self.max_avoid_angle,
            )
            return float(adj_dx), float(adj_dy)
        else:
            # Fallback: verifica se o destino está bloqueado via obstacle_mask
            obstacle_mask = detections.get("obstacle_mask")
            if obstacle_mask is not None:
                fw, fh = detections["frame_size"]
                tx = max(0, min(fw - 1, target[0]))
                ty = max(0, min(fh - 1, target[1]))
                if obstacle_mask[ty, tx]:
                    # Tenta desviar reduzindo a velocidade
                    return move_dx * 0.3, move_dy * 0.3
            return move_dx, move_dy

    def _apply_bush_tactics(
        self,
        move_dx: float, move_dy: float,
        cx: int, cy: int,
        detections: Dict[str, Any],
        enemies: List[Dict[str, Any]],
    ) -> Tuple[float, float]:
        """
        Se houver inimigos e um arbusto próximo, ajusta o movimento
        para usar o arbusto como cobertura.
        """
        if not self.bush_tactics or self._detector is None:
            return move_dx, move_dy

        if not enemies:
            return move_dx, move_dy

        bush_center = self._detector.should_use_bush(
            (cx, cy), detections, enemies,
        )

        if bush_center is not None:
            # Move-se para o arbusto em vez do destino original
            return float(bush_center[0] - cx), float(bush_center[1] - cy)

        return move_dx, move_dy

    def calculate_distance(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def get_state_vector(self, detections: Dict[str, Any]) -> np.ndarray:
        """
        [Evolução Futura para RL]
        Converte as detecções atuais em um vetor numérico de observação (State Vector)
        pronto para ser consumido por redes neurais PPO / DQN do Stable-Baselines3.
        """
        cx, cy = detections["screen_center"]
        by_class = detections["by_class"]

        enemies = by_class.get("enemy", [])
        nearest_enemy_dist = 1.0
        nearest_enemy_dx = 0.0
        nearest_enemy_dy = 0.0

        if enemies:
            closest = min(enemies, key=lambda e: self.calculate_distance((cx, cy), e["center"]))
            d = self.calculate_distance((cx, cy), closest["center"])
            nearest_enemy_dist = min(d / 1000.0, 1.0)
            nearest_enemy_dx = (closest["center"][0] - cx) / 1000.0
            nearest_enemy_dy = (closest["center"][1] - cy) / 1000.0

        obs = np.array([
            nearest_enemy_dist,
            nearest_enemy_dx,
            nearest_enemy_dy,
            0.0,                          # super_ready — reservado
            len(enemies) / 10.0,
        ], dtype=np.float32)

        return obs

    # ------------------------------------------------------------------
    # Lógica principal
    # ------------------------------------------------------------------

    def process(self, detections: Dict[str, Any]) -> Dict[str, Any]:
        """
        Processa as detecções e devolve a acção de combate ideal.

        Os dados de mapa (obstacle_mask, bush_mask, by_map_class) já vêm
        incluídos no dicionário de detecções retornado por BrawlDetector.detect().

        Prioridade de estados:
          1. EVADING_GAS  — fugir do gás/névoa tóxica (PRIORIDADE 1 ABSOLUTA)
          2. COLLECTING   — recolher power_cube / gema no chão
          3. ATTACKING    — inimigo dentro do alcance de ataque
          4. PURSUING     — inimigo detectado mas fora do alcance
          5. RETREATING   — (ranged) inimigo demasiado perto, recuar
          6. ATTACK_BOX   — destruir power_box (se não houver inimigos nem cubes para recolher)
          7. SEARCHING    — nada detectado

        Args:
            detections: Resultado de BrawlDetector.detect() (inclui dados de mapa).
        """
        cx, cy = detections["screen_center"]
        screen_w, screen_h = detections["frame_size"]
        by_class = detections["by_class"]

        enemies     = by_class.get("enemy", [])
        balls       = by_class.get("ball", [])
        power_cubes = by_class.get("power_cube", []) + by_class.get("gem", [])
        power_boxes = by_class.get("power_box", [])

        move_dx, move_dy = 0, 0
        attack    = False
        use_super = False
        target_pos = None

        # ── Pre-processamento: Memória de Alvos e Distâncias ────────
        active_cube_target = None
        if power_cubes:
            closest_cube = min(
                power_cubes,
                key=lambda item: self.calculate_distance((cx, cy), item["center"])
            )
            active_cube_target = closest_cube["center"]
            self._last_cube_target = active_cube_target
            self._cube_memory_frames = 12
        elif self._cube_memory_frames > 0 and self._last_cube_target is not None:
            dist_to_mem = self.calculate_distance((cx, cy), self._last_cube_target)
            if dist_to_mem > 20:
                active_cube_target = self._last_cube_target
                self._cube_memory_frames -= 1
            else:
                self._cube_memory_frames = 0
                self._last_cube_target = None

        active_enemy_target = None
        enemy_dist = float("inf")
        enemy_in_range = False
        if enemies:
            closest_enemy = min(
                enemies,
                key=lambda e: self.calculate_distance((cx, cy), e["center"])
            )
            active_enemy_target = closest_enemy["center"]
            self._last_enemy_target = active_enemy_target
            self._enemy_memory_frames = 15
        elif self._enemy_memory_frames > 0 and self._last_enemy_target is not None:
            active_enemy_target = self._last_enemy_target
            self._enemy_memory_frames -= 1
        else:
            self._last_enemy_target = None
            self._enemy_memory_frames = 0

        if active_enemy_target is not None:
            enemy_dist = self.calculate_distance((cx, cy), active_enemy_target)
            enemy_in_range = (enemy_dist <= self._attack_range)

        # ── Prioridade 1 ABSOLUTA: Fuga do Gás ───────────────────────
        gas_dx, gas_dy, in_gas_danger = self._calculate_gas_evasion(cx, cy, detections)

        if in_gas_danger:
            self.current_state = "EVADING_GAS"
            move_dx, move_dy = gas_dx, gas_dy
            attack = False
            use_super = False

        # ── Prioridade 2: Inimigo DENTRO do Alcance (Prioridade Total) ─
        elif enemy_in_range and active_enemy_target is not None:
            ex, ey = active_enemy_target
            target_pos = (ex, ey)
            attack = True
            use_super = True

            retreat_trigger = self._stop_range           # ex: 250px
            retreat_release = self._stop_range + 50.0   # ex: 300px

            if self.combat_mode == "ranged":
                if enemy_dist < retreat_trigger or (self._is_retreating and enemy_dist < retreat_release):
                    self._is_retreating = True
                    self.current_state = "RETREATING"
                    move_dx = cx - ex
                    move_dy = cy - ey
                else:
                    self._is_retreating = False
                    self.current_state = "ATTACKING"
                    if enemy_dist > self._stop_range + 20:
                        move_dx = ex - cx
                        move_dy = ey - cy
                    else:
                        move_dx = 0
                        move_dy = 0
            else:  # Melee
                self.current_state = "ATTACKING"
                if enemy_dist > self._stop_range:
                    move_dx = ex - cx
                    move_dy = ey - cy
                else:
                    move_dx = 0
                    move_dy = 0

        # ── Prioridade 3: Coleta de Power Cubes / Gemas no chão ──────
        elif self.collect_items and active_cube_target is not None:
            self._is_retreating = False
            bx, by = active_cube_target
            cube_dist = self.calculate_distance((cx, cy), (bx, by))

            self.current_state = "COLLECTING"
            dx = float(bx - cx)
            dy = float(by - cy)

            if 0 < cube_dist < 30:
                scale = 40.0 / cube_dist
                move_dx = dx * scale
                move_dy = dy * scale
            else:
                move_dx = dx
                move_dy = dy

            if cube_dist < 15:
                self._cube_memory_frames = 0
                self._last_cube_target = None

            # Se houver uma power_box em alcance enquanto recolhe, pode disparar
            if self.attack_power_boxes and power_boxes:
                closest_box = min(power_boxes, key=lambda b: self.calculate_distance((cx, cy), b["center"]))
                b_dist = self.calculate_distance((cx, cy), closest_box["center"])
                if b_dist <= self._attack_range:
                    attack = True
                    target_pos = closest_box["center"]

        # ── Prioridade 4: Destruição de Power Boxes ───────────────────
        elif self.attack_power_boxes and power_boxes:
            self._is_retreating = False
            closest_box = min(
                power_boxes,
                key=lambda b: self.calculate_distance((cx, cy), b["center"])
            )
            b_dist = self.calculate_distance((cx, cy), closest_box["center"])
            bx, by = closest_box["center"]
            target_pos = (bx, by)

            if b_dist <= self._attack_range:
                attack = True
                use_super = False
                self.current_state = "ATTACKING_BOX"
                if b_dist > self._stop_range:
                    move_dx = bx - cx
                    move_dy = by - cy
                else:
                    move_dx = 0
                    move_dy = 0
            else:
                self.current_state = "PURSUING_BOX"
                move_dx = bx - cx
                move_dy = by - cy

        # ── Prioridade 5: Perseguir Inimigo FORA do Alcance ──────────
        elif active_enemy_target is not None:
            ex, ey = active_enemy_target
            self._is_retreating = False
            self.current_state = "PURSUING"
            move_dx = ex - cx
            move_dy = ey - cy

        # ── Prioridade 6: Procura passiva / Patrulha ──────────────────
        else:
            self._is_retreating = False
            self.current_state = "SEARCHING"
            if not hasattr(self, "_search_angle"):
                self._search_angle = 0.0
                self._search_frame_count = 0

            self._search_frame_count += 1
            if self._search_frame_count % 45 == 0:
                self._search_angle += 0.75

            speed = 60.0
            move_dx = math.cos(self._search_angle) * speed
            move_dy = math.sin(self._search_angle) * speed

        # ── Trava de Segurança ABSOLUTA contra Ataque no Gás ──────────
        if in_gas_danger or (self._detector is not None and self._detector.is_in_gas(cx, cy, detections, margin=20)):
            attack = False
            use_super = False

        # ── Validação da Trajetória do Ataque (Parede / Line of Sight) ─
        if attack and target_pos and self.check_wall_los and self._detector is not None:
            if self._detector.is_line_of_sight_blocked((cx, cy), target_pos, detections):
                attack = False
                use_super = False
                # Se o ataque for cancelado devido à parede, ajusta o movimento para contornar/reposicionar
                if move_dx == 0 and move_dy == 0:
                    move_dx = target_pos[0] - cx
                    move_dy = target_pos[1] - cy

        # ── Map Awareness: evita obstáculos e usa arbustos ──────────
        if self.map_enabled and detections.get("obstacle_mask") is not None:
            move_dx, move_dy = self._apply_map_avoidance(
                move_dx, move_dy, cx, cy, detections,
            )
            if not attack:  # Só procura arbustos se não estiver a atacar
                move_dx, move_dy = self._apply_bush_tactics(
                    move_dx, move_dy, cx, cy, detections, enemies,
                )

        direction = self._get_wasd_direction(move_dx, move_dy)

        return self._build_action(move_dx, move_dy, direction, attack, use_super, target_pos)

    def _build_action(
        self,
        move_dx: float, move_dy: float,
        direction: str,
        attack: bool, use_super: bool,
        target_pos: Optional[Tuple[int, int]],
    ) -> Dict[str, Any]:
        """Constrói o dicionário de ação de forma consistente."""
        return {
            "move_vector":    (move_dx, move_dy),
            "move_direction": direction,
            "attack":         attack,
            "use_super":      use_super,
            "target_pos":     target_pos,
            "state":          self.current_state,
        }

    # ------------------------------------------------------------------
    # Conversão vetor → WASD
    # ------------------------------------------------------------------

    def _get_wasd_direction(self, dx: float, dy: float) -> str:
        """
        Converte um vector contínuo (dx, dy) na combinação de teclas WASD mais próxima.
        Usa um dead-zone de 20px para evitar vibrações quando o bot está encostado.
        """
        if abs(dx) < 20 and abs(dy) < 20:
            return "STOP"

        angle = math.atan2(-dy, dx)   # Y invertido no sistema de coordenadas de ecrã
        deg = math.degrees(angle)

        if   -22.5  <= deg <  22.5:  return "RIGHT"
        elif  22.5  <= deg <  67.5:  return "UP_RIGHT"
        elif  67.5  <= deg < 112.5:  return "UP"
        elif 112.5  <= deg < 157.5:  return "UP_LEFT"
        elif deg >= 157.5 or deg < -157.5: return "LEFT"
        elif -157.5 <= deg < -112.5: return "DOWN_LEFT"
        elif -112.5 <= deg <  -67.5: return "DOWN"
        elif  -67.5 <= deg <  -22.5: return "DOWN_RIGHT"

        return "STOP"
