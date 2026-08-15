import os
import math
import cv2
import torch
import numpy as np
from typing import List, Dict, Any, Tuple, Optional


def _patch_torch_load_for_ultralytics() -> None:
    """
    Corrige a incompatibilidade entre PyTorch >= 2.6 e arquivos .pt do ultralytics.

    A partir do PyTorch 2.6, o padrão de `torch.load` mudou para `weights_only=True`,
    o que impede o carregamento de classes customizadas salvas nos pesos do modelo
    (DetectionModel, Sequential, Conv2d, etc.).

    Solução: sobrescrevemos `torch.load` para forçar `weights_only=False` sempre que
    o argumento não for especificado explicitamente. Isso é seguro porque o arquivo
    best.pt foi treinado pelo próprio usuário e é uma fonte confiável.
    """
    _original_load = torch.load

    def _patched_load(*args, **kwargs):
        # Só força weights_only=False se não foi passado explicitamente
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)

    torch.load = _patched_load


# Aplica o patch uma vez na importação do módulo, antes do YOLO ser chamado
_patch_torch_load_for_ultralytics()

from ultralytics import YOLO  # noqa: E402 — importado após o patch


class BrawlDetector:
    """
    Detector de Visão Computacional baseado em YOLOv8 para Brawl Stars.

    Carrega DOIS modelos internos:
      1. Modelo principal (gameplay) — deteta jogadores, inimigos, gemas, etc.
      2. Modelo de mapa — deteta elementos do terreno (bush, debris, gas, wall, water).

    Ambos os modelos correm em cada frame e os resultados são combinados num único
    dicionário de deteções.
    """

    # ── Classes do modelo de mapa ────────────────────────────────────
    MAP_CLASS_MAP = {
        0: "bush",
        1: "debris",
        2: "gas",
        3: "wall",
        4: "water",
    }

    # Cores BGR para renderização dos elementos de mapa no HUD
    MAP_CLASS_COLORS = {
        "bush":   (0, 200, 0),      # Verde
        "debris": (0, 180, 220),     # Amarelo/dourado
        "gas":    (200, 0, 200),     # Roxo / Magenta
        "wall":   (100, 100, 100),   # Cinza
        "water":  (200, 100, 0),     # Azul (BGR)
    }

    # Classes de mapa que são obstáculos (intransponíveis)
    MAP_OBSTACLE_CLASSES = {"debris", "gas", "wall", "water"}

    def __init__(
        self,
        model_path: str = "models/bestv5.pt",
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        device: str = "cuda",
        class_map: Dict[int, str] = None,
        role_map: Dict[str, str] = None,
        role_conf_thresholds: Dict[str, float] = None,
        ignored_classes: List[str] = None,
        img_size: int = 640,
        debug: bool = False,
        # ── Modelo de Mapa ───────────────────────────────────────
        map_model_path: str = None,
        map_conf_threshold: float = 0.30,
        map_iou_threshold: float = 0.40,
        map_enabled: bool = False,
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.debug = debug
        self._frame_count = 0
        self.device = "cuda" if (torch.cuda.is_available() and device == "cuda") else "cpu"

        # role_conf_thresholds: papel -> confiança mínima (override por papel).
        # O modelo usa o MÍNIMO de todos os thresholds para não filtrar cedo demais;
        # o filtro fino é aplicado depois, por papel, no loop de detecções.
        self.role_conf_thresholds = role_conf_thresholds or {}
        thresholds = [self.conf_threshold] + list(self.role_conf_thresholds.values())
        self._predict_conf = min(thresholds)

        # Classes ignoradas: o modelo deteta mas o bot descarta completamente
        self._ignored_classes: set = set(ignored_classes or [])

        # class_map: {int id -> nome da classe como treinado (alinhado com data.yaml)}
        # bestv7.pt — 7 classes (ordem de treino)
        self.class_map = class_map or {
            0: "ball",
            1: "enemy",
            2: "gem",
            3: "player",
            4: "power_box",
            5: "power_cube",
            6: "teammate",
        }

        # role_map: classe do modelo -> papel do jogo.
        # Apenas as classes ativas (não ignoradas) precisam de papel.
        self.role_map = role_map or {
            "ball":       "ball",
            "enemy":      "enemy",
            "gem":        "gem",
            "player":     "self",
            "power_box":  "power_box",
            "power_cube": "power_cube",
            "teammate":   "ally",
        }

        self.model = self._load_model()

        # ── Modelo de Mapa (segundo modelo interno) ──────────────────
        self.map_enabled = map_enabled
        self.map_conf_threshold = map_conf_threshold
        self.map_iou_threshold = map_iou_threshold
        self.map_model_path = map_model_path
        self.map_model = None

        if self.map_enabled and self.map_model_path:
            self.map_model = self._load_map_model()

    # ------------------------------------------------------------------
    # Carregamento dos modelos
    # ------------------------------------------------------------------

    def _resolve_model_path(self) -> str:
        """
        Resolve o caminho do modelo tentando múltiplos locais de forma robusta.
        Retorna o caminho absoluto do primeiro arquivo .pt encontrado.
        """
        src_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(src_dir, ".."))

        candidates = [
            self.model_path,                                       # caminho tal qual fornecido
            os.path.join(src_dir, self.model_path),               # relativo a src/
            os.path.join(project_root, self.model_path),          # relativo a brawl_bot/
            os.path.join(project_root, "models", "bestv7.pt"),      # brawl_bot/models/bestv7.pt
            os.path.join(project_root, "models", "bestv6.pt"),      # fallback antigo
            os.path.join(src_dir, "yolov8n.pt"),                  # fallback genérico em src/
            os.path.join(project_root, "yolov8n.pt"),             # fallback genérico em brawl_bot/
        ]

        for path in candidates:
            normalized = os.path.normpath(path)
            if os.path.exists(normalized):
                return normalized

        return None  # Não encontrado — _load_model vai usar fallback online

    def _load_model(self) -> YOLO:
        """
        Carrega o modelo YOLO v8 principal (gameplay).
        """
        resolved_path = self._resolve_model_path()

        if resolved_path:
            print(f"[BrawlDetector] Carregando modelo principal de '{resolved_path}'...")
            try:
                model = YOLO(resolved_path, task="detect")
                print(f"[BrawlDetector] Modelo principal carregado! Dispositivo: {self.device}")
                return model
            except Exception as e:
                print(f"[BrawlDetector] ERRO ao carregar modelo '{resolved_path}': {e}")
                print("[BrawlDetector] Tentando usar 'yolov8n.pt' como fallback...")
        else:
            print(f"[BrawlDetector] AVISO: Modelo '{self.model_path}' não encontrado em nenhum local!")
            print("[BrawlDetector] Usando 'yolov8n.pt' genérico como fallback...")

        # Fallback: modelo genérico (será baixado automaticamente pelo ultralytics se necessário)
        try:
            model = YOLO("yolov8n.pt")
            print("[BrawlDetector] Modelo yolov8n.pt carregado com sucesso!")
            return model
        except Exception as e:
            raise RuntimeError(
                f"[BrawlDetector] FALHA CRÍTICA: Não foi possível carregar nenhum modelo YOLO.\n"
                f"Erro: {e}\n"
                f"Verifique sua conexão com a internet ou coloque o arquivo 'bestv5.pt' em: "
                f"{os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'bestv5.pt')}"
            ) from e

    def _resolve_map_model_path(self) -> Optional[str]:
        """Resolve o caminho do modelo de mapa em múltiplos locais."""
        src_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(src_dir, ".."))

        candidates = [
            self.map_model_path,
            os.path.join(src_dir, self.map_model_path),
            os.path.join(project_root, self.map_model_path),
            os.path.join(project_root, "models", os.path.basename(self.map_model_path)),
            os.path.join(src_dir, os.path.basename(self.map_model_path)),
        ]

        for path in candidates:
            if path is None:
                continue
            normalized = os.path.normpath(path)
            if os.path.exists(normalized):
                return normalized

        return None

    def _load_map_model(self) -> Optional[YOLO]:
        """Carrega o segundo modelo YOLO para deteção de elementos do mapa."""
        resolved = self._resolve_map_model_path()

        if resolved:
            print(f"[BrawlDetector] Carregando modelo de MAPA de '{resolved}'...")
            try:
                model = YOLO(resolved, task="detect")
                print(f"[BrawlDetector] Modelo de mapa carregado! Dispositivo: {self.device}")
                return model
            except Exception as e:
                print(f"[BrawlDetector] ERRO ao carregar modelo de mapa '{resolved}': {e}")
                print("[BrawlDetector] Deteção de mapa será DESATIVADA.")
                self.map_enabled = False
                return None
        else:
            print(
                f"[BrawlDetector] AVISO: Modelo de mapa '{self.map_model_path}' não encontrado! "
                f"Deteção de mapa será DESATIVADA."
            )
            self.map_enabled = False
            return None

    # ------------------------------------------------------------------
    # Deteção principal (gameplay + mapa)
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Executa a inferência no frame recebido com AMBOS os modelos.

        Returns:
            dict: {
                "raw_detections": list of dicts [{box, conf, class_id, class_name, center}],
                "by_class": dict agrupado por papel do jogo,
                "screen_center": (x, y),
                "frame_size": (w, h),
                # ── Dados de Mapa (presentes mesmo que map_enabled=False) ──
                "map_detections": list of dicts [{bbox, conf, class_name, center, w, h, area}],
                "by_map_class": dict agrupado por classe de mapa,
                "obstacle_mask": np.ndarray (h, w) booleano,
                "bush_mask": np.ndarray (h, w) booleano,
            }
        """
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        self._frame_count += 1

        # ── Modelo 1: Gameplay ───────────────────────────────────────
        results = self.model.predict(
            source=frame,
            conf=self._predict_conf,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            device=self.device,
            verbose=False,
        )[0]
         # Depuração: imprime resultados brutos do YOLO
        detections = []
        # by_class é indexado pelo PAPEL do jogo (enemy/ally/etc.),
        # não pelo nome da classe do modelo. Isso desacopla o dataset do motor de decisão.
        roles = set(self.role_map.values()) | {"unknown"}
        by_class: Dict[str, List] = {role: [] for role in roles}

        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            cls_ids = results.boxes.cls.cpu().numpy().astype(int)

            # Debug: mostra as classes cruas e a confiança de gem/power_box
            if self.debug and self._frame_count % 30 == 0:
                counts: Dict[str, int] = {}
                gem_conf: List[float] = []
                for cid, cf in zip(cls_ids, confs):
                    name = self.class_map.get(int(cid), "unknown")
                    counts[name] = counts.get(name, 0) + 1
                    if name in ("gem", "power_box"):
                        gem_conf.append(round(float(cf), 2))
                print(f"[BrawlDetector][debug] frame {self._frame_count} "
                      f"RAW classes={counts} | gem/power_box conf={gem_conf}")

            for box, conf, cls_id in zip(boxes, confs, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                bw = x2 - x1
                bh = y2 - y1
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # Nome original da classe do modelo (ex: "enemy", "power_box")
                class_name = self.class_map.get(cls_id, "unknown")

                # ── Filtro de classes ignoradas ──────────────────────
                if class_name in self._ignored_classes:
                    continue

                # Papel do jogo (ex: "enemy", "ally")
                role = self.role_map.get(class_name, "unknown")

                # ── Filtro de confiança por papel ─────────────────────
                # Gemas e power boxes usam threshold mais baixo (0.10).
                # As restantes classes usam o conf_threshold base.
                role_threshold = self.role_conf_thresholds.get(role, self.conf_threshold)
                if conf < role_threshold:
                    continue

                det_obj = {
                    "bbox": [x1, y1, x2, y2],
                    "conf": float(conf),
                    "class_id": int(cls_id),
                    "class_name": class_name,
                    "role": role,
                    "center": (cx, cy),
                    "w": bw,
                    "h": bh,
                }

                detections.append(det_obj)

        # ── Deduplicação: funde deteções duplicadas do mesmo objeto ──
        detections = self._deduplicate_detections(detections)

        # Reconstrói by_class a partir das deteções já deduplicadas
        for det in detections:
            by_class[det["role"]].append(det)

        # ── Modelo 2: Mapa ───────────────────────────────────────────
        map_detections, by_map_class, obstacle_mask, bush_mask, gas_mask = self._detect_map(frame)

        return {
            "raw_detections": detections,
            "by_class": by_class,
            "screen_center": (center_x, center_y),
            "frame_size": (w, h),
            # Dados de mapa
            "map_detections": map_detections,
            "by_map_class": by_map_class,
            "obstacle_mask": obstacle_mask,
            "bush_mask": bush_mask,
            "gas_mask": gas_mask,
        }

    def _detect_map(self, frame: np.ndarray) -> Tuple[
        List[Dict[str, Any]],
        Dict[str, List[Dict[str, Any]]],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """
        Executa inferência do modelo de mapa no frame.

        Returns:
            (map_detections, by_map_class, obstacle_mask, bush_mask, gas_mask)
        """
        h, w = frame.shape[:2]
        empty_by_class = {name: [] for name in self.MAP_CLASS_MAP.values()}
        empty_obstacle = np.zeros((h, w), dtype=np.bool_)
        empty_bush = np.zeros((h, w), dtype=np.bool_)
        empty_gas = np.zeros((h, w), dtype=np.bool_)

        if not self.map_enabled or self.map_model is None:
            return [], empty_by_class, empty_obstacle, empty_bush, empty_gas

        results = self.map_model.predict(
            source=frame,
            conf=self.map_conf_threshold,
            iou=self.map_iou_threshold,
            device=self.device,
            verbose=False,
        )[0]

        map_detections: List[Dict[str, Any]] = []
        by_map_class: Dict[str, List[Dict[str, Any]]] = {
            name: [] for name in self.MAP_CLASS_MAP.values()
        }

        obstacle_mask = np.zeros((h, w), dtype=np.bool_)
        bush_mask = np.zeros((h, w), dtype=np.bool_)
        gas_mask = np.zeros((h, w), dtype=np.bool_)

        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            cls_ids = results.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(boxes, confs, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                # Garantir que as coordenadas estão dentro do frame
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(w, x2); y2 = min(h, y2)

                bw = x2 - x1
                bh = y2 - y1
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                area = bw * bh

                class_name = self.MAP_CLASS_MAP.get(cls_id, "unknown")
                if class_name == "unknown":
                    continue

                det_obj = {
                    "bbox":       [x1, y1, x2, y2],
                    "conf":       float(conf),
                    "class_name": class_name,
                    "center":     (cx, cy),
                    "w":          bw,
                    "h":          bh,
                    "area":       area,
                }
                map_detections.append(det_obj)
                by_map_class[class_name].append(det_obj)

                # Preenche máscaras
                if class_name in self.MAP_OBSTACLE_CLASSES:
                    obstacle_mask[y1:y2, x1:x2] = True
                if class_name == "bush":
                    bush_mask[y1:y2, x1:x2] = True
                if class_name == "gas":
                    gas_mask[y1:y2, x1:x2] = True

        return map_detections, by_map_class, obstacle_mask, bush_mask, gas_mask

    def is_in_gas(
        self, x: int, y: int, detections: Dict[str, Any], margin: int = 25
    ) -> bool:
        """Verifica se uma posição (x, y) está dentro ou muito próxima do gás."""
        gas_mask = detections.get("gas_mask")
        if gas_mask is None:
            return False

        w, h = detections["frame_size"]
        x1 = max(0, x - margin)
        x2 = min(w, x + margin + 1)
        y1 = max(0, y - margin)
        y2 = min(h, y + margin + 1)

        return bool(gas_mask[y1:y2, x1:x2].any())

    # ------------------------------------------------------------------
    # Pathfinding / Navegação (movido do antigo MapDetector)
    # ------------------------------------------------------------------

    def is_position_blocked(
        self, x: int, y: int, detections: Dict[str, Any], margin: int = 15
    ) -> bool:
        """
        Verifica se uma posição (x, y) está bloqueada por um obstáculo do mapa.

        Args:
            x, y: Coordenadas do ponto a verificar.
            detections: Resultado de self.detect().
            margin: Margem extra em px à volta do ponto.

        Returns:
            True se a posição estiver sobre um obstáculo.
        """
        w, h = detections["frame_size"]
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))

        x1 = max(0, x - margin)
        x2 = min(w, x + margin)
        y1 = max(0, y - margin)
        y2 = min(h, y + margin)

        region = detections["obstacle_mask"][y1:y2, x1:x2]
        return bool(region.any())

    def find_clear_path(
        self,
        start: Tuple[int, int],
        target: Tuple[int, int],
        detections: Dict[str, Any],
        step: int = 40,
        max_angle: float = 70.0,
    ) -> Tuple[int, int]:
        """
        Encontra uma direção alternativa para evitar obstáculos.

        Se o caminho direto estiver bloqueado, testa ângulos alternativos
        (esquerda/direita) até encontrar um caminho livre.

        Args:
            start: (x, y) posição atual.
            target: (x, y) posição alvo.
            detections: Resultado de self.detect().
            step: Distância de cada passo de verificação (px).
            max_angle: Ângulo máximo de desvio em graus.

        Returns:
            (dx, dy) — vetor de direção ajustado.
        """
        dx = target[0] - start[0]
        dy = target[1] - start[1]
        dist = math.hypot(dx, dy)

        if dist < 1:
            return (0, 0)

        # Testa o caminho direto primeiro
        if not self._is_path_blocked(start, target, detections, num_checks=3):
            return (dx, dy)

        # Procura ângulo alternativo
        base_angle = math.atan2(dy, dx)
        for offset_deg in range(15, int(max_angle) + 1, 15):
            for sign in (+1, -1):
                angle = base_angle + math.radians(offset_deg * sign)
                alt_x = start[0] + dist * math.cos(angle)
                alt_y = start[1] + dist * math.sin(angle)

                if not self._is_path_blocked(
                    start, (int(alt_x), int(alt_y)), detections, num_checks=3
                ):
                    return (int(alt_x - start[0]), int(alt_y - start[1]))

        # Nenhum caminho livre — devolve direção original
        return (dx, dy)

    def _is_path_blocked(
        self,
        start: Tuple[int, int],
        end: Tuple[int, int],
        detections: Dict[str, Any],
        num_checks: int = 5,
    ) -> bool:
        """Verifica se o segmento de reta start→end intersecta algum obstáculo."""
        for i in range(1, num_checks + 1):
            t = i / (num_checks + 1)
            x = int(start[0] + t * (end[0] - start[0]))
            y = int(start[1] + t * (end[1] - start[1]))
            if self.is_position_blocked(x, y, detections):
                return True
        return False

    def is_line_of_sight_blocked(
        self,
        start: Tuple[int, int],
        target: Tuple[int, int],
        detections: Dict[str, Any],
        num_checks: int = 10,
        margin: int = 12,
    ) -> bool:
        """
        Verifica se a linha de vista / trajetória entre start e target está bloqueada
        por paredes ou obstáculos do mapa.
        """
        if detections.get("obstacle_mask") is None:
            return False

        for i in range(1, num_checks + 1):
            t = i / (num_checks + 1)
            x = int(start[0] + t * (target[0] - start[0]))
            y = int(start[1] + t * (target[1] - start[1]))
            if self.is_position_blocked(x, y, detections, margin=margin):
                return True
        return False

    def should_use_bush(
        self,
        player_pos: Tuple[int, int],
        detections: Dict[str, Any],
        enemies: List[Dict[str, Any]],
    ) -> Optional[Tuple[int, int]]:
        """
        Verifica se há um arbusto próximo que o bot deva usar como cobertura.

        Returns:
            (cx, cy) do arbusto mais próximo, ou None se não houver.
        """
        bushes = detections["by_map_class"].get("bush", [])
        if not bushes or not enemies:
            return None

        px, py = player_pos
        best_bush = None
        best_score = float("inf")

        for bush in bushes:
            bx, by = bush["center"]
            dist_to_player = math.hypot(bx - px, by - py)

            # Calcula proximidade aos inimigos
            min_enemy_dist = min(
                math.hypot(bx - e["center"][0], by - e["center"][1])
                for e in enemies
            ) if enemies else 9999

            # Score: arbusto perto do jogador E longe de inimigos é melhor
            score = dist_to_player - min_enemy_dist * 0.5

            if dist_to_player < 300 and score < best_score:
                best_score = score
                best_bush = bush

        return best_bush["center"] if best_bush else None

    # ------------------------------------------------------------------
    # Deduplicação
    # ------------------------------------------------------------------

    @staticmethod
    def _iou(box1: List[int], box2: List[int]) -> float:
        """
        Calcula a Intersection over Union (IoU) entre duas caixas [x1, y1, x2, y2].
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0

        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (area1 + area2 - inter)

    def _deduplicate_detections(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Remove deteções duplicadas da mesma classe que representam o mesmo objeto.

        Agrupa as deteções por classe do modelo e, para cada par de caixas que
        se sobreponha bastante (IoU alto) E cujos centros estejam próximos
        relativamente ao tamanho, mantém apenas a de maior confiança.

        Isto resolve o problema de uma power_box dar origem a mais do que uma
        deteção na mesma caixa (o NMS do modelo nem sempre as junta).
        """
        if not detections:
            return detections

        # Agrupa por classe do modelo (mesma power_box só pode vir da mesma classe)
        by_class: Dict[str, List[Dict[str, Any]]] = {}
        for det in detections:
            by_class.setdefault(det["class_name"], []).append(det)

        merged: List[Dict[str, Any]] = []
        for group in by_class.values():
            # Ordena por confiança decrescente: a mais forte fica, as restantes são avaliadas
            group = sorted(group, key=lambda d: d["conf"], reverse=True)
            kept: List[Dict[str, Any]] = []
            for det in group:
                is_dup = False
                for k in kept:
                    # IoU entre as caixas (sobreposição real)
                    if self._iou(det["bbox"], k["bbox"]) < 0.25:
                        continue
                    # Centros próximos relativamente ao tamanho da menor caixa
                    size = min(k["w"], k["h"], det["w"], det["h"])
                    center_dist = math.hypot(
                        det["center"][0] - k["center"][0],
                        det["center"][1] - k["center"][1],
                    )
                    if center_dist < 0.6 * size:
                        is_dup = True
                        break
                if not is_dup:
                    kept.append(det)
            merged.extend(kept)

        return merged

    # ------------------------------------------------------------------
    # HUD / Visualização
    # ------------------------------------------------------------------

    def draw_hud(
        self,
        frame: np.ndarray,
        detection_results: Dict[str, Any],
        state_info: str = "SEARCHING",
    ) -> np.ndarray:
        """
        Desenha as caixas delimitadoras e o painel de status (HUD) no frame.
        Inclui tanto as deteções de gameplay como as deteções de mapa.
        """
        hud_frame = frame.copy()

        # ── Camada de mapa (semi-transparente, desenhada primeiro) ───
        if detection_results.get("map_detections"):
            overlay = hud_frame.copy()
            for det in detection_results["map_detections"]:
                x1, y1, x2, y2 = det["bbox"]
                class_name = det["class_name"]
                color = self.MAP_CLASS_COLORS.get(class_name, (128, 128, 128))

                # Preenche a caixa com cor semi-transparente
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

                # Borda mais escura
                border_color = tuple(max(0, c - 80) for c in color)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), border_color, 2)

                # Label
                label = f"{class_name} {det['conf']:.2f}"
                cv2.putText(
                    overlay, label,
                    (x1 + 3, y1 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                )

            hud_frame = cv2.addWeighted(overlay, 0.35, hud_frame, 0.65, 0)

        # ── Camada de gameplay (caixas opacas) ───────────────────────
        # Cores por PAPEL do jogo (BGR)
        colors = {
            "enemy":       (0,   0,   255),  # Vermelho
            "ally":        (255, 100,   0),  # Azul
            "self":        (0, 255,   0),    # Verde (jogador)
            "gem":         (0, 215, 255),    # Amarelo
            "power_box":   (0, 165, 255),    # Laranja
            "unknown":     (200, 200, 200),  # Cinza claro
        }

        # Desenha as caixas das detecções de gameplay
        for det in detection_results["raw_detections"]:
            x1, y1, x2, y2 = det["bbox"]
            role = det.get("role", "unknown")
            label = f"{det['class_name']}({role}) {det['conf']:.2f}"
            color = colors.get(role, (0, 255, 0))

            cv2.rectangle(hud_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                hud_frame, label, (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )
            cv2.circle(hud_frame, det["center"], 3, color, -1)

        # Desenha mira / centro do jogador
        cx, cy = detection_results["screen_center"]
        cv2.drawMarker(hud_frame, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)

        # Painel superior com estado do bot
        cv2.rectangle(hud_frame, (10, 10), (320, 50), (0, 0, 0), -1)
        cv2.putText(
            hud_frame,
            f"STATE: {state_info}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        return hud_frame
