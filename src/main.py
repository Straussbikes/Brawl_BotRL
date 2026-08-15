import os
import sys
import time
import yaml
import cv2
import keyboard
import numpy as np

# Adiciona diretório pai ao sys.path para permitir imports absolutos/relativos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.capture import ScreenCapture
from src.detector import BrawlDetector
from src.decision import BrawlDecisionEngine
from src.controller import BrawlController
from src.collector import DataCollector
from src.logger import BotLogger
from src.ui_automation import BrawlUIAutomator

def load_config(config_path: str = None) -> dict:
    """
    Carrega o arquivo YAML de configurações centrais.
    Procura config.yaml na mesma pasta que main.py (src/) ou em brawl_bot/src/.
    """
    # Diretório onde main.py está localizado (src/)
    src_dir = os.path.dirname(os.path.abspath(__file__))

    candidates = [
        config_path,
        os.path.join(src_dir, "config.yaml"),           # <projeto>/brawl_bot/src/config.yaml
        os.path.join(src_dir, "..", "config.yaml"),     # <projeto>/brawl_bot/config.yaml
        "brawl_bot/src/config.yaml",                    # Relativo ao workspace root
        "config.yaml",                                  # CWD direto
    ]

    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            config_path = candidate
            break
    else:
        raise FileNotFoundError(
            f"[Main] ERRO: config.yaml não encontrado! Certifique-se que o arquivo existe em:\n"
            f"  {os.path.join(src_dir, 'config.yaml')}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    print("=" * 60)
    print("          BRAWL STARS AI BOT - INICIALIZANDO SYSTEM          ")
    print("=" * 60)

    # 1. Carrega Configurações
    config = load_config()
    emul_cfg  = config.get("emulator", {})
    model_cfg = config.get("model", {})
    map_cfg   = model_cfg.get("map", {})
    ctrl_cfg  = config.get("controls", {})
    dec_cfg   = config.get("decision", {})
    coll_cfg  = config.get("collector", {})
    debug_cfg = config.get("debug", {})
    class_map    = {int(k): v for k, v in config.get("classes", {}).items()}
    role_map     = config.get("role_map", {})
    ignored_cls  = config.get("ignored_classes", [])

    print(f"[Main] Janela Alvo: {emul_cfg.get('window_title')}")
    print(f"[Main] Modelo Path: {model_cfg.get('path')}")
    if map_cfg.get("enabled", False):
        print(f"[Main] Modelo de Mapa Path: {map_cfg.get('path')}")

    # Diretório raiz do projeto (brawl_bot/), para resolver caminhos relativos
    _src_dir = os.path.dirname(os.path.abspath(__file__))
    _project_root = os.path.dirname(_src_dir)

    # 2. Inicializa Submódulos
    capture = ScreenCapture(window_title=emul_cfg.get("window_title", "BlueStacks"))
    detector = BrawlDetector(
        model_path=model_cfg.get("path", "models/bestv5.pt"),
        conf_threshold=model_cfg.get("conf_threshold", 0.40),
        iou_threshold=model_cfg.get("iou_threshold", 0.45),
        device=model_cfg.get("device", "cpu"),
        class_map=class_map,
        role_map=role_map,
        role_conf_thresholds=model_cfg.get("role_conf_thresholds", {}),
        ignored_classes=ignored_cls,
        img_size=model_cfg.get("img_size", 640),
        debug=debug_cfg.get("enabled", False),
        # ── Modelo de Mapa (segundo modelo interno) ──────────────
        map_model_path=map_cfg.get("path"),
        map_conf_threshold=map_cfg.get("conf_threshold", 0.30),
        map_iou_threshold=map_cfg.get("iou_threshold", 0.40),
        map_enabled=map_cfg.get("enabled", False),
    )
    decision = BrawlDecisionEngine(
        combat_mode=dec_cfg.get("combat_mode", "melee"),
        melee_range=dec_cfg.get("melee_range_px", 160),
        melee_pursue_stop=dec_cfg.get("melee_pursue_stop_px", 30),
        ranged_attack_range=dec_cfg.get("ranged_attack_range_px", 380),
        ranged_keep_distance=dec_cfg.get("ranged_keep_distance_px", 250),
        ball_pickup_range=dec_cfg.get("ball_pickup_range_px", 60),
        ball_defend_y_ratio=dec_cfg.get("ball_defend_y_ratio", 0.55),
        ball_shoot_y_ratio=dec_cfg.get("ball_shoot_y_ratio", 0.15),
        ball_goal_x=dec_cfg.get("ball_goal_x", 0.5),
        # ── Map Awareness ───────────────────────────────────────
        map_enabled=map_cfg.get("enabled", False),
        obstacle_avoidance=dec_cfg.get("obstacle_avoidance", True),
        bush_tactics=dec_cfg.get("bush_tactics", True),
        pathfinding_step=dec_cfg.get("pathfinding_step", 40),
        max_avoid_angle=dec_cfg.get("max_avoid_angle", 70.0),
        # ── Funcionalidades Táticas ──────────────────────────────
        collect_items=dec_cfg.get("collect_items", True),
        attack_power_boxes=dec_cfg.get("attack_power_boxes", True),
        check_wall_los=dec_cfg.get("check_wall_los", True),
        gas_evasion_enabled=dec_cfg.get("gas_evasion_enabled", True),
        gas_danger_margin_px=dec_cfg.get("gas_danger_margin_px", 100),
    )
    controller = BrawlController(key_config=ctrl_cfg)
    ui_automator = BrawlUIAutomator(config=config, controller=controller)

    # Injeta o detector no decision engine para pathfinding
    decision.set_detector(detector)
    print("[Main] BrawlDetector injetado no DecisionEngine para pathfinding.")

    # Resolve o diretório de coleta de dados em relação ao projeto
    _raw_save_dir = coll_cfg.get("save_dir", "collected_data")
    if not os.path.isabs(_raw_save_dir):
        _save_dir = os.path.join(_project_root, _raw_save_dir.replace("brawl_bot/", ""))
    else:
        _save_dir = _raw_save_dir

    collector = DataCollector(
        save_dir=_save_dir,
        save_low_conf_only=coll_cfg.get("save_low_conf_only", True),
        min_conf=coll_cfg.get("min_conf_save", 0.20)
    )

    # Logger de estados do bot
    logger = BotLogger(summary_interval=30)

    # Flags de Controle Globais
    bot_enabled = False
    collector_enabled = coll_cfg.get("enabled", False)

    print("\n" + "-" * 50)
    print("CONTROLES DO BOT:")
    print("  [F8]  -> LIGAR / DESLIGAR Automação do Bot")
    print("  [F9]  -> LIGAR / DESLIGAR Coleta de Dados")
    print("  [ESC] -> SAIR do Programa")
    print("-" * 50 + "\n")

    # Mapeamento de Teclas de Atalho globais
    def toggle_bot():
        nonlocal bot_enabled
        bot_enabled = not bot_enabled
        status = "ATIVADO" if bot_enabled else "DESATIVADO"
        print(f"\n[BOT AUTOMATION] -> {status}")
        if not bot_enabled:
            controller.stop_all()

    def toggle_collector():
        nonlocal collector_enabled
        collector_enabled = not collector_enabled
        status = "ATIVADA" if collector_enabled else "DESATIVADA"
        print(f"\n[DATA COLLECTOR] -> {status}")

    keyboard.add_hotkey("f8", toggle_bot)
    keyboard.add_hotkey("f9", toggle_collector)

    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0.0

    try:
        while True:
            start_time = time.time()

            # A. Captura de Tela
            frame, region_info = capture.get_frame()
            if frame is None or frame.size == 0:
                time.sleep(0.01)
                continue

            # B. Detecção com Visão Computacional (gameplay + mapa num só passo)
            detections = detector.detect(frame)

            # C. Tomada de Decisão Tática
            actions = decision.process(detections)

            # C2. Registo de estado no log
            logger.log_frame(detections, actions, bot_enabled, current_fps)

            # C3. Automação de Interface (Lobby / Play Again)
            ui_interacted = False
            if bot_enabled:
                ui_interacted = ui_automator.process(frame, region_info, detections, actions["state"])

            # D. Execução de Automação de Combate (Se o Bot estiver Ativado via F8)
            if bot_enabled and not ui_interacted:
                controller.apply_movement(actions["move_direction"])
                
                if actions["use_super"]:
                    controller.use_super(actions["target_pos"])
                elif actions["attack"]:
                    controller.attack(actions["target_pos"])
            elif not bot_enabled:
                controller.stop_all()

            # E. Coleta Ativa de Dados (Se Ativada via F9 ou Config)
            if collector_enabled:
                collector.process_frame(frame, detections)

            # F. Métricas de Desempenho (FPS)
            fps_counter += 1
            if time.time() - fps_start_time >= 1.0:
                current_fps = fps_counter / (time.time() - fps_start_time)
                fps_counter = 0
                fps_start_time = time.time()

            # G. Exibição da Interface HUD no OpenCV (Preview)
            if emul_cfg.get("show_preview", True):
                bot_status_str = f"{actions['state']} | BOT: {'ON' if bot_enabled else 'OFF'} | FPS: {current_fps:.1f}"
                hud_frame = detector.draw_hud(frame, detections, state_info=bot_status_str)
                
                # Redimensiona janela preview para visualização confortável
                preview_small = cv2.resize(hud_frame, (960, 540))
                cv2.imshow("Brawl Stars AI Bot - Live Preview", preview_small)

                # Tecla 'q' ou 'ESC' no OpenCV fecha a aplicação
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord('q'):
                    print("[Main] Encerrando por solicitação na janela...")
                    break

            # Limita uso excessivo de CPU
            elapsed = time.time() - start_time
            target_delay = 1.0 / emul_cfg.get("target_fps", 60)
            if elapsed < target_delay:
                time.sleep(target_delay - elapsed)

    except KeyboardInterrupt:
        print("[Main] Interrupção por teclado (Ctrl+C).")
    finally:
        print("[Main] Limpando recursos e parando controles...")
        logger.close()
        controller.stop_all()
        capture.close()
        cv2.destroyAllWindows()
        print("[Main] Bot encerrado com sucesso!")

if __name__ == "__main__":
    main()
