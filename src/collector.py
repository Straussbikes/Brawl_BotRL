import os
import cv2
import time
import numpy as np
from typing import Dict, Any

class DataCollector:
    """
    Coletor de Dados de Gameplay em Tempo Real (Active Learning).
    Salva capturas de tela quando o modelo apresenta baixa confiança ou sob demanda.
    """

    def __init__(self, save_dir: str = "brawl_bot/collected_data", save_low_conf_only: bool = True, min_conf: float = 0.20):
        self.save_dir = save_dir
        self.images_dir = os.path.join(save_dir, "images")
        self.labels_dir = os.path.join(save_dir, "labels")
        self.save_low_conf_only = save_low_conf_only
        self.min_conf = min_conf
        self.saved_count = 0
        self.last_save_time = 0.0

        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)

    def process_frame(self, frame: np.ndarray, detections: Dict[str, Any], force_save: bool = False) -> bool:
        """
        Avalia o frame e as detecções atuais para salvar a imagem e o rascunho do rótulo YOLO.
        """
        now = time.time()
        # Evita salvar múltiplos quadros em menos de 0.5s
        if not force_save and (now - self.last_save_time < 0.5):
            return False

        raw_dets = detections.get("raw_detections", [])
        
        # Condição de salvamento por baixa confiança
        has_low_conf = any(det["conf"] < self.min_conf for det in raw_dets) if raw_dets else True
        should_save = force_save or (self.save_low_conf_only and has_low_conf) or not self.save_low_conf_only

        if should_save:
            timestamp = int(time.time() * 1000)
            img_name = f"frame_{timestamp}.jpg"
            label_name = f"frame_{timestamp}.txt"

            img_path = os.path.join(self.images_dir, img_name)
            label_path = os.path.join(self.labels_dir, label_name)

            # Salva imagem JPEG
            cv2.imwrite(img_path, frame)

            # Salva anotações rascunho no formato YOLO (class_id x_center y_center width height)
            h, w, _ = frame.shape
            with open(label_path, "w") as f:
                for det in raw_dets:
                    cid = det["class_id"]
                    cx, cy = det["center"]
                    dw = det["w"]
                    dh = det["h"]
                    
                    # Normalização [0.0, 1.0]
                    norm_cx = cx / w
                    norm_cy = cy / h
                    norm_w = dw / w
                    norm_h = dh / h
                    f.write(f"{cid} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}\n")

            self.saved_count += 1
            self.last_save_time = now
            print(f"[DataCollector] Frame salvo: {img_name} (Total: {self.saved_count})")
            return True

        return False
