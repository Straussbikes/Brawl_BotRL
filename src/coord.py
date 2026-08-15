import cv2
import mss
import numpy as np
import time

# ==========================================================
# CONFIGURAÇÕES (use as coordenadas que você encontrou)
# ==========================================================
MONITOR = {
    "top": 44,
    "left": -1765,
    "width": 1593,
    "height": 886
}

def testar_captura():
    """Testa a captura de tela do BlueStacks em tempo real"""
    
    print("🎮 Iniciando teste de captura do BlueStacks...")
    print(f"📐 Coordenadas: top={MONITOR['top']}, left={MONITOR['left']}, width={MONITOR['width']}, height={MONITOR['height']}")
    print("🔴 Pressione 'q' para sair")
    
    with mss.mss() as sct:
        # Ajusta o monitor para captura
        monitor = MONITOR
        
        frame_count = 0
        fps_start = time.time()
        
        while True:
            # 1. Captura a tela
            img = sct.grab(monitor)
            frame = np.array(img)
            
            # 2. Converte BGRA para BGR (OpenCV)
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            
            # 3. Redimensiona para caber na tela (opcional)
            escala = 0.7
            largura = int(frame_bgr.shape[1] * escala)
            altura = int(frame_bgr.shape[0] * escala)
            frame_redim = cv2.resize(frame_bgr, (largura, altura))
            
            # 4. Mostra informações na imagem
            frame_count += 1
            fps = frame_count / (time.time() - fps_start)
            
            cv2.putText(frame_redim, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame_redim, f"Frame: {frame_count}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame_redim, f"Res: {frame_bgr.shape[1]}x{frame_bgr.shape[0]}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 5. Mostra a janela
            cv2.imshow('Brawl Stars - Captura de Tela', frame_redim)
            
            # 6. Sai com 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cv2.destroyAllWindows()
    print("\n✅ Teste finalizado!")

if __name__ == "__main__":
    testar_captura()