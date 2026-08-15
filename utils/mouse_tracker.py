import ctypes
import time
import pygetwindow as gw

class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

def get_mouse_pos():
    pt = POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y

def main():
    print("="*75)
    print(" FERRAMENTA DE COORDENADAS DO RATO PARA O CONFIG.YAML ")
    print("="*75)
    print("Coloque o rato por cima do botão JOGAR ou JOGAR DE NOVO no BlueStacks.")
    print("Use os valores 'Normalizado config.yaml' para colar no seu config.yaml!")
    print("Pressione Ctrl+C na consola para sair.\n")
    
    window_title = "BlueStacks"
    
    try:
        while True:
            mx, my = get_mouse_pos()
            
            windows = gw.getWindowsWithTitle(window_title)
            if windows:
                win = windows[0]
                
                # Coordenadas relativas à janela do emulador
                rel_x = mx - win.left
                rel_y = my - win.top
                
                # Valores normalizados de 0.0 a 1.0
                norm_x = rel_x / win.width if win.width > 0 else 0
                norm_y = rel_y / win.height if win.height > 0 else 0
                
                # Impede valores fora da janela para não confundir
                if 0 <= norm_x <= 1 and 0 <= norm_y <= 1:
                    print(f"\rAbsoluto: ({mx:4}, {my:4}) | Normalizado config.yaml: [{norm_x:.2f}, {norm_y:.2f}]           ", end="")
                else:
                    print(f"\rAbsoluto: ({mx:4}, {my:4}) | Rato FORA do {window_title}                             ", end="")
            else:
                print(f"\rAbsoluto: ({mx:4}, {my:4}) | Emulador '{window_title}' não encontrado.             ", end="")
            
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n\nFerramenta encerrada.")

if __name__ == "__main__":
    main()
