# 🤖 Brawl Stars AI Bot - Visão Computacional & Automação Inteligente

Um bot autônomo completo para o jogo **Brawl Stars** no Windows 10/11 (usando o emulador **BlueStacks 5**), acionado por detecção de objetos em tempo real com **YOLOv8**, captura de tela ultra-rápida (60+ FPS), tomada de decisão tática e automação por `pydirectinput`.

---

## 📁 Estrutura do Projeto

```text
brawl_bot/
├── .gitignore                   # Exclusão de arquivos temporários, logs e ambientes virtuais
├── README.md                    # Documentação e guia de uso
├── requirements.txt             # Dependências Python do projeto
├── config.yaml                  # Configurações centrais (resoluções, atalhos, modelos e limiares)
├── data.yaml                    # Configuração de classes YOLOv8
│
├── src/                         # Módulos principais do bot
│   ├── __init__.py
│   ├── main.py                  # Ponto de entrada e loop principal com HUD interativo
│   ├── capture.py               # Captura de tela em alta performance (MSS + Win32)
│   ├── detector.py              # Wrapper YOLOv8 (modelo principal + modelo de mapa)
│   ├── decision.py              # Motor de decisão tática (regras e base para RL)
│   ├── controller.py            # Automação de entradas (WASD, Atacar, Super)
│   ├── collector.py             # Coletor ativo de frames para melhoria contínua
│   ├── ui_automation.py         # Navegação automática em menus e botões
│   ├── logger.py                # Sistema de logging e HUD
│   └── coord.py                 # Funções auxiliares de coordenadas
│
├── models/                      # Pesos dos modelos treinados (.pt)
│   ├── .gitkeep
│   ├── bestv7.pt                # Modelo principal (jogadores, inimigos, gemas, caixas)
│   └── bestmapv7.pt             # Modelo de mapa (arbustos, paredes, água, etc.)
│
└── utils/                       # Utilitários de apoio
    └── mouse_tracker.py         # Rastreador de coordenadas do rato
```

---

## 🛠️ 1. Requisitos e Instalação

### Requisitos do Sistema:
- **SO**: Windows 10 / Windows 11
- **Python**: 3.10 ou superior
- **Emulador**: BlueStacks 5 (Resolução recomendada: 1280x720)
- **Placa de Vídeo**: NVIDIA GPU (opcional, mas recomendado com CUDA para >60 FPS)

### Instalação:
1. Clone o repositório ou faça o download dos arquivos:
   ```bash
   git clone https://github.com/SEU_UTILIZADOR/brawl_bot.git
   cd brawl_bot
   ```

2. Crie e ative um ambiente virtual:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏷️ 2. Classes do Modelo

As 7 classes do modelo principal (`bestv7.pt`) são:
- `0: ball` (bola - Brawl Ball)
- `1: enemy` (inimigos)
- `2: gem` (gemas - Gem Grab)
- `3: player` (próprio jogador)
- `4: power_box` (caixas de power cubes)
- `5: power_cube` (cubos coletáveis)
- `6: teammate` (aliados)

---

## 🕹️ 3. Configuração do Emulador (BlueStacks 5)

1. Abra o **BlueStacks 5** e inicie o **Brawl Stars**.
2. Configure a resolução para **1280x720** (modo paisagem).
3. Defina os controles do teclado no esquema padrão do BlueStacks:
   - **Mover**: Teclas `W`, `A`, `S`, `D`
   - **Atacar**: Tecla `Espaço` (Ataque Rápido / Auto-Aim)
   - **Super**: Tecla `E`
4. Deixe a janela do BlueStacks visível na tela (o bot detectará a janela automaticamente).

---

## ⚡ 4. Executando o Bot

Com o BlueStacks aberto e o jogo rodando:

```bash
python src/main.py
```

### Controles Globais durante a Execução:
- **[F8]** 🟢/🔴: **Ligar / Desligar a Automação do Bot** (Permite assumir o controle do jogo instantaneamente).
- **[F9]** 📸: **Ligar / Desligar Coleta Ativa de Dados** (Salva imagens automaticamente quando a confiança for baixa).
- **[ESC] ou 'q'**: Encerrar o bot com segurança.

---

## 🧠 5. Reinforcement Learning (RL)

A estrutura do módulo `src/decision.py` foi projetada para facilitar a migração de um sistema baseado em regras para **Reinforcement Learning**:
- A função `get_state_vector()` extrai um vetor normalizado de observação `[distancia_inimigo, dx_inimigo, dy_inimigo, projeteis_proximos, super_pronto, num_inimigos, num_gemas]`.
- As ações calculadas correspondem a um espaço de ações discreto ou contínuo.
