"""
Logger de estados do bot durante o jogo.
Regista transições de estado, detecções, ações e métricas para análise pós-jogo.
"""

import os
import time
from datetime import datetime
from typing import Dict, Any, Optional


class BotLogger:
    """
    Logger que escreve estados, ações e detecções do bot para um ficheiro de log.
    """

    def __init__(self, log_dir: str = "logs", summary_interval: int = 30):
        """
        Args:
            log_dir: Diretório onde os logs são guardados.
            summary_interval: A cada quantos frames escreve um resumo das detecções.
        """
        self.summary_interval = summary_interval
        self._frame_count = 0
        self._last_state: Optional[str] = None
        self._state_start_time: float = time.time()
        self._state_durations: Dict[str, float] = {}
        self._log_file: Optional[str] = None
        self._file_handle = None

        # Cria diretório de logs
        src_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(src_dir)
        self.log_dir = os.path.join(project_root, log_dir)
        os.makedirs(self.log_dir, exist_ok=True)

        self._open_log_file()

    def _open_log_file(self) -> None:
        """Abre um novo ficheiro de log com timestamp no nome."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"bot_log_{timestamp}.txt"
        self._log_file = os.path.join(self.log_dir, filename)
        self._file_handle = open(self._log_file, "w", encoding="utf-8")
        self._write_header()
        print(f"[Logger] Ficheiro de log criado: {self._log_file}")

    def _write_header(self) -> None:
        """Escreve o cabeçalho do ficheiro de log."""
        self._file_handle.write("=" * 70 + "\n")
        self._file_handle.write("  BRAWL STARS AI BOT - LOG DE SESSÃO\n")
        self._file_handle.write(f"  Início: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self._file_handle.write("=" * 70 + "\n\n")
        self._file_handle.write(
            f"{'Frame':>6} | {'Timestamp':>12} | {'Estado':<18} | "
            f"{'Inim':>4} | {'Aliad':>4} | "
            f"{'Ação':<12} | {'Dir':>8}\n"
        )
        self._file_handle.write("-" * 70 + "\n")
        self._file_handle.flush()

    def _format_timestamp(self) -> str:
        """Formata o timestamp atual para o log."""
        return datetime.now().strftime("%H:%M:%S")

    def log_frame(
        self,
        detections: Dict[str, Any],
        actions: Dict[str, Any],
        bot_enabled: bool,
        fps: float,
    ) -> None:
        """
        Regista um frame no log.

        Args:
            detections: Dicionário de detecções do BrawlDetector.detect().
            actions: Dicionário de ações do BrawlDecisionEngine.process().
            bot_enabled: Se o bot está ativo (F8).
            fps: FPS atual.
        """
        self._frame_count += 1
        by_class = detections.get("by_class", {})

        # Contagem de detecções por papel
        num_enemies    = len(by_class.get("enemy", []))
        num_allies     = len(by_class.get("ally", []))

        state     = actions.get("state", "?")
        direction = actions.get("move_direction", "STOP")
        attacking = actions.get("attack", False)
        supering  = actions.get("use_super", False)

        # Determina a ação como texto
        if attacking:
            action_str = "ATK"
        elif supering:
            action_str = "SUPER"
        elif direction != "STOP":
            action_str = "MOVE"
        else:
            action_str = "IDLE"

        timestamp = self._format_timestamp()

        # ── Regista transição de estado ──────────────────────────────
        if state != self._last_state:
            duration = time.time() - self._state_start_time
            if self._last_state is not None:
                self._state_durations[self._last_state] = \
                    self._state_durations.get(self._last_state, 0.0) + duration
                self._file_handle.write(
                    f"\n>>> TRANSIÇÃO: {self._last_state} → {state} "
                    f"(durou {duration:.1f}s) <<<\n\n"
                )
            self._last_state = state
            self._state_start_time = time.time()

        # ── Resumo periódico (a cada N frames) ──────────────────────
        if self._frame_count % self.summary_interval == 0:
            self._file_handle.write(
                f"{'─' * 70}\n"
                f"  RESUMO Frame {self._frame_count} | FPS: {fps:.1f} | "
                f"Bot: {'ON' if bot_enabled else 'OFF'}\n"
                f"  Estado: {state} | "
                f"Inimigos: {num_enemies} | Aliados: {num_allies}\n"
                f"{'─' * 70}\n"
            )
            self._file_handle.flush()

        # ── Linha de log por frame ──────────────────────────────────
        self._file_handle.write(
            f"{self._frame_count:>6} | {timestamp:>12} | {state:<18} | "
            f"{num_enemies:>4} | {num_allies:>4} | "
            f"{action_str:<12} | {direction:>8}\n"
        )

    def close(self) -> None:
        """Fecha o ficheiro de log e escreve o resumo final da sessão."""
        if self._file_handle is None:
            return

        # Última transição
        if self._last_state is not None:
            duration = time.time() - self._state_start_time
            self._state_durations[self._last_state] = \
                self._state_durations.get(self._last_state, 0.0) + duration

        # Resumo final
        total_time = sum(self._state_durations.values())
        self._file_handle.write("\n" + "=" * 70 + "\n")
        self._file_handle.write("  RESUMO FINAL DA SESSÃO\n")
        self._file_handle.write("=" * 70 + "\n")
        self._file_handle.write(f"  Total de frames: {self._frame_count}\n")
        self._file_handle.write(f"  Tempo total:     {total_time:.1f}s\n\n")
        self._file_handle.write("  Tempo por estado:\n")

        for st, dur in sorted(self._state_durations.items(), key=lambda x: -x[1]):
            pct = (dur / total_time * 100) if total_time > 0 else 0
            self._file_handle.write(f"    {st:<20} {dur:>8.1f}s  ({pct:>5.1f}%)\n")

        self._file_handle.write("\n" + "=" * 70 + "\n")
        self._file_handle.write(f"  Fim: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self._file_handle.write("=" * 70 + "\n")
        self._file_handle.close()
        self._file_handle = None
        print(f"[Logger] Log fechado: {self._log_file}")
