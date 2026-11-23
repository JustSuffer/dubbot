"""
Dubbot Web Task Manager.

Coordinates background video dubbing tasks, real-time logging, stage tracking,
and GPU task serialization to prevent Out-Of-Memory errors.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from dubbot.pipeline import DubbingPipeline


@dataclass
class DubbingTask:
    task_id: str
    input_filename: str
    input_path: Path
    target_langs: List[str]
    source_lang: Optional[str] = "auto"
    whisper_model: str = "base"
    audio_codec: str = "aac"
    speaker_wav: Optional[Path] = None
    status: str = "queued"  # queued, processing, completed, failed
    progress: float = 0.0
    stage: int = 0
    total_stages: int = 6
    stage_message: str = "Sırada bekliyor..."
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    elapsed_sec: float = 0.0
    outputs: List[Dict[str, Any]] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "input_filename": self.input_filename,
            "target_langs": self.target_langs,
            "source_lang": self.source_lang,
            "whisper_model": self.whisper_model,
            "audio_codec": self.audio_codec,
            "status": self.status,
            "progress": round(self.progress, 3),
            "progress_percent": int(self.progress * 100),
            "stage": self.stage,
            "total_stages": self.total_stages,
            "stage_message": self.stage_message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "elapsed_sec": round(self.elapsed_sec, 1),
            "outputs": self.outputs,
            "logs": self.logs[-50:],  # return last 50 log messages
            "log_count": len(self.logs),
            "error": self.error,
        }


class MemoryLogHandler(logging.Handler):
    """Logging handler that captures log records into a list in real time."""

    def __init__(self, callback: Callable[[str], None]):
        super().__init__()
        self.callback = callback
        self.setFormatter(
            logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s", datefmt="%H:%M:%S")
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.callback(msg)
        except Exception:
            self.handleError(record)


class TaskManager:
    """
    Thread-safe Task Manager managing serial GPU execution of dubbing tasks.
    """

    def __init__(
        self,
        upload_dir: Path,
        output_dir: Path,
        device: str = "auto",
        default_whisper_model: str = "base",
    ):
        self.upload_dir = Path(upload_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = device
        self.default_whisper_model = default_whisper_model

        self.tasks: Dict[str, DubbingTask] = {}
        self._lock = threading.Lock()
        # Single worker thread to protect GPU memory (RTX 3060 12GB)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dubbot-worker")
        
        # Pipeline cache per whisper_model and audio_codec
        self._pipelines: Dict[str, DubbingPipeline] = {}
        self._pipeline_lock = threading.Lock()

    def get_pipeline(self, whisper_model: str, audio_codec: str) -> DubbingPipeline:
        """Get or lazily create a pipeline instance."""
        cache_key = f"{whisper_model}_{audio_codec}"
        with self._pipeline_lock:
            if cache_key not in self._pipelines:
                self._pipelines[cache_key] = DubbingPipeline(
                    whisper_model=whisper_model,
                    device=self.device,
                    audio_codec=audio_codec,
                    keep_temp=False,
                )
            return self._pipelines[cache_key]

    def create_task(
        self,
        input_filename: str,
        input_path: Path,
        target_langs: List[str],
        source_lang: Optional[str] = "auto",
        whisper_model: str = "base",
        audio_codec: str = "aac",
        speaker_wav: Optional[Path] = None,
    ) -> DubbingTask:
        task_id = uuid.uuid4().hex[:12]
        task = DubbingTask(
            task_id=task_id,
            input_filename=input_filename,
            input_path=input_path,
            target_langs=target_langs,
            source_lang=source_lang,
            whisper_model=whisper_model,
            audio_codec=audio_codec,
            speaker_wav=speaker_wav,
        )

        with self._lock:
            self.tasks[task_id] = task

        # Submit to background executor
        self._executor.submit(self._run_task, task_id)
        return task

    def get_task(self, task_id: str) -> Optional[DubbingTask]:
        with self._lock:
            return self.tasks.get(task_id)

    def list_tasks(self) -> List[Dict[str, Any]]:
        with self._lock:
            # Sort newest first
            sorted_tasks = sorted(self.tasks.values(), key=lambda t: t.created_at, reverse=True)
            return [t.to_dict() for t in sorted_tasks]

    def _run_task(self, task_id: str) -> None:
        task = self.get_task(task_id)
        if not task:
            return

        task.status = "processing"
        task.started_at = time.time()
        task.stage_message = "Dublaj hattı başlatılıyor..."
        task.logs.append(f"[{time.strftime('%H:%M:%S')}] Dublaj görevi başlatıldı: {task.input_filename}")

        # Set up memory log handler for dubbot loggers
        log_handler = MemoryLogHandler(lambda line: task.logs.append(line))
        dubbot_logger = logging.getLogger("dubbot")
        dubbot_logger.addHandler(log_handler)

        try:
            pipeline = self.get_pipeline(task.whisper_model, task.audio_codec)
            total_targets = len(task.target_langs)

            for idx, target_lang in enumerate(task.target_langs, start=1):
                clean_lang = target_lang.strip()
                if not clean_lang:
                    continue

                lang_base_progress = (idx - 1) / total_targets
                lang_progress_slice = 1.0 / total_targets

                def progress_cb(stage: int, total_stages: int, message: str, stage_pct: float) -> None:
                    overall_pct = lang_base_progress + (stage_pct * lang_progress_slice)
                    task.stage = stage
                    task.total_stages = total_stages
                    if total_targets > 1:
                        task.stage_message = f"[{idx}/{total_targets} - {clean_lang.upper()}] {message}"
                    else:
                        task.stage_message = message
                    task.progress = min(overall_pct, 1.0)
                    task.elapsed_sec = time.time() - (task.started_at or time.time())

                # Generate clean destination path in outputs directory
                stem = Path(task.input_filename).stem
                tr_map = str.maketrans("çğışöüÇĞİŞÖÜ", "cgisouCGISOU")
                safe_lang = clean_lang.translate(tr_map).replace("-", "_").lower()
                out_video_name = f"{task_id}_{stem}_dubbed_{safe_lang}.mp4"
                out_video_path = self.output_dir / out_video_name

                task.logs.append(f"[{time.strftime('%H:%M:%S')}] Hedef dil işleniyor: {clean_lang} -> {out_video_name}")

                report = pipeline.run(
                    video_path=task.input_path,
                    target_lang=clean_lang,
                    source_lang=task.source_lang,
                    output_video_path=out_video_path,
                    speaker_wav=task.speaker_wav,
                    progress_callback=progress_cb,
                )

                output_info = {
                    "target_lang": clean_lang,
                    "output_filename": out_video_name,
                    "output_path": str(out_video_path),
                    "file_size_mb": round(os.path.getsize(out_video_path) / (1024 * 1024), 2)
                    if out_video_path.exists()
                    else 0,
                    "duration_sec": report.get("total_duration_sec", 0),
                    "segments_count": report.get("total_segments", 0),
                    "elapsed_sec": report.get("elapsed_time_sec", 0),
                    "segments": report.get("segments", []),
                }
                task.outputs.append(output_info)

            task.status = "completed"
            task.progress = 1.0
            task.stage = 6
            task.stage_message = "Dublaj başarıyla tamamlandı!"
            task.completed_at = time.time()
            task.elapsed_sec = task.completed_at - (task.started_at or task.completed_at)
            task.logs.append(f"[{time.strftime('%H:%M:%S')}] İşlem tamamlandı! Toplam süre: {task.elapsed_sec:.1f}s")

        except Exception as exc:
            logging.exception("Web task failed: %s", exc)
            task.status = "failed"
            task.error = str(exc)
            task.stage_message = f"Hata oluştu: {exc}"
            task.completed_at = time.time()
            task.elapsed_sec = task.completed_at - (task.started_at or task.completed_at)
            task.logs.append(f"[{time.strftime('%H:%M:%S')}] [HATA] {exc}")

        finally:
            dubbot_logger.removeHandler(log_handler)
