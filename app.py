#!/usr/bin/env python3
"""
Dubbot AI - Hugging Face Spaces & Gradio Web Interface.
Runs 100% locally or on Hugging Face Spaces (Free CPU or GPU tier).
"""

from __future__ import annotations

import inspect
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add src to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# IMPORTANT: `spaces` must be imported before `torch` or any CUDA-related package on ZeroGPU.
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
import torch
from dubbot.pipeline import DubbingPipeline
from dubbot.synthesizer import XTTS_LANGUAGES

if spaces is not None:
    _gpu_decorator = spaces.GPU(duration=180)
else:
    def _gpu_decorator(fn):
        return fn

# Language catalog with flags and dual naming
LANGUAGE_CHOICES = [
    ("🇹🇷 Türkçe (tr)", "türkçe"),
    ("🇯🇵 Japonca (ja)", "japonca"),
    ("🇨🇳 Çince / Mandarin (zh-cn)", "çince"),
    ("🇬🇧 İngilizce (en)", "ingilizce"),
    ("🇸🇦 Arapça (ar)", "arapça"),
    ("🇪🇸 İspanyolca (es)", "ispanyolca"),
    ("🇩🇪 Almanca (de)", "almanca"),
    ("🇫🇷 Fransızca (fr)", "fransızca"),
    ("🇮🇹 İtalyanca (it)", "italyanca"),
    ("🇵🇹 Portekizce (pt)", "portekizce"),
    ("🇷🇺 Rusça (ru)", "rusça"),
    ("🇰🇷 Korece (ko)", "korece"),
    ("🇳🇱 Flemenkçe (nl)", "flemenkçe"),
    ("🇵🇱 Lehçe (pl)", "lehçe"),
    ("🇨🇿 Çekçe (cs)", "çekçe"),
    ("🇭🇺 Macarca (hu)", "macarca"),
    ("🇮🇳 Hintçe (hi)", "hintçe"),
]

# Pipeline caching (device resolved lazily inside GPU worker to avoid early CUDA init)
_PIPELINE_CACHE: Dict[str, DubbingPipeline] = {}


def get_pipeline(whisper_model: str, audio_codec: str) -> DubbingPipeline:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = f"{whisper_model}_{audio_codec}_{device}"
    if key not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[key] = DubbingPipeline(
            whisper_model=whisper_model,
            device=device,
            audio_codec=audio_codec,
            keep_temp=False,
        )
    return _PIPELINE_CACHE[key]


@_gpu_decorator
def dub_video(
    video_path: Optional[str],
    target_lang: str,
    source_lang: str,
    whisper_model: str,
    audio_codec: str,
    progress=gr.Progress(track_tqdm=True),
) -> Tuple[Optional[str], Optional[List[Dict[str, Any]]], str]:
    if not video_path or not os.path.isfile(video_path):
        return None, None, "⚠️ Lütfen önce bir video dosyası yükleyin veya örneklerden birini seçin."

    start_time = time.time()
    progress(0.05, desc="Dubbing motoru başlatılıyor...")

    try:
        pipeline = get_pipeline(whisper_model=whisper_model, audio_codec=audio_codec)

        def progress_cb(stage: int, total_stages: int, message: str, stage_pct: float):
            stage_descs = {
                1: "[1/6] 🎵 Orijinal ses ayrıştırılıyor...",
                2: "[2/6] 📝 Whisper ile konuşmalar çözülüyor...",
                3: f"[3/6] 🌐 '{target_lang}' diline çevriliyor...",
                4: "[4/6] 🎙️ XTTSv2 ile ses klonlanıyor...",
                5: "[5/6] ⏱️ Zaman senkronizasyonu ayarlanıyor...",
                6: "[6/6] 🎬 Video montajı tamamlanıyor...",
            }
            desc = stage_descs.get(stage, message)
            progress(stage_pct, desc=desc)

        out_dir = Path(tempfile.gettempdir()) / "dubbot_hf_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(video_path).stem
        out_video = out_dir / f"{stem}_dubbed_{target_lang}_{int(time.time())}.mp4"

        report = pipeline.run(
            video_path=video_path,
            target_lang=target_lang,
            source_lang=source_lang if source_lang != "auto" else None,
            output_video_path=out_video,
            progress_callback=progress_cb,
        )

        elapsed = round(time.time() - start_time, 1)
        segments = report.get("segments", [])
        status_msg = f"✅ Dublaj başarıyla tamamlandı! (Toplam Süre: {elapsed}s, Parça Sayısı: {len(segments)})"
        progress(1.0, desc="Tamamlandı!")
        return str(out_video), segments, status_msg

    except Exception as exc:
        return None, None, f"❌ Hata: {exc}"


_THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="purple",
    neutral_hue="slate",
)
_CSS = """
.container { max-width: 1200px; margin: auto; }
.badge-ai { background: linear-gradient(135deg, #6366f1, #ec4899); color: white; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: bold; }
"""
_BLOCKS_SUPPORTS_THEME = "theme" in inspect.signature(gr.Blocks.__init__).parameters

# Build Gradio UI
_blocks_kwargs: Dict[str, Any] = {"title": "Dubbot AI - Video Dublaj Stüdyosu"}
if _BLOCKS_SUPPORTS_THEME:
    _blocks_kwargs["theme"] = _THEME
    _blocks_kwargs["css"] = _CSS

with gr.Blocks(**_blocks_kwargs) as demo:
    gr.Markdown(
        """
        # 🎙️ Dubbot AI - Video Dublaj Stüdyosu
        ### Videolarınızı orijinal konuşmacının sesiyle ve zaman senkronizasyonuyla istediğiniz dile çevirin.
        *100% Yerel / Açık Kaynak &bull; Coqui XTTSv2 &bull; Faster-Whisper &bull; NLLB-200 &bull; FFmpeg*
        """
    )

    with gr.Row():
        with gr.Column(scale=5):
            video_input = gr.Video(label="Giriş Videosu (Yükleyin veya Sürükleyin)", sources=["upload"])

            target_lang = gr.Dropdown(
                choices=LANGUAGE_CHOICES,
                value="japonca",
                label="Hedef Dil (Target Language)",
                info="Ses klonlama ile çevrilecek dili seçin",
            )

            with gr.Accordion("⚙️ Gelişmiş Ayarlar (Advanced Settings)", open=False):
                source_lang = gr.Dropdown(
                    choices=[("🌐 Otomatik Tespit (Auto)", "auto"), ("🇹🇷 Türkçe", "tr"), ("🇬🇧 İngilizce", "en"), ("🇪🇸 İspanyolca", "es")],
                    value="auto",
                    label="Kaynak Dil (Source Language)",
                )
                whisper_model = gr.Dropdown(
                    choices=[("⚡ Tiny (Hızlı, CPU için ideal)", "tiny"), ("⚖️ Base (Önerilen)", "base"), ("🎯 Small", "small")],
                    value="base",
                    label="Whisper Modeli",
                )
                audio_codec = gr.Radio(
                    choices=[("AAC (Yüksek Kalite)", "aac"), ("MP3 (Geniş Uyumluluk)", "mp3")],
                    value="aac",
                    label="Çıktı Ses Codec'i",
                )

            btn_submit = gr.Button("🚀 Dublajı Başlat / Start Dubbing", variant="primary", size="lg")

        with gr.Column(scale=5):
            video_output = gr.Video(label="Dublajlı Video (Dubbed Video)", interactive=False)
            status_output = gr.Markdown("⏳ Video yükleyin ve dublajı başlatın.")
            segments_output = gr.JSON(label="Zaman Damgalı Diyaloglar ve Çeviri Raporu")

    # Connect Action
    btn_submit.click(
        fn=dub_video,
        inputs=[video_input, target_lang, source_lang, whisper_model, audio_codec],
        outputs=[video_output, segments_output, status_output],
    )

    # Sample video library
    sample_files = [f for f in ["ksante.mp4", "demo_video.mp4", "videonuz.mp4"] if os.path.isfile(f)]
    if sample_files:
        gr.Examples(
            examples=[[f, "japonca"] for f in sample_files],
            inputs=[video_input, target_lang],
            label="🎬 Hızlı Test Örnekleri (Sample Videos)",
        )

if __name__ == "__main__":
    _launch_kwargs: Dict[str, Any] = {
        "server_name": "0.0.0.0",
        "server_port": 7860,
        "show_error": True,
    }
    if not _BLOCKS_SUPPORTS_THEME and "theme" in inspect.signature(demo.launch).parameters:
        _launch_kwargs["theme"] = _THEME
        _launch_kwargs["css"] = _CSS
    demo.queue().launch(**_launch_kwargs)
