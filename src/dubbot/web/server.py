"""
Dubbot Web Application Server (Flask).

Provides REST APIs, Server-Sent Events (SSE), HTTP Range video streaming,
and single-page user interface for 100% local video dubbing.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_file,
)
from werkzeug.utils import secure_filename

from dubbot.synthesizer import XTTS_LANGUAGES
from dubbot.web.task_manager import TaskManager

# Language catalog with flags and dual Turkish/English naming
LANGUAGES_CATALOG: List[Dict[str, str]] = [
    {"code": "tr", "flag": "🇹🇷", "name_tr": "Türkçe", "name_en": "Turkish", "alias": "türkçe"},
    {"code": "en", "flag": "🇬🇧", "name_tr": "İngilizce", "name_en": "English", "alias": "ingilizce"},
    {"code": "es", "flag": "🇪🇸", "name_tr": "İspanyolca", "name_en": "Spanish", "alias": "ispanyolca"},
    {"code": "fr", "flag": "🇫🇷", "name_tr": "Fransızca", "name_en": "French", "alias": "fransızca"},
    {"code": "de", "flag": "🇩🇪", "name_tr": "Almanca", "name_en": "German", "alias": "almanca"},
    {"code": "it", "flag": "🇮🇹", "name_tr": "İtalyanca", "name_en": "Italian", "alias": "italyanca"},
    {"code": "pt", "flag": "🇵🇹", "name_tr": "Portekizce", "name_en": "Portuguese", "alias": "portekizce"},
    {"code": "ru", "flag": "🇷🇺", "name_tr": "Rusça", "name_en": "Russian", "alias": "rusça"},
    {"code": "ja", "flag": "🇯🇵", "name_tr": "Japonca", "name_en": "Japanese", "alias": "japonca"},
    {"code": "zh-cn", "flag": "🇨🇳", "name_tr": "Çince (Mandarin)", "name_en": "Chinese (Simplified)", "alias": "çince"},
    {"code": "ar", "flag": "🇸🇦", "name_tr": "Arapça", "name_en": "Arabic", "alias": "arapça"},
    {"code": "ko", "flag": "🇰🇷", "name_tr": "Korece", "name_en": "Korean", "alias": "korece"},
    {"code": "nl", "flag": "🇳🇱", "name_tr": "Flemenkçe", "name_en": "Dutch", "alias": "flemenkçe"},
    {"code": "pl", "flag": "🇵🇱", "name_tr": "Lehçe", "name_en": "Polish", "alias": "lehçe"},
    {"code": "cs", "flag": "🇨🇿", "name_tr": "Çekçe", "name_en": "Czech", "alias": "çekçe"},
    {"code": "hu", "flag": "🇭🇺", "name_tr": "Macarca", "name_en": "Hungarian", "alias": "macarca"},
    {"code": "hi", "flag": "🇮🇳", "name_tr": "Hintçe", "name_en": "Hindi", "alias": "hintçe"},
]


def send_file_partial(file_path: Path) -> Response:
    """
    Serve a file with HTTP 206 Partial Content support for seeking in HTML5 video player.
    """
    if not file_path.is_file():
        abort(404)

    file_size = file_path.stat().st_size
    range_header = request.headers.get("Range", None)
    content_type, _ = mimetypes.guess_type(str(file_path))
    content_type = content_type or "video/mp4"

    if not range_header:
        # Standard full response
        resp = Response(
            file_path.read_bytes(),
            status=200,
            mimetype=content_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
            },
        )
        return resp

    # Parse byte range
    byte_range = range_header.strip().lower()
    match = re.match(r"bytes=(\d+)-(\d*)", byte_range)
    if not match:
        abort(416)

    start_str, end_str = match.groups()
    start = int(start_str)
    end = int(end_str) if end_str else file_size - 1

    if start >= file_size or end >= file_size or start > end:
        abort(416)

    length = end - start + 1

    def generate_chunks():
        with open(file_path, "rb") as f:
            f.seek(start)
            bytes_left = length
            chunk_size = 64 * 1024
            while bytes_left > 0:
                read_amount = min(chunk_size, bytes_left)
                data = f.read(read_amount)
                if not data:
                    break
                bytes_left -= len(data)
                yield data

    response = Response(
        generate_chunks(),
        status=206,
        mimetype=content_type,
        direct_passthrough=True,
    )
    response.headers.add("Content-Range", f"bytes {start}-{end}/{file_size}")
    response.headers.add("Accept-Ranges", "bytes")
    response.headers.add("Content-Length", str(length))
    return response


def create_app(
    upload_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    device: str = "auto",
    whisper_model: str = "base",
) -> Flask:
    """Application factory for Dubbot Web UI."""
    base_dir = Path(__file__).resolve().parent
    root_dir = base_dir.parent.parent.parent  # dubbot root

    app = Flask(
        __name__,
        template_folder=str(base_dir / "templates"),
        static_folder=str(base_dir / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB upload limit

    uploads = upload_dir or (root_dir / "web_uploads")
    outputs = output_dir or (root_dir / "web_outputs")
    task_manager = TaskManager(
        upload_dir=uploads,
        output_dir=outputs,
        device=device,
        default_whisper_model=whisper_model,
    )

    # -------------------------------------------------------------
    # CORS & Security Headers
    # -------------------------------------------------------------
    @app.after_request
    def add_cors_headers(response: Response) -> Response:
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, Range"
        response.headers["Access-Control-Expose-Headers"] = "Content-Range, Accept-Ranges, Content-Length"
        return response

    # -------------------------------------------------------------
    # Pages
    # -------------------------------------------------------------
    @app.route("/")
    def index():
        return render_template("index.html")

    # -------------------------------------------------------------
    # API: Languages & Samples
    # -------------------------------------------------------------
    @app.route("/api/languages")
    def get_languages():
        return jsonify(LANGUAGES_CATALOG)

    @app.route("/api/samples")
    def get_samples():
        sample_files = []
        extensions = [".mp4", ".mkv", ".mov"]
        for item in root_dir.iterdir():
            if item.is_file() and item.suffix.lower() in extensions and "dubbed" not in item.name:
                size_mb = round(item.stat().st_size / (1024 * 1024), 2)
                sample_files.append({
                    "filename": item.name,
                    "path": str(item),
                    "size_mb": size_mb,
                })
        return jsonify(sample_files)

    # -------------------------------------------------------------
    # API: Dubbing Submission
    # -------------------------------------------------------------
    @app.route("/api/dub", methods=["POST"])
    def start_dubbing():
        if "video" not in request.files:
            return jsonify({"error": "Lütfen bir video dosyası yükleyin."}), 400

        file = request.files["video"]
        if file.filename == "":
            return jsonify({"error": "Video dosyası seçilmedi."}), 400

        # Target language(s)
        target_langs_raw = request.form.get("target_langs", "japonca")
        target_langs = [l.strip() for l in re.split(r"[,;]+", target_langs_raw) if l.strip()]
        if not target_langs:
            return jsonify({"error": "En az bir hedef dil seçmelisiniz."}), 400

        source_lang = request.form.get("source_lang", "auto")
        whisper_m = request.form.get("whisper_model", "base")
        audio_codec = request.form.get("audio_codec", "aac")

        # Save uploaded file
        orig_filename = secure_filename(file.filename) or f"uploaded_video_{int(time.time())}.mp4"
        unique_name = f"{int(time.time())}_{orig_filename}"
        saved_video_path = task_manager.upload_dir / unique_name
        file.save(saved_video_path)

        # Optional speaker reference audio
        speaker_wav_path = None
        if "speaker_wav" in request.files:
            spk_file = request.files["speaker_wav"]
            if spk_file.filename:
                spk_name = f"ref_{int(time.time())}_{secure_filename(spk_file.filename)}"
                speaker_wav_path = task_manager.upload_dir / spk_name
                spk_file.save(speaker_wav_path)

        task = task_manager.create_task(
            input_filename=orig_filename,
            input_path=saved_video_path,
            target_langs=target_langs,
            source_lang=source_lang,
            whisper_model=whisper_m,
            audio_codec=audio_codec,
            speaker_wav=speaker_wav_path,
        )

        return jsonify({
            "task_id": task.task_id,
            "status": task.status,
            "message": "Dublaj görevi başlatıldı.",
        }), 202

    @app.route("/api/dub_sample", methods=["POST"])
    def start_sample_dubbing():
        data = request.get_json(force=True) if request.is_json else request.form
        sample_name = data.get("sample_name")
        if not sample_name:
            return jsonify({"error": "Örnek video adı belirtilmedi."}), 400

        sample_path = root_dir / sample_name
        if not sample_path.is_file():
            return jsonify({"error": f"Örnek video bulunamadı: {sample_name}"}), 404

        target_langs_raw = data.get("target_langs", "japonca")
        target_langs = [l.strip() for l in re.split(r"[,;]+", str(target_langs_raw)) if l.strip()]
        if not target_langs:
            return jsonify({"error": "En az bir hedef dil seçmelisiniz."}), 400

        source_lang = data.get("source_lang", "auto")
        whisper_m = data.get("whisper_model", "base")
        audio_codec = data.get("audio_codec", "aac")

        task = task_manager.create_task(
            input_filename=sample_name,
            input_path=sample_path,
            target_langs=target_langs,
            source_lang=source_lang,
            whisper_model=whisper_m,
            audio_codec=audio_codec,
        )

        return jsonify({
            "task_id": task.task_id,
            "status": task.status,
            "message": "Örnek video dublaj görevi başlatıldı.",
        }), 202

    # -------------------------------------------------------------
    # API: Task Status & Streaming Events
    # -------------------------------------------------------------
    @app.route("/api/task/<task_id>")
    def get_task_status(task_id: str):
        task = task_manager.get_task(task_id)
        if not task:
            return jsonify({"error": "Görev bulunamadı."}), 404
        return jsonify(task.to_dict())

    @app.route("/api/task/<task_id>/events")
    def task_events(task_id: str):
        """Server-Sent Events (SSE) stream for real-time progress update."""
        task = task_manager.get_task(task_id)
        if not task:
            abort(404)

        def event_stream():
            last_progress = -1
            last_status = None
            last_log_count = 0

            while True:
                current_task = task_manager.get_task(task_id)
                if not current_task:
                    break

                td = current_task.to_dict()
                if (
                    td["progress"] != last_progress
                    or td["status"] != last_status
                    or len(td["logs"]) != last_log_count
                ):
                    last_progress = td["progress"]
                    last_status = td["status"]
                    last_log_count = len(td["logs"])
                    yield f"data: {json.dumps(td)}\n\n"

                if current_task.status in ("completed", "failed"):
                    # One final payload then exit stream
                    yield f"data: {json.dumps(current_task.to_dict())}\n\n"
                    break

                time.sleep(0.5)

        return Response(event_stream(), mimetype="text/event-stream")

    @app.route("/api/tasks")
    def list_all_tasks():
        return jsonify(task_manager.list_tasks())

    # -------------------------------------------------------------
    # Media Streaming & Downloads
    # -------------------------------------------------------------
    @app.route("/stream/video/<task_id>/original")
    def stream_original_video(task_id: str):
        task = task_manager.get_task(task_id)
        if not task or not task.input_path.is_file():
            abort(404)
        return send_file_partial(task.input_path)

    @app.route("/stream/video/<task_id>/dubbed/<int:index>")
    def stream_dubbed_video(task_id: str, index: int):
        task = task_manager.get_task(task_id)
        if not task or index >= len(task.outputs):
            abort(404)
        out_path = Path(task.outputs[index]["output_path"])
        return send_file_partial(out_path)

    @app.route("/stream/sample/<filename>")
    def stream_sample_video(filename: str):
        safe_name = secure_filename(filename)
        path = root_dir / safe_name
        if not path.is_file():
            abort(404)
        return send_file_partial(path)

    @app.route("/download/<task_id>/video/<int:index>")
    def download_dubbed_video(task_id: str, index: int):
        task = task_manager.get_task(task_id)
        if not task or index >= len(task.outputs):
            abort(404)
        out_path = Path(task.outputs[index]["output_path"])
        return send_file(
            out_path,
            as_attachment=True,
            download_name=task.outputs[index]["output_filename"],
        )

    @app.route("/download/<task_id>/report/<int:index>")
    def download_report(task_id: str, index: int):
        task = task_manager.get_task(task_id)
        if not task or index >= len(task.outputs):
            abort(404)
        out_path = Path(task.outputs[index]["output_path"])
        report_path = out_path.parent / f"{out_path.stem}_report.json"
        if not report_path.is_file():
            # Generate fallback JSON
            report_data = {
                "task_id": task_id,
                "input_video": task.input_filename,
                "target_language": task.outputs[index]["target_lang"],
                "segments": task.outputs[index].get("segments", []),
            }
            return Response(
                json.dumps(report_data, ensure_ascii=False, indent=2),
                mimetype="application/json",
                headers={"Content-Disposition": f"attachment; filename={out_path.stem}_report.json"},
            )
        return send_file(
            report_path,
            as_attachment=True,
            download_name=f"{out_path.stem}_report.json",
        )

    return app
