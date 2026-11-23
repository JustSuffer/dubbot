#!/usr/bin/env python3
"""
Dubbot Web Studio Launcher.

Launches the 100% local AI Video Dubbing web application.
"""

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dubbot.web import create_app


def setup_logging(debug: bool = False):
    """Set up UTF-8 console logging."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%H:%M:%S",
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers = [handler]


def main():
    parser = argparse.ArgumentParser(
        description="Dubbot Web Studio - 100% Local AI Video Dubbing Web Interface",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address to bind the web server to (e.g. 127.0.0.1 or 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port number to listen on",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Hardware accelerator for AI models (auto, cuda, cpu)",
    )
    parser.add_argument(
        "--whisper_model",
        type=str,
        default="base",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Default Faster-Whisper model size",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open web browser automatically on startup",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Flask debug mode and detailed logs",
    )

    args = parser.parse_args()
    setup_logging(args.debug)

    app = create_app(device=args.device, whisper_model=args.whisper_model)

    url = f"http://{args.host}:{args.port}"
    print("\n" + "=" * 62)
    print("  🚀 DUBBOT AI - 100% YEREL VIDEO DUBLAJ WEB STÜDYOSU")
    print("=" * 62)
    print(f"  Web Arayüzü  : {url}")
    print(f"  Hızlandırıcı : {args.device.upper()}")
    print(f"  Whisper      : {args.whisper_model}")
    print("  Özellikler   : Sıfır Bulut / Ses Klonlama / Zaman Senkronizasyonu")
    print("=" * 62)
    print("  Durdurmak için terminalde Ctrl+C tuşlarına basın.\n")

    if not args.no_browser:
        def open_browser():
            import time
            time.sleep(1.2)
            try:
                webbrowser.open_new_tab(url)
            except Exception:
                pass

        import threading
        threading.Thread(target=open_browser, daemon=True).start()

    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
