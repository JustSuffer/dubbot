"""
Dubbot Web Application Package.

Provides a modern, 100% local web interface for uploading videos, selecting
target languages, tracking real-time dubbing progress, and previewing/downloading
dubbed videos.
"""

from dubbot.web.server import create_app

__all__ = ["create_app"]
