"""Application configuration for the Digital Image Processing web app."""

import os


class Config:
    """Configuration settings for local development and production WSGI hosting."""

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # Supported upload formats required by the project specification
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

    # Limit upload size to 10 MB to prevent oversized payloads
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024

    # Server defaults: bind 0.0.0.0 automatically when a cloud PORT is provided
    PORT = int(os.environ.get("PORT") or os.environ.get("FLASK_PORT", 5000))
    HOST = os.environ.get("FLASK_HOST") or (
        "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    )
    DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
