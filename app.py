"""Flask application entry point for the Digital Image Processing web app."""

from flask import Flask, jsonify

from config import Config
from routes.api import api_bp


def create_app(config_class=Config):
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_object(config_class)

    app.register_blueprint(api_bp)

    @app.errorhandler(413)
    def file_too_large(_error):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Uploaded file exceeds the 10 MB size limit.",
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def not_found(_error):
        return jsonify({"success": False, "error": "Endpoint not found."}), 404

    @app.errorhandler(500)
    def internal_error(_error):
        return jsonify({"success": False, "error": "Internal server error."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host=app.config["HOST"],
        port=app.config["PORT"],
        debug=app.config["DEBUG"],
    )
