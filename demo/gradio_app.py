"""Demo launcher wrapper for root gradio application."""

from __future__ import annotations

from gradio_app import build_app


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860)
