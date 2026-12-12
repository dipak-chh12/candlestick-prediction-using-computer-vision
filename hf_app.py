"""Hugging Face Spaces (Gradio SDK) entrypoint serving the FastAPI + React UI."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import gradio as gr
import uvicorn

from api import app as fastapi_app

with gr.Blocks(title="Candlestick Prediction Using Computer Vision") as demo:
    gr.Markdown(
        "# Candlestick Prediction Using Computer Vision\n"
        "The full interactive React + FastAPI interface is served at `/`."
    )

# Keep /{full_path:path} SPA catch-all last so /gradio routes cleanly too
catch_all_routes = [
    r for r in fastapi_app.router.routes if getattr(r, "path", None) == "/{full_path:path}"
]
for route in catch_all_routes:
    fastapi_app.router.routes.remove(route)

app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")
for route in catch_all_routes:
    app.router.routes.append(route)

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "7860")),
        reload=False,
    )
