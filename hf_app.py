"""Hugging Face Spaces (Gradio / ZeroGPU SDK) entrypoint serving FastAPI + React UI."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ["CANDLESTICK_FORCE_CPU"] = "1"

try:
    import spaces  # Must be imported before torch on Hugging Face ZeroGPU Spaces
except ImportError:
    spaces = None

import gradio as gr
from fastapi.responses import FileResponse
from gradio.routes import App

from api import _FRONTEND_DIST, app as fastapi_app


def _zero_gpu_status() -> str:
    return "Candlestick CV Inference Ready"


if spaces is not None:
    _zero_gpu_status = spaces.GPU(_zero_gpu_status)

with gr.Blocks(title="Candlestick Prediction Using Computer Vision") as demo:
    gr.Markdown(
        "# Candlestick Prediction Using Computer Vision\n"
        "Interactive React + FastAPI CV dashboard."
    )
    status_btn = gr.Button("Check Accelerator Status")
    status_out = gr.Textbox(label="Status")
    status_btn.click(fn=_zero_gpu_status, inputs=None, outputs=status_out)

# Build Gradio's FastAPI App, then keep our API, static assets, and "/" React UI first
# while keeping the catch-all SPA fallback at the very end so Gradio routes stay reachable.
g_app = App.create_app(demo)

catch_all_routes = [
    r for r in fastapi_app.router.routes if getattr(r, "path", None) == "/{full_path:path}"
]
api_and_asset_routes = [
    r for r in fastapi_app.router.routes if getattr(r, "path", None) != "/{full_path:path}"
]
gradio_routes_without_root = [
    r for r in g_app.router.routes if getattr(r, "path", None) != "/"
]

g_app.router.routes = api_and_asset_routes + gradio_routes_without_root + catch_all_routes

if _FRONTEND_DIST.exists():
    @g_app.get("/", include_in_schema=False)
    def _serve_root():
        return FileResponse(_FRONTEND_DIST / "index.html")

    root_route = g_app.router.routes.pop()
    g_app.router.routes.insert(0, root_route)

app = g_app

if __name__ == "__main__":
    print("[hf_app] Launching via Gradio App server...", flush=True)
    demo.launch(
        server_name="0.0.0.0",
        server_port=None,
        ssr_mode=False,
        _app=g_app,
        quiet=False,
    )
