"""Le Idiot Pro API on Modal: OpenAI-compatible llama.cpp server, scales to zero."""
import subprocess
import time
import urllib.request

import modal

PORT = 8080
MODEL = "/models/le-idiot-pro-Q4_K_M.gguf"

image = modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server", add_python="3.12").entrypoint([])
volume = modal.Volume.from_name("le-idiot-pro")

app = modal.App("le-idiot-pro-api", image=image)


@app.function(cpu=2.0, memory=3072, scaledown_window=300, timeout=600, volumes={"/models": volume})
@modal.concurrent(max_inputs=8)
@modal.web_server(port=PORT, startup_timeout=180, label="le-idiot-pro-api")
def serve():
    subprocess.Popen([
        "/app/llama-server", "-m", MODEL, "--alias", "le-idiot-pro",
        "--host", "0.0.0.0", "--port", str(PORT),
        "-c", "4096", "--parallel", "4", "-t", "2", "-n", "256",
        "--temp", "0.8", "--top-p", "0.9", "--repeat-penalty", "1.12",
        "--no-webui",
    ])
    # The port opens before the model loads; wait so no request gets a 503.
    for _ in range(170):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                return
        except Exception:
            pass
        time.sleep(1)
