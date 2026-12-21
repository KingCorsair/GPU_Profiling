"""RunPod queue worker for the live Playground. Start with python -m csnbs.runpod_worker."""

import base64
import os
import re
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter_ns

from PIL import Image

MODEL_ID = "liuhaotian/llava-v1.5-7b"
TOKEN_OPTIONS = (576, 128)
MAX_OUTPUT = 128
MAX_IMAGE_BYTES = 5 * 1024 * 1024
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
REQUEST_ID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", re.IGNORECASE
)


class _WorkerTimer:
    """Measure one job using the Transformers streamer callbacks without retaining tokens."""

    def __init__(self):
        self.started_ns = perf_counter_ns()
        self.ttft_ms = None

    def elapsed_ms(self):
        return (perf_counter_ns() - self.started_ns) / 1_000_000

    def put(self, token_ids):
        # Batch-one greedy generation sends the prompt/BOS as [1, length],
        # then each generated token (including EOS) on the CPU as [1].
        if self.ttft_ms is None and token_ids.shape == (1,):
            self.ttft_ms = self.elapsed_ms()

    def end(self):
        pass  # The worker returns a single decoded answer after generation.


def _validate_generation(data):
    question = data["question"]
    if (
        not isinstance(question, str)
        or not question.strip()
        or len(question) > 2000
        or "<image>" in question
        or type(data["visual_token_num"]) is not int
        or data["visual_token_num"] not in TOKEN_OPTIONS
        or data["important_ratio"] != 0.5
        or type(data["max_output_tokens"]) is not int
        or not 1 <= data["max_output_tokens"] <= MAX_OUTPUT
    ):
        raise ValueError("Unsupported generation settings")

    encoded = data["image_b64"]
    if not isinstance(encoded, str) or len(encoded) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise ValueError("Invalid image size")
    image = base64.b64decode(encoded, validate=True)
    if len(image) > MAX_IMAGE_BYTES:
        raise ValueError("Image too large")
    with Image.open(BytesIO(image), formats=[FORMATS[data["image_mime"]]]) as source:
        # LLaVA pads to a square, so a pixel-count check alone misses very wide images.
        if max(source.size) > 4096 or getattr(source, "is_animated", False):
            raise ValueError("Unsupported image dimensions or animation")
        source.load()
    return image


def build_handler(server, commit):
    """Bind the model once per worker. Never serve the benchmark's fake mode."""
    if (
        not re.fullmatch(r"[0-9a-f]{40}", commit)
        or not server._model_loaded()
        or server.model.device.type != "cuda"
        or server.model.get_important_ratio() != 0.5
        or server.MODEL_PATH.name != "llava-v1.5-7b"
    ):
        raise RuntimeError("The expected CUDA model and source revision are required")

    identity = {
        "server_mode": "model",
        "model": MODEL_ID,
        "method": "VisPruner",
        "git_commit": commit,
        "gpu": [server.torch.cuda.get_device_name(server.model.device)],
        "important_ratio": server.model.get_important_ratio(),
    }
    busy = Lock()

    async def handler(job):
        timer = _WorkerTimer()
        try:
            data = job["input"]
            if not REQUEST_ID.fullmatch(data["request_id"]):
                raise ValueError("Invalid request ID")
            if data["action"] == "warmup":
                return {
                    **identity,
                    "state": "READY",
                    "visual_token_options": list(TOKEN_OPTIONS),
                    "max_output_tokens": MAX_OUTPUT,
                    "supports_streaming": False,
                }
            if data["action"] != "generate":
                raise ValueError("Unsupported action")
            image = _validate_generation(data)
        except Exception:  # noqa: BLE001
            # Neither a malformed input nor an image decoder error should echo user data.
            return {"error": "invalid_request"}

        # The existing batch-one service reads both settings from process state.
        # Refuse concurrent generations instead of sharing or queueing their settings.
        if not busy.acquire(blocking=False):
            return {"error": "model_busy"}
        try:
            previous_visual = server.model.visual_token_num
            previous_output = server.MAX_NEW_TOKENS
            try:
                server.model.visual_token_num = data["visual_token_num"]
                server.MAX_NEW_TOKENS = data["max_output_tokens"]
                observations = {}
                answer = await server._infer_model(
                    image, data["question"].strip(), observations, streamer=timer
                )
            finally:
                server.model.visual_token_num = previous_visual
                server.MAX_NEW_TOKENS = previous_output

            # Use the wrapper's observed kept-token count, never a requested count as evidence.
            if observations.get("visual_tokens") != data["visual_token_num"]:
                return {"error": "model_unavailable"}
            return {
                **identity,
                "request_id": data["request_id"],
                "answer": answer,
                "visual_token_num": observations["visual_tokens"],
                "n_input_tokens": observations.get("multimodal_prompt_tokens"),
                "n_output_tokens": observations.get("generated_token_steps"),
                "ttft_ms": timer.ttft_ms,
                "total_ms": timer.elapsed_ms(),
            }
        except Exception:  # noqa: BLE001
            # Never expose tokenizer or model exceptions in a RunPod result.
            return {"error": "model_unavailable"}
        finally:
            busy.release()

    return handler


if __name__ == "__main__":
    import runpod

    checkpoint = Path(os.environ["MODEL_PATH"])
    if not (checkpoint / "config.json").is_file():
        raise RuntimeError(
            f"Missing LLaVA checkpoint at {checkpoint.resolve()}. Check the RunPod cached model and revision."
        )

    from csnbs import server

    runpod.serverless.start({"handler": build_handler(server, os.environ.get("GIT_COMMIT", ""))})
