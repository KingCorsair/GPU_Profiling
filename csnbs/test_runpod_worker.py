"""CPU-only tests of the RunPod worker using a stand-in for csnbs.server."""

import asyncio
import base64
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from PIL import Image

from csnbs.runpod_worker import MAX_IMAGE_BYTES, build_handler

COMMIT = "a" * 40


def data_url_payload(size=(2, 2), fmt="PNG", animated=False):
    stream = BytesIO()
    options = {"save_all": True, "append_images": [Image.new("RGB", size, "red")]} if animated else {}
    Image.new("RGB", size).save(stream, format=fmt, **options)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def generation(**overrides):
    return {
        "id": "runpod-job",
        "input": {
            "action": "generate",
            "request_id": str(uuid4()),
            "question": " What is here? ",
            "image_mime": "image/png",
            "image_b64": data_url_payload(),
            "visual_token_num": 128,
            "important_ratio": 0.5,
            "max_output_tokens": 32,
            **overrides,
        },
    }


class RunPodWorkerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        model = SimpleNamespace(
            device=SimpleNamespace(type="cuda"), visual_token_num=576, get_important_ratio=lambda: 0.5
        )
        self.server = SimpleNamespace(
            model=model,
            MODEL_PATH=Path("/models/llava-v1.5-7b"),
            MAX_NEW_TOKENS=64,
            torch=SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda device: "Test GPU")),
            _model_loaded=lambda: True,
            _infer_model=AsyncMock(side_effect=self.infer),
        )
        self.handle = build_handler(self.server, COMMIT)
        self.calls = []

    async def infer(self, image, question, observations, *, streamer):
        visual = self.server.model.visual_token_num
        self.calls.append((visual, self.server.MAX_NEW_TOKENS, question, image))
        streamer.put(SimpleNamespace(shape=(1, 1)))
        streamer.put(SimpleNamespace(shape=(1,)))
        streamer.end()
        observations.update(
            visual_tokens=visual,
            multimodal_prompt_tokens=visual + 30,
            generated_token_steps=1,
            generation_wall_ms=10.0,
        )
        return "A"

    async def test_warmup_and_both_token_budgets_share_identity(self):
        config = await self.handle({"input": {"action": "warmup", "request_id": str(uuid4())}})
        self.server._infer_model.assert_not_called()
        self.assertEqual(config["state"], "READY")
        self.assertEqual(config["server_mode"], "model")
        self.assertEqual(config["git_commit"], COMMIT)
        self.assertEqual(config["gpu"], ["Test GPU"])
        self.assertEqual(config["visual_token_options"], [576, 128])
        self.assertEqual(config["max_output_tokens"], 128)
        self.assertFalse(config["supports_streaming"])
        for visual, cap in [(128, 1), (576, 128)]:
            job = generation(visual_token_num=visual, max_output_tokens=cap)
            result = await self.handle(job)
            for field in ("server_mode", "git_commit", "gpu", "model", "method", "important_ratio"):
                self.assertEqual(result[field], config[field])
            self.assertEqual(result["request_id"], job["input"]["request_id"])
            self.assertEqual(result["answer"], "A")
            self.assertEqual(result["visual_token_num"], visual)
            self.assertEqual(result["n_input_tokens"], visual + 30)
            self.assertEqual(result["n_output_tokens"], 1)
            self.assertGreaterEqual(result["ttft_ms"], 0)
            self.assertLessEqual(result["ttft_ms"], result["total_ms"])
            self.assertEqual(
                self.calls[-1], (visual, cap, "What is here?", base64.b64decode(job["input"]["image_b64"]))
            )
            self.assertEqual((self.server.model.visual_token_num, self.server.MAX_NEW_TOKENS), (576, 64))

    @patch("csnbs.runpod_worker.perf_counter_ns")
    async def test_first_generated_token_and_completed_answer_use_worker_entry(self, clock):
        clock.return_value = 1_000_000_000

        async def generate(image, question, observations, *, streamer):
            clock.return_value += 5_000_000
            streamer.put(SimpleNamespace(shape=(1, 1)))  # Synthetic BOS
            clock.return_value += 7_250_000
            streamer.put(SimpleNamespace(shape=(1,)))
            clock.return_value += 4_000_000
            streamer.put(SimpleNamespace(shape=(1,)))  # Last token
            streamer.end()
            clock.return_value += 1_500_000  # Decode and token accounting
            observations.update(visual_tokens=128, generated_token_steps=2)
            return "A"

        self.server._infer_model.side_effect = generate
        result = await self.handle(generation())
        self.assertEqual(result["ttft_ms"], 12.25)
        self.assertEqual(result["total_ms"], 17.75)

        async def prompt_only(image, question, observations, *, streamer):
            streamer.put(SimpleNamespace(shape=(1, 5)))
            streamer.end()
            clock.return_value += 3_000_000
            observations.update(visual_tokens=128, generated_token_steps=0)
            return ""

        self.server._infer_model.side_effect = prompt_only
        result = await self.handle(generation())
        self.assertIsNone(result["ttft_ms"])
        self.assertEqual(result["total_ms"], 3)

    async def test_accepts_other_documented_image_types(self):
        for fmt in ("JPEG", "WEBP"):
            job = generation(image_mime=f"image/{fmt.lower()}", image_b64=data_url_payload(fmt=fmt))
            self.assertEqual((await self.handle(job))["answer"], "A")

    async def test_rejects_bad_inputs_before_inference(self):
        for overrides in [
            {"action": "infer"},
            {"request_id": "not a uuid"},
            {"question": "<image>"},
            {"question": "  "},
            {"question": "x" * 2001},
            {"visual_token_num": 64},
            {"visual_token_num": 128.0},
            {"important_ratio": 0.2},
            {"max_output_tokens": 0},
            {"max_output_tokens": True},
            {"max_output_tokens": 129},
            {"image_mime": "image/jpeg"},
            {"image_mime": "image/gif"},
            {"image_b64": "@@@"},
            {"image_b64": "YWJj"},
            {"image_b64": data_url_payload((4097, 1))},
            {"image_b64": data_url_payload(animated=True)},
            {"image_b64": "A" * (((MAX_IMAGE_BYTES + 2) // 3) * 4)},
        ]:
            with self.subTest(field=next(iter(overrides))):
                self.assertEqual(await self.handle(generation(**overrides)), {"error": "invalid_request"})
        self.assertEqual(await self.handle({}), {"error": "invalid_request"})
        self.server._infer_model.assert_not_called()

    async def test_inference_failures_are_sanitized_and_restore_the_model(self):
        self.server._infer_model.side_effect = RuntimeError("private model details")
        self.assertEqual(await self.handle(generation()), {"error": "model_unavailable"})
        self.assertEqual((self.server.model.visual_token_num, self.server.MAX_NEW_TOKENS), (576, 64))

        async def wrong_count(image, question, observations, *, streamer):
            observations["visual_tokens"] = 576
            return "Wrong budget"

        self.server._infer_model.side_effect = wrong_count
        self.assertEqual(await self.handle(generation()), {"error": "model_unavailable"})
        self.server._infer_model.side_effect = self.infer
        self.assertEqual((await self.handle(generation()))["answer"], "A")

    async def test_overlapping_job_cannot_change_budgets_or_run_inference(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        async def paused(*args, **kwargs):
            entered.set()
            await release.wait()
            return await self.infer(*args, **kwargs)

        self.server._infer_model.side_effect = paused
        first = asyncio.create_task(self.handle(generation()))
        await asyncio.wait_for(entered.wait(), timeout=2)
        try:
            result = await self.handle(generation(visual_token_num=576))
            self.assertEqual(result, {"error": "model_busy"})
        finally:
            release.set()
        self.assertEqual((await first)["visual_token_num"], 128)
        self.server._infer_model.assert_awaited_once()

    def test_unattributed_or_fake_workers_cannot_start(self):
        with self.assertRaises(RuntimeError):
            build_handler(self.server, "unknown")
        self.server._model_loaded = lambda: False
        with self.assertRaises(RuntimeError):
            build_handler(self.server, COMMIT)


if __name__ == "__main__":
    unittest.main()
