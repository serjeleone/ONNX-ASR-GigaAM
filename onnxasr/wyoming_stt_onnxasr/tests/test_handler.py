"""Protocol regression tests without model weights."""
import asyncio
import logging
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, Mock

from wyoming.asr import Transcript, Transcribe
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.info import Describe, Info

from wyoming_onnxasr.handler import MAX_BYTES, OnnxAsrEventHandler


class HandlerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.executor.shutdown)
        self.model = Mock()
        self.model.recognize.return_value = "Включи свет."
        self.handler = self.make_handler()

    def make_handler(self):
        handler = OnnxAsrEventHandler(Info(), self.model, self.executor,
                                      asyncio.StreamReader(), Mock())
        handler.write_event = AsyncMock()
        return handler

    async def audio(self, handler=None):
        h = handler or self.handler
        await h.handle_event(Transcribe(language="ru").event())
        await h.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
        await h.handle_event(AudioChunk(rate=16000, width=2, channels=1,
                                        audio=b"\x00\x01" * 1600).event())

    async def test_info_and_recognition_at_info_level(self):
        await self.handler.handle_event(Describe().event())
        self.assertEqual(self.handler.write_event.call_args.args[0].type, "info")
        await self.audio()
        with self.assertLogs("wyoming_onnxasr.handler", logging.INFO) as logs:
            self.assertTrue(await self.handler.handle_event(AudioStop().event()))
        self.assertIn("Включи свет.", logs.output[0])
        self.assertIn("RTF=", logs.output[0])
        self.assertEqual(Transcript.from_event(self.handler.write_event.call_args.args[0]).text,
                         "Включи свет.")
        args, kwargs = self.model.recognize.call_args
        self.assertEqual(args[0].shape, (1600,))
        self.assertEqual(kwargs, {"sample_rate": 16000})
        self.assertFalse(self.handler.audio)

    async def test_empty_stop(self):
        self.assertTrue(await self.handler.handle_event(AudioStop().event()))
        self.assertEqual(Transcript.from_event(self.handler.write_event.call_args.args[0]).text, "")
        self.model.recognize.assert_not_called()

    async def test_stereo_resampling_without_start(self):
        chunk = AudioChunk(rate=32000, width=2, channels=2, audio=b"\x01\x00" * 640)
        self.assertTrue(await self.handler.handle_event(chunk.event()))
        await self.handler.handle_event(AudioStop().event())
        self.assertEqual(self.model.recognize.call_args.args[0].shape, (160,))

    async def test_bad_frame_and_format_change(self):
        self.assertFalse(await self.handler.handle_event(
            AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00").event()))
        self.assertEqual(self.handler.write_event.call_args.args[0].type, "error")
        await self.audio()
        self.assertFalse(await self.handler.handle_event(
            AudioChunk(rate=8000, width=2, channels=1, audio=b"\x00\x00").event()))
        self.assertFalse(self.handler.audio)

    async def test_audio_limit(self):
        chunk = AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00" * (MAX_BYTES + 2))
        self.assertFalse(await self.handler.handle_event(chunk.event()))
        self.assertFalse(self.handler.audio)

    async def test_model_failure(self):
        await self.audio()
        self.model.recognize.side_effect = RuntimeError("test")
        self.assertFalse(await self.handler.handle_event(AudioStop().event()))
        self.assertEqual(self.handler.write_event.call_args.args[0].type, "error")
        self.assertFalse(self.handler.audio)

    async def test_inference_does_not_block_loop(self):
        started = threading.Event()
        release = threading.Event()
        def recognize(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise RuntimeError("event loop blocked")
            return "OK"

        self.model.recognize.side_effect = recognize
        await self.audio()
        task = asyncio.create_task(self.handler.handle_event(AudioStop().event()))
        try:
            for _ in range(100):
                if started.is_set():
                    break
                await asyncio.sleep(.01)
            self.assertTrue(started.is_set())
            other = self.make_handler()
            await asyncio.wait_for(other.handle_event(Describe().event()), 1)
            self.assertEqual(other.write_event.call_args.args[0].type, "info")
        finally:
            release.set()
            await task
