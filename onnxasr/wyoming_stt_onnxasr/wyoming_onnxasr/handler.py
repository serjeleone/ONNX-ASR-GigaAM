"""Wyoming request handler with bounded audio and asynchronous inference."""
import asyncio
import logging
from concurrent.futures import Executor
from time import perf_counter
from typing import Any

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

_LOGGER = logging.getLogger(__name__)
RATE = 16000
MAX_SECONDS = 60
MAX_BYTES = RATE * 2 * MAX_SECONDS


class OnnxAsrEventHandler(AsyncEventHandler):
    """One audio session per client; inference uses a shared worker."""

    def __init__(self, wyoming_info: Info, model: Any, executor: Executor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.info = wyoming_info.event()
        self.model = model
        self.executor = executor
        self._reset()

    def _reset(self):
        self.audio = bytearray()
        self.format = None
        self.converter = AudioChunkConverter(rate=RATE, width=2, channels=1)
        self.input_bytes = 0

    @staticmethod
    def _format(event):
        fmt = (event.rate, event.width, event.channels)
        if not (all(type(v) is int for v in fmt)
                and 8000 <= fmt[0] <= 192000
                and 1 <= fmt[1] <= 4
                and 1 <= fmt[2] <= 2):
            raise ValueError(f"Unsupported PCM format: {fmt}")
        return fmt

    def _recognize(self, audio: bytes):
        start = perf_counter()
        samples = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0
        # The selected GigaAM models use their built-in language behavior.
        text = self.model.recognize(samples, sample_rate=RATE)
        if not isinstance(text, str):
            raise TypeError("ASR model returned a non-string result")
        return text.strip(), perf_counter() - start

    async def _error(self, text: str, code: str):
        self._reset()
        await self.write_event(Error(text=text, code=code).event())
        return False

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info)
            return True

        if Transcribe.is_type(event.type):
            self._reset()
            request = Transcribe.from_event(event)
            _LOGGER.debug("Transcribe requested: language=%r", request.language)
            return True

        if AudioStart.is_type(event.type):
            self._reset()
            try:
                self.format = self._format(AudioStart.from_event(event))
            except (ValueError, KeyError, TypeError) as exc:
                _LOGGER.warning("Invalid audio start: %s", exc)
                return await self._error("Invalid PCM format", "invalid-audio")
            _LOGGER.debug("Audio start: %s", self.format)
            return True

        if AudioChunk.is_type(event.type):
            try:
                chunk = AudioChunk.from_event(event)
                fmt = self._format(chunk)
                if self.format is None:
                    self.format = fmt
                if fmt != self.format:
                    raise ValueError("PCM format changed during utterance")
                frame_bytes = chunk.width * chunk.channels
                if len(chunk.audio) % frame_bytes:
                    raise ValueError("Incomplete PCM frame")
                self.input_bytes += len(chunk.audio)
                if self.input_bytes > MAX_SECONDS * chunk.rate * frame_bytes:
                    raise ValueError(f"Utterance exceeds {MAX_SECONDS} seconds")
                if chunk.audio:
                    converted = self.converter.convert(chunk)
                    if len(self.audio) + len(converted.audio) > MAX_BYTES:
                        raise ValueError(f"Utterance exceeds {MAX_SECONDS} seconds")
                    self.audio.extend(converted.audio)
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                _LOGGER.warning("Invalid audio chunk: %s", exc)
                return await self._error("Invalid or oversized PCM audio", "invalid-audio")
            return True

        if AudioStop.is_type(event.type):
            audio = bytes(self.audio)
            self._reset()
            if not audio:
                _LOGGER.info("Transcription: %r | audio=0.000s", "")
                await self.write_event(Transcript(text="").event())
                return True

            started = perf_counter()
            duration = len(audio) / (RATE * 2)
            try:
                text, inference = await asyncio.get_running_loop().run_in_executor(
                    self.executor, self._recognize, audio
                )
            except Exception:
                _LOGGER.exception("Recognition failed")
                return await self._error("Recognition failed", "asr-error")

            elapsed = perf_counter() - started
            _LOGGER.info(
                "Transcription: %r | audio=%.3fs | inference=%.3fs | total=%.3fs | RTF=%.3f",
                text, duration, inference, elapsed, inference / duration,
            )
            await self.write_event(Transcript(text=text).event())
            return True

        return True

    async def disconnect(self):
        self._reset()
