"""Wyoming server entry point for GigaAM."""
import argparse
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.metadata import version

import onnx_asr
import onnxruntime
from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer

from . import __version__
from .handler import OnnxAsrEventHandler

_LOGGER = logging.getLogger(__name__)

MODELS = {
    "gigaam-v3-e2e-rnnt": (["ru"], "istupakov/gigaam-v3-onnx"),
    "gigaam-v4-e2e-rnnt": (["ru", "en"], "istupakov/gigaam-v4-onnx"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="GigaAM Wyoming ASR")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--quantization", choices=["int8", "fp32"], default="fp32")
    parser.add_argument("--uri", required=True)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--log-format", default="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser.add_argument("--version", action="version", version=__version__)
    return parser.parse_args()


async def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO, format=args.log_format
    )
    if not args.debug:
        for name in ("httpx", "httpx2", "httpcore", "httpcore2", "huggingface_hub", "urllib3"):
            logging.getLogger(name).setLevel(logging.WARNING)

    languages, repo_id = MODELS[args.model]
    asr_version = version("onnx-asr")
    _LOGGER.info("ONNX ASR (GigaAM) %s | onnx-asr %s | onnxruntime %s | Wyoming %s",
                 __version__, asr_version, onnxruntime.__version__, version("wyoming"))
    _LOGGER.info("Loading model: %s | precision: %s | provider: CPUExecutionProvider",
                 args.model, args.quantization.upper())
    if "CPUExecutionProvider" not in onnxruntime.get_available_providers():
        raise RuntimeError("CPUExecutionProvider is not available")

    model = onnx_asr.load_model(
        args.model,
        quantization="int8" if args.quantization == "int8" else None,
        providers=["CPUExecutionProvider"],
    )
    _LOGGER.info("Model loaded successfully: %s", args.model)
    info = Info(asr=[AsrProgram(
        name="onnx-asr-gigaam",
        description="Local GigaAM speech recognition (ONNX Runtime)",
        attribution=Attribution(name="istupakov", url="https://github.com/istupakov/onnx-asr"),
        installed=True,
        version=asr_version,
        supports_transcript_streaming=False,
        models=[AsrModel(
            name=args.model,
            description=f"{args.model} ({args.quantization.upper()})",
            attribution=Attribution(name="ONNX export", url=f"https://huggingface.co/{repo_id}"),
            installed=True,
            languages=languages,
            version=args.quantization,
        )],
    )])
    server = AsyncServer.from_uri(args.uri)
    # A single dedicated worker guarantees serialized inference, even on cancellation.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="gigaam") as executor:
        _LOGGER.info("Starting Wyoming server: %s", args.uri)
        await server.run(partial(OnnxAsrEventHandler, info, model, executor))


def run():
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        _LOGGER.info("Stopped")


if __name__ == "__main__":
    run()
