# Changelog

## 0.2.1

- Suppress routine HTTP INFO logs from httpx2/httpcore2 outside debug mode; keep warnings and transcripts.
- Migrate the service from legacy services.d to the native s6-overlay v3 longrun layout, preserving configuration and model cache.
- Add a CI container startup and Wyoming protocol smoke test with a mock model (no weight downloads).

## 0.2.0

- GigaAM v3/v4 E2E RNNT, FP32/CPU by default.
- Pin v4-compatible onnx-asr source and Wyoming 1.12.0.
- Dedicated inference worker, PCM conversion, independent audio buffers, 60-second limit.
- INFO transcripts and timing; accurate dependency versions in startup log.
- Protocol regression tests during image build.

## 0.1.99 (upstream)

- Initial release.
