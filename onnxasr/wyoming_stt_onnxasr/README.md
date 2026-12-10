# Wyoming GigaAM

Python 3.11+, Git, CPU. Install with `python -m pip install -r requirements.txt` in a virtual environment.

```sh
python -m wyoming_onnxasr --model gigaam-v4-e2e-rnnt --uri tcp://0.0.0.0:10305
```

The other supported model is gigaam-v3-e2e-rnnt. Add `--quantization int8` or `--debug` as needed.

Based on [mitrokun/wyoming_stt_onnxasr](https://github.com/mitrokun/wyoming_stt_onnxasr).
