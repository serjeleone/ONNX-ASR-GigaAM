FROM ghcr.io/home-assistant/amd64-base-debian:bookworm

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git python3 python3-pip jq ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY wyoming_stt_onnxasr/requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt && pip3 check

COPY wyoming_stt_onnxasr /app
RUN python3 -m unittest discover -s /app/tests -p test_handler.py -v

COPY rootfs /
RUN chmod +x /etc/s6-overlay/s6-rc.d/onnxasr/run
