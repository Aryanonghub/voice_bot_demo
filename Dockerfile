# Hosts the live web call. Pass keys and DEMO_CODE as the host's secrets, never in the image.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libportaudio2 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/app/.hf HOST=0.0.0.0 PORT=8765 MAX_CALLS=2 MAX_CALL_S=300 MAX_CALLS_PER_DAY=30 SAVE_CALLS=0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY calling-runtime calling-runtime
COPY config config
# Smart Turn model (8 MB), so the first call doesn't wait for it
RUN python -c "import sys; sys.path.insert(0,'calling-runtime'); from runtime.turns.smart_turn import SmartTurn; s=SmartTurn({}); assert s.available, s.error"
EXPOSE 8765
CMD ["python", "calling-runtime/agent_runtime.py", "web"]
