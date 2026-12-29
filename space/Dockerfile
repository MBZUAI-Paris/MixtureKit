# The routing visualizer of MixtureKit as a Hugging Face Space (Docker SDK).
# The model is set by the MIXTUREKIT_MODEL variable of the Space.
# Override TORCH_INDEX_URL (e.g. https://download.pytorch.org/whl/cu124) for GPU Spaces.
FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

RUN if [ -n "$TORCH_INDEX_URL" ]; then \
        pip install --no-cache-dir --user torch --index-url "$TORCH_INDEX_URL"; \
    else \
        pip install --no-cache-dir --user torch; \
    fi
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user app.py .

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true", "--server.enableCORS", "false", "--server.enableXsrfProtection", "false", "--browser.gatherUsageStats", "false"]
