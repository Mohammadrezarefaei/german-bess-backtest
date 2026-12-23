FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONPATH=/app/src

# Default: run the test suite. Override to reproduce results:
#   docker run bess-backtest python scripts/run_backtest.py
CMD ["python", "-m", "pytest", "-q"]
