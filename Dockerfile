FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu
COPY . .
# train is expected to have been run; checkpoints live in ml_data/checkpoints
EXPOSE 8021
CMD ["python", "-m", "uvicorn", "vm.service.app:app", "--host", "0.0.0.0", "--port", "8021"]
