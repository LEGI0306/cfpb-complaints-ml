# Fully containerised, reproducible environment for the Streamlit app and the notebook.
#   docker build -t cfpb-relief .
#   docker run -p 8501:8501 cfpb-relief                      # dashboard on http://localhost:8501
#   docker run -p 8888:8888 cfpb-relief jupyter lab --ip=0.0.0.0 --allow-root --no-browser
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1

COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
