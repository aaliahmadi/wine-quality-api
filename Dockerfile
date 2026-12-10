# Runner
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements into container
COPY requirements.txt .
#RUN pip install --no-cache-dir -r requirements.txt

# To have more time for installing
RUN pip install --no-cache-dir --timeout 600 --retries 10 -r requirements.txt

# Copy application code into container 
COPY . .

EXPOSE 9091

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "9091"]


