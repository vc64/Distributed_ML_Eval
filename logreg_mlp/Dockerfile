FROM python:3.14.3-slim

WORKDIR /app

# install cpu-only pytorch
RUN pip install --no-cache-dir \
    torch==2.11.0 \
    --index-url https://download.pytorch.org/whl/cpu

# install other dependencies
COPY requirements.docker.txt ./
RUN pip install --no-cache-dir -r requirements.docker.txt

# copy source code last so code edits don't bust the pip cache
COPY models.py load_data_util.py train_distributed.py ./

ENTRYPOINT ["python", "-u", "train_distributed.py"]