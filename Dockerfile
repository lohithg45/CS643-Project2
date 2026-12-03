FROM python:3.14-slim-trixie

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-21-jre-headless bash procps \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir pyspark==4.1.2 numpy==2.5.5

WORKDIR /app
COPY energy.py /app/energy.py
COPY model/ /app/model/

ENV SPARK_LOCAL_IP=127.0.0.1
ENTRYPOINT ["sh", "-c", "exec spark-submit --master 'local[2]' /app/energy.py predict \"$1\" /app/model", "predict"]
