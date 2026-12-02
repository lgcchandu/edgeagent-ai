FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0

RUN groupadd --gid 10001 sandboxuser \
    && useradd --uid 10001 \
       --gid 10001 \
       --no-create-home \
       --shell /usr/sbin/nologin \
       sandboxuser

WORKDIR /tmp

USER 10001:10001

ENTRYPOINT ["python", "-I", "-B", "-"]
