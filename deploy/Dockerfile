FROM python:3.12-slim
RUN apt-get update && apt-get install -y util-linux rsync curl && rm -rf /var/lib/apt/lists/* && pip install uv
WORKDIR /app
COPY . .
RUN uv sync --frozen --extra live
# Credentials via env vars at run time (docker run --env-file ...); never baked in.
CMD ["bash", "deploy/vm_queue.sh"]
# Mount persistent volumes so VM/container loss cannot cause resubmission:
#   docker run --env-file ./env -v $PWD/ledger:/app/data/ledger -v $PWD/runs:/app/runs IMAGE
