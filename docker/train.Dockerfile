# Training environment of the paper (stage-1 summariser RL with verl). The paper's runs used the image built from
# this recipe without the constraints file; requirements/train-constraints.txt (the image's pip freeze) pins every
# dependency so that a rebuild today resolves to the same versions.
#
#   docker build -f docker/train.Dockerfile -t trusuco-train .
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

COPY requirements/train-constraints.txt /tmp/train-constraints.txt
RUN pip install --no-cache-dir -c /tmp/train-constraints.txt transformers==4.51.1 vllm==0.8.5.post1 && \
    pip install --no-cache-dir -c /tmp/train-constraints.txt flash-attn==2.7.4.post1 --no-build-isolation && \
    pip install --no-cache-dir -c /tmp/train-constraints.txt flashinfer-python==0.2.2 \
        -i https://flashinfer.ai/whl/cu124/torch2.6/

# verl at the commit the paper used; the one local change lets Ray keep its temporary files in /tmp
RUN git clone https://github.com/volcengine/verl.git /verl && \
    cd /verl && \
    git reset --hard 083da9ab130efa2dc284eeb821a3edd6ce570fe3 && \
    sed -i 's/ray\.init(/ray.init(_temp_dir="\/tmp", /' verl/trainer/main_ppo.py && \
    pip install --no-cache-dir -c /tmp/train-constraints.txt -e .
