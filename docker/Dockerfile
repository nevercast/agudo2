# syntax=docker/dockerfile:1.7
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    OMP_WAIT_POLICY=PASSIVE \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
        git \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal

WORKDIR /workspace/agudo2

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir "nanobind>=2.2" "pyyaml>=6.0" "pytest>=8.0" "ruff>=0.6"

COPY assets/ assets/
COPY sim_core/ sim_core/
COPY scripts/ scripts/
COPY rl/ rl/
COPY configs/ configs/
COPY tests/ tests/
COPY third_party_bots/ third_party_bots/

RUN python scripts/build_sim_core.py --backend all --run-tests \
    && pytest -v

CMD ["python", "scripts/bench_day1.py", "--config", "configs/day1_bench.yaml"]
