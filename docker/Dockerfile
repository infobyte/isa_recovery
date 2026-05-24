# Force x86_64 — Ghidra only ships linux_x86_64 SLEIGH binary
FROM --platform=linux/amd64 debian:bookworm-slim AS ghidra-download

ARG GHIDRA_VERSION=12.0.3
ARG GHIDRA_DATE=20260210

RUN apt-get update && apt-get install -y --no-install-recommends \
        wget unzip ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q -O /tmp/ghidra.zip \
        "https://github.com/NationalSecurityAgency/ghidra/releases/download/Ghidra_${GHIDRA_VERSION}_build/ghidra_${GHIDRA_VERSION}_PUBLIC_${GHIDRA_DATE}.zip" \
    && unzip -q /tmp/ghidra.zip -d /opt \
    && mv /opt/ghidra_${GHIDRA_VERSION}_PUBLIC /opt/ghidra \
    && rm /tmp/ghidra.zip

RUN test -d /opt/ghidra/Ghidra || (echo "Ghidra download/extract failed" && exit 1)


# ── Stage 2: Runtime ──
FROM --platform=linux/amd64 python:3.11-slim-bookworm

# System dependencies: JDK 21+ for Ghidra 12.x (bookworm only has JDK 17)
RUN apt-get update && apt-get install -y --no-install-recommends \
        wget ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && wget -q -O /tmp/temurin.tar.gz \
        "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.6%2B7/OpenJDK21U-jdk_x64_linux_hotspot_21.0.6_7.tar.gz" \
    && mkdir -p /opt/jdk \
    && tar xzf /tmp/temurin.tar.gz -C /opt/jdk --strip-components=1 \
    && rm /tmp/temurin.tar.gz

# Copy Ghidra from download stage
COPY --from=ghidra-download /opt/ghidra /opt/ghidra

ENV GHIDRA_INSTALL_DIR=/opt/ghidra
ENV JAVA_HOME=/opt/jdk
ENV PATH="/opt/jdk/bin:${PATH}"

# Link SLEIGH compiler
RUN chmod +x /opt/ghidra/Ghidra/Features/Decompiler/os/linux_x86_64/sleigh \
    && ln -s /opt/ghidra/Ghidra/Features/Decompiler/os/linux_x86_64/sleigh /usr/local/bin/sleigh

# Create data directories
RUN mkdir -p /data/input /data/output /data/checkpoints

WORKDIR /app

# Copy full project and install
COPY . .
RUN pip install --no-cache-dir -e ".[all]"

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import agents; import isatools; print('ok')" || exit 1

# Entrypoint
RUN chmod +x docker/entrypoint.sh
ENTRYPOINT ["/app/docker/entrypoint.sh"]
