# zepp-native — Docker image.
#
# Ships ONLY our own code + a fetcher. No vendor binary is baked in: the Zepp
# .so and the Android bionic runtime are downloaded at container start by
# fetch/fetch_assets.py (legal separation — we distribute a downloader, not the
# copyrighted libraries).
#
# Build:  docker build -t zepp-native services/zepp-native
# Run:    docker run -p 8000:8000 zepp-native
#         (first start fetches assets; mount a volume at /app/assets to cache)

# ---------- stage 1: build the aarch64/bionic harness with the NDK ----------
FROM debian:bookworm-slim AS builder
ARG NDK=android-ndk-r27c
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl unzip file ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /ndk
RUN curl -fsSL "https://dl.google.com/android/repository/${NDK}-linux.zip" -o ndk.zip \
    && unzip -q ndk.zip && rm ndk.zip
COPY harness /src/harness
RUN ANDROID_NDK="/ndk/${NDK}" bash /src/harness/build.sh

# ---------- stage 2: runtime ----------
FROM python:3.11-slim
# qemu-aarch64-static (emulation), 7z + debugfs (bionic extraction), curl
RUN apt-get update && apt-get install -y --no-install-recommends \
      qemu-user-static p7zip-full e2fsprogs curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY bridge   ./bridge
COPY api      ./api
COPY web      ./web
COPY fetch    ./fetch
COPY --from=builder /src/harness/zeppd ./harness/zeppd
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh ./harness/zeppd || true
RUN mkdir -p assets/libs assets/sysroot

# use the system qemu (installed via apt), not a fetched one
ENV ZEPP_QEMU=/usr/bin/qemu-aarch64-static \
    ZEPP_SYSROOT=/app/assets/sysroot \
    ZEPP_LIBDIR=/app/assets/libs \
    ZEPP_HARNESS=/app/harness/zeppd \
    PYTHONPATH=/app

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
