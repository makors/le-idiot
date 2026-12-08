# Le Idiot API: OpenAI-compatible server (llama.cpp) for the 4-bit GGUF.
FROM curlimages/curl:8.11.1 AS weights
ARG MODEL_URL
RUN test -n "$MODEL_URL" && curl -fL --retry 5 -o /tmp/le-idiot.gguf "$MODEL_URL"

FROM ghcr.io/ggml-org/llama.cpp:server
COPY --from=weights /tmp/le-idiot.gguf /models/le-idiot.gguf
COPY start.sh /start.sh
ENTRYPOINT ["/bin/sh", "/start.sh"]
