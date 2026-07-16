function delay(ms) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

function buildMockText(payload) {
  const frameCount = payload.features.frames;
  const averageConfidence =
    ((payload.quality.leftHandVisibleRatio ?? 0) +
      (payload.quality.rightHandVisibleRatio ?? 0) +
      (payload.quality.faceVisibleRatio ?? 0)) /
    3;

  if (payload.partial) {
    return `Mock partial: ${frameCount} frames observed, confidence ${averageConfidence.toFixed(2)}.`;
  }

  return `Mock final: captured ${payload.segmentId} with ${frameCount} frames.`;
}

function isRetryableStatus(status, config) {
  return (config.retryableStatusCodes ?? []).includes(status);
}

function isAbortTimeout(error) {
  return error?.name === "AbortError" && error !== "cancelled";
}

function createRecognitionError(message, details = {}) {
  const error = new Error(message);
  error.code = details.code ?? "recognition_error";
  error.status = details.status ?? null;
  error.attempts = details.attempts ?? 1;
  error.fallbackUsed = details.fallbackUsed ?? false;
  return error;
}

export function createRecognitionClient(config) {
  const controllers = new Set();

  function buildMockResponse(payload) {
    return {
      alternatives: [],
      confidence: Math.min(
        0.99,
        0.45 +
          (payload.quality.leftHandVisibleRatio ?? 0) * 0.2 +
          (payload.quality.rightHandVisibleRatio ?? 0) * 0.2 +
          (payload.quality.faceVisibleRatio ?? 0) * 0.15
      ),
      gloss_tokens: [],
      partial: payload.partial,
      segment_id: payload.segmentId,
      text: buildMockText(payload),
    };
  }

  async function recognizeWithMock(payload) {
    await delay(config.mockLatencyMs);
    return {
      ...buildMockResponse(payload),
      _clientMeta: {
        attempts: 0,
        fallbackUsed: false,
        source: "mock",
      },
    };
  }

  async function recognizeWithHttp(payload) {
    let lastError = null;

    for (let attempt = 0; attempt <= config.maxRetries; attempt += 1) {
      const controller = new AbortController();
      controllers.add(controller);
      const timeoutId = window.setTimeout(() => {
        controller.abort("timeout");
      }, config.requestTimeoutMs);

      try {
        const response = await fetch(config.endpoint, {
          body: JSON.stringify(payload),
          headers: {
            "Content-Type": "application/json",
          },
          method: "POST",
          signal: controller.signal,
        });

        if (!response.ok) {
          if (attempt < config.maxRetries && isRetryableStatus(response.status, config)) {
            await delay(config.retryDelayMs);
            continue;
          }
          throw createRecognitionError(
            `Recognition request failed with status ${response.status}.`,
            {
              attempts: attempt + 1,
              code: "http_error",
              status: response.status,
            }
          );
        }

        const payloadResponse = await response.json();
        return {
          ...payloadResponse,
          _clientMeta: {
            attempts: attempt + 1,
            fallbackUsed: false,
            source: "http",
          },
        };
      } catch (error) {
        lastError = error;
        if (error === "cancelled" || error === "timeout") {
          throw error;
        }
        if (
          attempt < config.maxRetries &&
          (isAbortTimeout(error) || !error?.status)
        ) {
          await delay(config.retryDelayMs);
          continue;
        }
      } finally {
        window.clearTimeout(timeoutId);
        controllers.delete(controller);
      }
    }

    throw createRecognitionError(
      lastError?.message ?? "Recognition request failed.",
      {
        attempts: config.maxRetries + 1,
        code: lastError?.status ? "http_error" : isAbortTimeout(lastError) ? "timeout" : "network_error",
        status: lastError?.status ?? null,
      }
    );
  }

  async function recognizeWindow(payload) {
    if (config.mode === "disabled") {
      return null;
    }

    if (config.mode === "mock") {
      return recognizeWithMock(payload);
    }

    try {
      return await recognizeWithHttp(payload);
    } catch (error) {
      if (config.mode === "auto" && error !== "cancelled" && error !== "timeout") {
        const mockResponse = await recognizeWithMock(payload);
        mockResponse._clientMeta = {
          attempts: error?.attempts ?? config.maxRetries + 1,
          fallbackUsed: true,
          fallbackReason: error?.code ?? "network_error",
          source: "auto-mock",
        };
        return mockResponse;
      }
      throw error;
    }
  }

  function cancelPendingRequests() {
    for (const controller of controllers) {
      controller.abort("cancelled");
    }
    controllers.clear();
  }

  return {
    cancelPendingRequests,
    recognizeWindow,
  };
}
