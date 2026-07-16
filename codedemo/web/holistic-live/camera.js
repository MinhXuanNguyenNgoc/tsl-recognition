async function attachStream(video, stream) {
  video.srcObject = stream;

  await new Promise((resolve, reject) => {
    const onLoadedMetadata = async () => {
      cleanup();
      try {
        await video.play();
        resolve();
      } catch (error) {
        reject(error);
      }
    };

    const onError = () => {
      cleanup();
      reject(new Error("Video element failed to initialize the camera stream."));
    };

    const cleanup = () => {
      video.removeEventListener("loadedmetadata", onLoadedMetadata);
      video.removeEventListener("error", onError);
    };

    video.addEventListener("loadedmetadata", onLoadedMetadata, { once: true });
    video.addEventListener("error", onError, { once: true });
  });
}

export async function startCamera(video, constraints) {
  const attempts = [
    { audio: false, video: constraints },
    {
      audio: false,
      video: {
        width: { ideal: constraints.width },
        height: { ideal: constraints.height },
      },
    },
    { audio: false, video: true },
  ];

  let lastError = null;
  for (const request of attempts) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia(request);
      try {
        await attachStream(video, stream);
        return stream;
      } catch (error) {
        stopCamera(stream);
        throw error;
      }
    } catch (error) {
      lastError = error;
    }
  }

  throw lastError ?? new Error("Could not start camera.");
}

export function stopCamera(stream) {
  if (!stream) {
    return;
  }
  for (const track of stream.getTracks()) {
    track.stop();
  }
}
