export async function createHolisticLandmarker(config, outputFaceBlendshapes) {
  const visionModule = await import(config.visionBundleUrl);
  const { FilesetResolver, HolisticLandmarker } = visionModule;
  const vision = await FilesetResolver.forVisionTasks(config.wasmRoot);
  return HolisticLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: config.modelAssetPath,
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    outputFaceBlendshapes,
  });
}
