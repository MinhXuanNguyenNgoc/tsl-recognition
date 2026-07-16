export function createTranscriptStore() {
  let partial = {
    alternatives: [],
    confidence: null,
    decoderMode: "",
    draftText: "",
    glossText: "",
    reviewState: "empty",
    text: "",
  };
  let committed = [];

  function setPartial(value) {
    if (!value) {
      partial = {
        alternatives: [],
        confidence: null,
        decoderMode: "",
        draftText: "",
        glossText: "",
        reviewState: "empty",
        text: "",
      };
      return;
    }

    if (typeof value === "string") {
      partial = {
        alternatives: [],
        confidence: null,
        decoderMode: "client-placeholder",
        draftText: "",
        glossText: "",
        reviewState: "info",
        text: value,
      };
      return;
    }

    partial = {
      alternatives: value.alternatives ?? [],
      confidence: value.confidence ?? null,
      decoderMode: value.decoderMode ?? "",
      draftText: value.draftText ?? "",
      glossText: value.glossText ?? "",
      reviewState: value.reviewState ?? "info",
      text: value.text ?? "",
    };
  }

  function commit(entry) {
    if (!entry) {
      return;
    }
    committed = [
      ...committed,
      {
        alternatives: entry.alternatives ?? [],
        confidence: entry.confidence ?? null,
        decoderMode: entry.decoderMode ?? "",
        draftText: entry.draftText ?? "",
        glossText: entry.glossText ?? "",
        id: entry.id ?? `entry-${Date.now()}-${committed.length + 1}`,
        reviewState: entry.reviewState ?? "info",
        text: entry.text ?? "",
      },
    ];
    setPartial("");
  }

  function updateEntry(entryId, patch) {
    if (!entryId || !patch) {
      return;
    }
    committed = committed.map((entry) =>
      entry.id === entryId
        ? {
            ...entry,
            ...patch,
            alternatives: patch.alternatives ?? entry.alternatives ?? [],
          }
        : entry
    );
  }

  function removeEntry(entryId) {
    if (!entryId) {
      return;
    }
    committed = committed.filter((entry) => entry.id !== entryId);
  }

  function reset() {
    setPartial("");
    committed = [];
  }

  function getSnapshot() {
    return {
      committed,
      partial,
    };
  }

  return {
    commit,
    getSnapshot,
    removeEntry,
    reset,
    setPartial,
    updateEntry,
  };
}
