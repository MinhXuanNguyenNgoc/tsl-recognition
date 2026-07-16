export function createUiState(initialState) {
  let current = { ...initialState };

  function update(patch) {
    current = {
      ...current,
      ...patch,
    };
    return current;
  }

  function reset() {
    current = { ...initialState };
    return current;
  }

  function snapshot() {
    return current;
  }

  return {
    reset,
    snapshot,
    update,
  };
}
