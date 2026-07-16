export function createRingBuffer(capacity) {
  const items = new Array(capacity);
  let nextIndex = 0;
  let length = 0;

  function push(item) {
    items[nextIndex] = item;
    nextIndex = (nextIndex + 1) % capacity;
    length = Math.min(length + 1, capacity);
  }

  function size() {
    return length;
  }

  function getCapacity() {
    return capacity;
  }

  function clear() {
    items.fill(undefined);
    nextIndex = 0;
    length = 0;
  }

  function toArray() {
    if (!length) {
      return [];
    }
    const start = (nextIndex - length + capacity) % capacity;
    const result = [];
    for (let i = 0; i < length; i += 1) {
      result.push(items[(start + i) % capacity]);
    }
    return result;
  }

  function sliceLast(count) {
    const all = toArray();
    if (count >= all.length) {
      return all;
    }
    return all.slice(all.length - count);
  }

  return {
    clear,
    getCapacity,
    push,
    size,
    sliceLast,
    toArray,
  };
}
