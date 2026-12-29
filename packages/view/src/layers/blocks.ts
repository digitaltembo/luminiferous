import { rng } from '../random.ts';

/** A compact group of points: `order[start]` to `order[end - 1]`, shuffled so that any first part is an even sample of the whole. */
export interface Block { start: number; end: number }

/** Splits a cloud at medians into blocks of at most `maxPoints`. `order` lists the original point indices. */
export function splitIntoBlocks(positions: Float32Array, count: number, maxPoints: number): { order: Uint32Array; blocks: Block[] } {
  const order = Uint32Array.from({ length: count }, (_, i) => i), blocks: Block[] = [], random = rng(1);
  const ranges: Block[] = count ? [{ start: 0, end: count }] : [];
  while (ranges.length) {
    const { start, end } = ranges.pop()!;
    if (end - start <= maxPoints) {
      for (let i = end - 1; i > start; i--) { const j = start + Math.floor(random() * (i - start + 1)), index = order[i]; order[i] = order[j]; order[j] = index; }
      blocks.push({ start, end });
      continue;
    }
    let axis = 0, widest = -1;
    for (let candidate = 0; candidate < 3; candidate++) {
      let low = Infinity, high = -Infinity;
      for (let i = start; i < end; i++) { const value = positions[order[i] * 3 + candidate]; if (value < low) low = value; if (value > high) high = value; }
      if (high - low > widest) { widest = high - low; axis = candidate; }
    }
    const middle = (start + end) >> 1;
    for (let low = start, high = end - 1; low < high;) {
      const pivot = positions[order[(low + high) >> 1] * 3 + axis];
      let i = low, j = high;
      while (i <= j) {
        while (positions[order[i] * 3 + axis] < pivot) i++;
        while (positions[order[j] * 3 + axis] > pivot) j--;
        if (i <= j) { const index = order[i]; order[i++] = order[j]; order[j--] = index; }
      }
      if (middle <= j) high = j; else if (middle >= i) low = i; else break;
    }
    ranges.push({ start, end: middle }, { start: middle, end });
  }
  return { order, blocks };
}
