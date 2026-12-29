import type { PairMatches } from './types.ts';

export interface TrackSet {
  /** Per track: interleaved (photo, feature). */
  obs: Uint32Array[];
}

/**
 * Join pairwise matches into multi-view tracks. Pairs are merged strongest first and a merge that would
 * put two features of one photo in the same track is refused, so one bad match cannot poison a long track.
 */
export function buildTracks(pairs: PairMatches[], featureCounts: number[]): TrackSet {
  const base = [0];
  for (const count of featureCounts) base.push(base[base.length - 1] + count);
  const total = base[base.length - 1];
  const group = new Int32Array(total).fill(-1);
  const groups: (number[] | null)[] = []; // interleaved (photo, feature)
  const stamp = new Int32Array(featureCounts.length).fill(-1);
  let tick = 0;
  for (const pair of [...pairs].sort((x, y) => y.matches.length - x.matches.length)) {
    for (let i = 0; i < pair.matches.length; i += 2) {
      const featureA = pair.matches[i], featureB = pair.matches[i + 1];
      const nodeA = base[pair.a] + featureA, nodeB = base[pair.b] + featureB;
      const groupA = group[nodeA], groupB = group[nodeB];
      if (groupA >= 0 && groupA === groupB) continue;
      const membersA = groupA >= 0 ? groups[groupA]! : [pair.a, featureA], membersB = groupB >= 0 ? groups[groupB]! : [pair.b, featureB];
      tick++;
      for (let k = 0; k < membersA.length; k += 2) stamp[membersA[k]] = tick;
      let clash = false;
      for (let k = 0; k < membersB.length && !clash; k += 2) clash = stamp[membersB[k]] === tick;
      if (clash) continue;
      const [big, small, bigId, smallId] = membersA.length >= membersB.length ? [membersA, membersB, groupA, groupB] : [membersB, membersA, groupB, groupA];
      let id = bigId;
      if (id < 0) { id = groups.length; groups.push(big); for (let k = 0; k < big.length; k += 2) group[base[big[k]] + big[k + 1]] = id; }
      for (let k = 0; k < small.length; k += 2) { big.push(small[k], small[k + 1]); group[base[small[k]] + small[k + 1]] = id; }
      if (smallId >= 0) groups[smallId] = null;
    }
  }
  return { obs: groups.filter((members): members is number[] => members !== null).map((members) => Uint32Array.from(members)) };
}
