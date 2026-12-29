import { describe, expect, it } from 'vitest';
import { formatLink, parseLink } from '../src/link.ts';

describe('links', () => {
  it('stay the same when read and written again', () => {
    for (const text of ['', '64', '64,302h,-7p,40f', '46.71728,8.17546,893,302.5h,-7p,1200d', '-46.7,-8.1,5,0h,-90p,0.012d,50o,xc.t.2', 'x2.13', '10h,3p']) {
      const link = parseLink(text)!;
      expect(formatLink(link, [5, 5, 0])).toBe(text);
    }
  });

  it('are short', () => {
    expect(formatLink({ place: [46.717276794, 8.175461309, 893.07], heading: -57.70312, pitch: -0.01, distance: 1234.5 }, [5, 5, 0])).toBe('46.71728,8.17546,893,302.3h,0p,1235d');
    expect(formatLink({ photo: 3, heading: 359.99, pitch: 0 })).toBe('3,0h,0p');
  });

  it('are refused when they make no sense', () => {
    for (const text of ['photo', '0', '1.5', '1,2', '1,2,3,4', '5q', '1,NaNh', '1,2,3,0d', '1,400f', '1,95p', 'x', '%20']) expect(parseLink(text), text).toBeNull();
  });
});
