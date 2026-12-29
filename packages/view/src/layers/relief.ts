/** The look of terrain without aerial pictures: tinted by height, lit from the north-west, with contour lines and blue water. */
import { MeshBasicNodeMaterial } from 'three/webgpu';
import { abs, attribute, clamp, color, dot, float, fract, fwidth, max, mix, normalize, smoothstep, vec3 } from 'three/tsl';

/** Metres between contour lines, and the strength of each kind. The closer ones appear as there is room for them. */
const CONTOURS: [interval: number, strength: number][] = [[20, 0.13], [100, 0.22], [500, 0.2]];
const VALLEY = 0x8fae78, SLOPE = 0xb9bd8c, HIGH = 0xc4b699, SUMMIT = 0xeeeeec, ROCK = 0x9c968e, WATER = 0x5f9fd0;

/** `lowest` and `highest` are the heights between which the tints are spread. */
export function reliefMaterial(lowest: number, highest: number): MeshBasicNodeMaterial {
  const relief = attribute<'vec4'>('relief', 'vec4'), altitude = relief.x, slope = relief.yz;
  // East, up, south. The slopes are how fast the ground rises towards the east and south.
  const normal = normalize(vec3(slope.x.negate(), 1, slope.y.negate()));
  const level = clamp(altitude.sub(lowest).div(Math.max(200, highest - lowest)), 0, 1);
  const tint = mix(mix(mix(color(VALLEY), color(SLOPE), smoothstep(0.02, 0.3, level)), color(HIGH), smoothstep(0.3, 0.52, level)), color(SUMMIT), smoothstep(0.55, 0.8, level));
  const ground = mix(tint, color(ROCK), float(1).sub(smoothstep(0.55, 0.82, normal.y)).mul(0.75));
  const light = clamp(dot(normal, normalize(vec3(-0.6, 0.75, -0.6))), 0, 1).mul(0.95).add(0.3);
  let shaded = ground.mul(light);
  for (const [interval, strength] of CONTOURS) {
    const lines = altitude.div(interval), width = max(fwidth(lines), 1e-5), distance = abs(fract(lines.sub(0.5)).sub(0.5)).div(width);
    const line = float(1).sub(smoothstep(0.5, 1.4, distance)).mul(float(1).sub(smoothstep(0.08, 0.2, width)));
    shaded = shaded.mul(float(1).sub(line.mul(strength)));
  }
  const material = new MeshBasicNodeMaterial();
  material.colorNode = mix(shaded, color(WATER), smoothstep(0.35, 0.65, relief.w));
  return material;
}
