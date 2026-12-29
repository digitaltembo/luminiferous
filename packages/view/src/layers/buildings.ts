/** Buildings as plain blocks with flat roofs. */
import { BufferAttribute, BufferGeometry, Color, Group, Mesh, MeshBasicMaterial, ShapeUtils, SRGBColorSpace, Vector2, Vector3 } from 'three/webgpu';
import type { TerrainBuilding } from '../terrain/format.ts';
import type { LocalFrame } from '../terrain/geo.ts';

/** Buildings are drawn in blocks of this many metres, so that those out of view can be skipped. */
const BLOCK = 500;
/** Walls reach below the ground, which is lower in places where the terrain is drawn coarsely. */
const BELOW = 4;
const LIGHT = new Vector2(-0.6, 0.8); // from the north-west, like the hills
const WALL = [0.88, 0.85, 0.79], ROOF = [0.84, 0.73, 0.66];
/** Roofs differ this much in brightness, so that houses in a row can be told apart. */
const VARIETY = 0.16;

export function buildingMeshes(buildings: TerrainBuilding[], frame: LocalFrame): Group {
  const group = new Group(), material = new MeshBasicMaterial({ vertexColors: true }), blocks = new Map<string, TerrainBuilding[]>();
  for (const building of buildings) {
    const [lon, lat] = building.rings[0], [x, , z] = frame.toLocal({ lon, lat }, 0), key = `${Math.floor(x / BLOCK)} ${Math.floor(z / BLOCK)}`, block = blocks.get(key);
    if (block) block.push(building); else blocks.set(key, [building]);
  }
  for (const block of blocks.values()) group.add(blockMesh(block, frame, material));
  return group;
}

function blockMesh(buildings: TerrainBuilding[], frame: LocalFrame, material: MeshBasicMaterial): Mesh {
  const positions: number[] = [], colors: number[] = [], index: number[] = [], shade = new Color();
  const [lon, lat] = buildings[0].rings[0], origin = new Vector3(...frame.toLocal({ lon, lat }, buildings[0].ground));
  const add = (x: number, y: number, north: number, tone: number[], light: number) => {
    shade.setRGB(tone[0] * light, tone[1] * light, tone[2] * light, SRGBColorSpace);
    positions.push(x - origin.x, y - origin.y, -north - origin.z);
    colors.push(shade.r, shade.g, shade.b);
    return positions.length / 3 - 1;
  };
  for (const { ground, height, rings } of buildings) {
    let base = 0;
    const brightness = 1 - VARIETY * ((Math.abs(Math.sin(rings[0][0] * 1e6 + rings[0][1] * 3e6)) * 1000) % 1);
    // Seen from above with north up: outlines run anticlockwise and courtyards clockwise, so the outside is always on the right.
    const outlines = rings.map((ring, which) => {
      const points: Vector2[] = [];
      for (let i = 0; i + 1 < ring.length; i += 2) { const [x, y, z] = frame.toLocal({ lon: ring[i], lat: ring[i + 1] }, ground); points.push(new Vector2(x, -z)); base = y; }
      return ShapeUtils.isClockWise(points) === (which === 0) ? points.reverse() : points;
    }).filter((points) => points.length >= 3);
    if (!outlines.length) continue;
    const top = base + height, foot = base - BELOW;
    for (const points of outlines) for (let i = 0; i < points.length; i++) {
      const from = points[i], to = points[(i + 1) % points.length], length = from.distanceTo(to);
      if (length < 0.05) continue;
      const light = 0.8 + 0.17 * (((to.y - from.y) / length) * LIGHT.x - ((to.x - from.x) / length) * LIGHT.y);
      const first = add(from.x, foot, from.y, WALL, light * 0.82);
      add(to.x, foot, to.y, WALL, light * 0.82);
      add(to.x, top, to.y, WALL, light);
      add(from.x, top, from.y, WALL, light);
      index.push(first, first + 1, first + 2, first, first + 2, first + 3);
    }
    const corners = outlines.flat().map((point) => add(point.x, top, point.y, ROOF, brightness));
    for (const triangle of ShapeUtils.triangulateShape(outlines[0], outlines.slice(1))) index.push(...triangle.map((corner) => corners[corner]));
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(positions), 3));
  geometry.setAttribute('color', new BufferAttribute(Float32Array.from(colors), 3));
  geometry.setIndex(index);
  const mesh = new Mesh(geometry, material);
  mesh.position.copy(origin);
  return mesh;
}
