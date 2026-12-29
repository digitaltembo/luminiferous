import type { CloudData } from '../types.ts';

type Scalar = 'char' | 'uchar' | 'short' | 'ushort' | 'int' | 'uint' | 'float' | 'double';
const ALIASES: Record<string, Scalar> = {
  char: 'char', int8: 'char', uchar: 'uchar', uint8: 'uchar', short: 'short', int16: 'short', ushort: 'ushort', uint16: 'ushort',
  int: 'int', int32: 'int', uint: 'uint', uint32: 'uint', float: 'float', float32: 'float', double: 'double', float64: 'double',
};
const SIZE: Record<Scalar, number> = { char: 1, uchar: 1, short: 2, ushort: 2, int: 4, uint: 4, float: 4, double: 8 };

interface Property { name: string; type: Scalar; list: boolean; countType?: Scalar }
export interface PlyHeader {
  encoding: 'ascii' | 'binary_little_endian' | 'binary_big_endian';
  elements: { name: string; count: number; properties: Property[] }[];
  /** Offset of the first data byte. */
  dataStart: number;
}

export function parsePlyHeader(bytes: Uint8Array): PlyHeader | null {
  if (bytes[0] !== 0x70 || bytes[1] !== 0x6c || bytes[2] !== 0x79) return null; // "ply"
  const text = new TextDecoder('latin1').decode(bytes.subarray(0, 65536));
  const end = /end_header\r?\n/.exec(text);
  if (!end) return null;
  const header: PlyHeader = { encoding: 'ascii', elements: [], dataStart: end.index + end[0].length };
  for (const line of text.slice(0, end.index).split(/\r?\n/)) {
    const words = line.trim().split(/\s+/);
    if (words[0] === 'format') header.encoding = words[1] as PlyHeader['encoding'];
    else if (words[0] === 'element') header.elements.push({ name: words[1], count: Number(words[2]), properties: [] });
    else if (words[0] === 'property') {
      const list = words[1] === 'list', type = ALIASES[words[list ? 3 : 1]];
      if (!type) throw new Error(`Unknown PLY property type in "${line}"`);
      header.elements[header.elements.length - 1].properties.push({ name: words[words.length - 1], type, list, countType: list ? ALIASES[words[2]] : undefined });
    }
  }
  return header;
}

/** Whether a PLY holds Gaussian splats rather than plain points (including the compressed PlayCanvas layout). */
export const isSplatPly = (header: PlyHeader): boolean => header.elements.some(({ properties }) => {
  const names = new Set(properties.map((property) => property.name));
  return names.has('f_dc_0') && names.has('rot_0');
});

/** Read positions, colours and normals from an ASCII or binary PLY. */
export function parsePlyCloud(bytes: Uint8Array, header = parsePlyHeader(bytes)): CloudData {
  if (!header) throw new Error('Not a PLY file.');
  const index = header.elements.findIndex((element) => element.name === 'vertex');
  if (index < 0) throw new Error('PLY file has no vertices.');
  if (header.elements.slice(0, index).some((element) => element.count > 0)) throw new Error('PLY files with data before the vertices are not supported.');
  const { count, properties } = header.elements[index];
  if (properties.some((property) => property.list)) throw new Error('PLY vertices with list properties are not supported.');
  const find = (...names: string[]) => properties.findIndex((property) => names.includes(property.name));
  const xyz = [find('x'), find('y'), find('z')], rgb = [find('red', 'r', 'diffuse_red'), find('green', 'g', 'diffuse_green'), find('blue', 'b', 'diffuse_blue')];
  const normalColumns = [find('nx', 'normal_x'), find('ny', 'normal_y'), find('nz', 'normal_z')], hasNormals = normalColumns.every((column) => column >= 0);
  if (xyz.some((column) => column < 0)) throw new Error('PLY vertices have no x, y, z.');
  const hasColor = rgb.every((column) => column >= 0);
  const colorScale = hasColor ? ({ float: 255, double: 255, ushort: 1 / 257 } as Partial<Record<Scalar, number>>)[properties[rgb[0]].type] ?? 1 : 1;
  const positions = new Float32Array(count * 3), colors = hasColor ? new Uint8Array(count * 3) : undefined, normals = hasNormals ? new Float32Array(count * 3) : undefined;
  const store = (i: number, read: (column: number) => number) => {
    for (let axis = 0; axis < 3; axis++) {
      positions[i * 3 + axis] = read(xyz[axis]);
      if (normals) normals[i * 3 + axis] = read(normalColumns[axis]);
      if (colors) colors[i * 3 + axis] = Math.min(255, Math.max(0, Math.round(read(rgb[axis]) * colorScale)));
    }
  };
  if (header.encoding === 'ascii') {
    const values = new TextDecoder().decode(bytes.subarray(header.dataStart)).trim().split(/\s+/);
    if (values.length < count * properties.length) throw new Error('PLY file is truncated.');
    for (let i = 0; i < count; i++) store(i, (column) => Number(values[i * properties.length + column]));
  } else {
    const little = header.encoding === 'binary_little_endian';
    const offsets: number[] = [];
    let stride = 0;
    for (const { type } of properties) { offsets.push(stride); stride += SIZE[type]; }
    if (bytes.length < header.dataStart + count * stride) throw new Error('PLY file is truncated.');
    const view = new DataView(bytes.buffer, bytes.byteOffset + header.dataStart);
    const readers: Record<Scalar, (at: number) => number> = {
      char: (at) => view.getInt8(at), uchar: (at) => view.getUint8(at), short: (at) => view.getInt16(at, little), ushort: (at) => view.getUint16(at, little),
      int: (at) => view.getInt32(at, little), uint: (at) => view.getUint32(at, little), float: (at) => view.getFloat32(at, little), double: (at) => view.getFloat64(at, little),
    };
    for (let i = 0; i < count; i++) store(i, (column) => readers[properties[column].type](i * stride + offsets[column]));
  }
  return { count, positions, colors, ...(normals && { normals }) };
}
