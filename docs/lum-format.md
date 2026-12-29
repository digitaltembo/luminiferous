# The `.lum` format, version 1

A photo reconstruction in one file. All numbers are little-endian.

| Bytes | Content |
|---|---|
| 0–3 | `LUMI` |
| 4–7 | Version, uint32 = 1 |
| 8–11 | JSON length in bytes, uint32, a multiple of 4 |
| 12… | JSON, UTF-8, padded with spaces |
| then | Binary data |

```jsonc
{
  "generator": "luminiferous",
  "clouds": [{ "name": "dense", "count": 1000, "position": 0, "color": 1, "normal": 2 }],
  "cameras": [{ "width": 1600, "height": 1067, "f": 1438.5, "cx": 800, "cy": 533.5, "k1": 0, "k2": 0 }],
  "photos": [{
    "name": "0001.jpg", "camera": 0,
    "R": [1, 0, 0, 0, 1, 0, 0, 0, 1], "t": [0, 0, 0],
    "neighbors": [1, 2],
    "image": { "mime": "image/jpeg", "view": 3 }
  }],
  "views": [{ "offset": 0, "length": 12000 }]
}
```

- `position`, `color`, `normal` and `image.view` index `views`, whose offsets count from the start of the binary data and are multiples of 4.
- Positions and normals are 3 × float32 per point; colours 3 × uint8 (sRGB). `normal` and `image` are optional.
- Clouds are listed densest first. World space is Y-up with arbitrary scale.
- `R` (row-major) and `t` map world to camera: `x = R·X + t`, with the camera looking along +Z and +Y down. Then with `x' = x/z`, `y' = y/z`, `r² = x'² + y'²`, a point lands at pixel `f·(1 + k1·r² + k2·r⁴)·x' + cx`, and likewise for y. Pixel centres are at +0.5.
- `cameras` describe the size used for reconstruction. The embedded picture may be larger or smaller, with the same framing.
- `neighbors` lists photos sharing the most points, best first.
