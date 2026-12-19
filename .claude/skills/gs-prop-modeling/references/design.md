# Recipe fields

Use UTF-8 JSON with name, optional category and integer seed, positive step in meters, materials keyed by name and a nonempty parts list. See ../examples/*.json.

Each part needs a unique string id, material key and shape. Local coordinates use Z up, front toward -Y. Apply optional rotate [X,Y,Z] in degrees around fixed axes in order, then translate by at [x,y,z]. Both default to zero. The full model is recentered on its bounding box bottom center. Part ranges in meta.json are zero-based with exclusive stop.

| shape | local dimensions (meters) |
| --- | --- |
| box | size [width,depth,height], centered |
| cylinder | radius and height, centered on Z axis |
| ellipsoid | radii [rx,ry,rz], centered |
| lathe | profile of [z,radius] pairs traced from bottom to top. Extend ends to radius 0 for caps. Equal heights make flat rims. |
| tube | path of [x,y,z] points and radius. Segments are capped cylinders. Use shallow bends or add spheres at sharp joints. |

Materials take color "#RRGGBB", kind (solid by default, wood, paper, metal or stone), optional positive pitch in meters for pattern scale. Wood accepts staves (integer >=2) for barrel divisions. Patterns are local pigment only. Add lighting separately in the scene.

Use 2–3 samples across narrow details. Override step per part if necessary. Doubling step roughly quarters surface cost. Avoid overlapping coplanar surfaces. Internal faces count toward --max-splats (default 300000). Keep ids and seed stable for reproducible grain.
