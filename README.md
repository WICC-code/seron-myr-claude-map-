# Seron Myrr — interactive campaign globe

## Astra v24 · Close orbit

Run `python3 -m http.server 8765 --bind 127.0.0.1` from the repository root.
Open [the globe](http://localhost:8765/site/). Home restores the initial viewpoint.
Use Maw or Great Scar to inspect the vortex and rift (`#maw`, `#scar`).
Select Highlands or open `#satellite` for the twin ranges. Names, borders, clouds and relief all start switched on.
Drag to rotate and pinch or scroll to zoom. Tap a settlement to approach it on the sphere.

WebGL 2 uses displaced geometry, moving clouds, water highlights, twin suns and
a flight into the Stone Forest. The software renderer intersects camera rays with
a sphere and uses the same coordinates, textures, labels and OrbitControls.
It uses shaded relief, a stationary sky and orbital views of landmarks.
Append `#software` to test this path. No flat mode or separate city viewer is loaded.
The original Lyse illustration remains in the source repository.

### Build and test

```sh
python3 pipeline/build.py
python3 pipeline/build.py --mode player
python3 tools/check-world.py --git
node tools/check-atlas.mjs
```

The hosted entry point uses `site/globe/`, `site/maps/` and `site/three.js` (a copy of
`out/three_inline.js` written by the build), so the `site/` folder can be served on its
own. GitHub Pages publishes it from `.github/workflows/pages.yml`. Both standalone export modes embed
the same veiled materials. Review visible areas before sharing.

### Geography lock

The reference commit is `b29edb9`. Keep the original masks, climate, borders,
label text and coordinates, river routes and landmark records intact.

### Elevation

Heights are the world generator's own, in kilometres (`gen.compute`), then shaped by a
landscape-evolution pass: rain drains to the existing rivers, lakes and seas and cuts
valleys and spurs into the ranges. Coasts, rivers, borders and climate do not move, and
nothing under the veil is raised. `surface.webp` red holds `255*sqrt(km/6.5)`.

```sh
mkdir -p /tmp/relief
RELIEF_WORK=/tmp/relief python3 pipeline/bake.py   # raw layers only
python3 pipeline/build_relief.py                   # about ten minutes, needs gcc
python3 pipeline/build.py
```

### Surface baking

All runtime WebPs are committed. This is the older v24 bake; running it writes the old relief back.
This step needs Linux with surfaceless Mesa EGL/GLES 3, Pillow with WebP, NumPy and SciPy.
The offline satellite pass projects the highlands study into the central region and
uses terrain-driven textures elsewhere. The game loads only the baked materials.

```sh
python3 pipeline/relief.py
python3 pipeline/bake.py
python3 pipeline/build.py
```

The bake runs `pipeline/surface.glsl.js` offline, integrates slopes into a damped
height field, and shades ridges and valleys. Six startup textures include regional
color, packed elevation/border/water, global color, clouds, polar currents and
a lossless material texture with the rift distance field. The 28 optional
2048-square tiles sample a 12288-square grid. A maximum of four are held
in the active tile cache, with one pending request. A failed tile falls back
to the regional texture. Standalone exports embed all tiles in the HTML.

The tile bake uses latitude, forest cover, elevation, original surface colors,
river proximity and shallow ocean connectivity to estimate suitable sub-biomes.
It does not recompute the source climate. The Scar uses samples from gen.py's
original three polylines, including its deterministic meanders. WebGL redistributes
triangles around the camera, exaggerates summits and depresses the rift and Maw.
The software sphere uses shading for relief and animates the Maw with cached polar
coordinates. Both use the same underlying height and hydrography data.
The historical simulation commands below are separate from the material bake.

## Historical simulation tools

These scripts reproduce earlier world-generation experiments. They overwrite source masks,
climates, borders and labels, so run them only in a disposable checkout. They depend on
committed seed files, including `out/global_F.npy`. Ordinary packaging needs none of these
steps. Dependencies include numpy, scipy, opencv-python, pillow, scikit-image and shapely.

Historical generation order

```
python3 pipeline/tectonics.py              # plates -> out/tect.npz
python3 pipeline/climate.py                # winds, rain, temperature -> out/clim.npz
python3 pipeline/hydro.py                  # main-continent rivers and lakes
python3 pipeline/hydro_south.py            # southern-continent rivers and lakes
RIVER_BAKE=0 python3 pipeline/gen.py region && cp out/region_aux.png out/region_aux_dots.png
RIVER_BAKE=0 python3 pipeline/gen.py south
RIVER_BAKE=1 python3 pipeline/gen.py east
RIVER_BAKE=1 python3 pipeline/gen.py global
python3 pipeline/borders3.py               # dotted kingdom borders
python3 pipeline/sdf.py                    # crisp shore and river fields
python3 pipeline/extras_labels.py && python3 pipeline/kingdom_labels.py && python3 pipeline/meta_extra.py
python3 pipeline/relief.py && python3 pipeline/bake.py && python3 pipeline/build.py
```

`out/three_inline.js` bundles three.js r170 into the page. To regenerate it, run
`npm install three@0.170.0` in `./node`, then `python3 pipeline/inline_three.py`.

## Version history

| Version | Change |
|---|---|
| v1 | First globe from the parchment map |
| v2 | Southern continent: Sarnath, Warum, Subu |
| v3 | Frozen north; Elsvere label |
| v4 | Great Scar moved into the Feywilds |
| v5 | Detailed surface textures |
| v6 | Warum, Mercian and Warumite cities |
| v7 | Dotted organic borders, small kingdoms, Lyse towns |
| v8 | Towns visible again, Warum halved |
| v9 | Close-up detail: tree crowns, crisp shores, winding rivers |
| v10 | Terrain-driven rivers, new hills, ranges and lakes |
| v11 | Southern range and rivers, slot-canyon Scar, 3D World Tree |
| v12 | Hill country, eastern mountain wall and marshes |
| v13 | iPhone fix, Ul'satyr river, twin suns |
| v14 | Seamless map edges; realm 7 joins Mercia |
| v15 | Kingdoms named, label declutter, Skycrown unclaimed |
| v16 | Subu tepui and Stone Forest, Chandrae, city maps |
| v17 | Plate tectonics and climates for the unknown continents |
| v18 | Player-facing cleanup: veil locked, version line and World Tree button removed |
| v19 | Sturdier texture loading with on-screen diagnosis |
| v20 | three.js built into the page so it works with ad blockers |
| v21 | Astra relief, regional materials, river shading, gesture fixes, hosted and offline builds |
| v21.1 | Temporary flat fallback for browsers without WebGL |
| v22 | Globe-only rendering, baked surface materials, displaced relief and software sphere |
| v23 | Satellite terrain, water and Highlands camera preset |
| v24 | Close-orbit tiles, adaptive mountain relief, sub-biomes, rift and animated Maw |
