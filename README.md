# Seron Myrr — interactive campaign globe

A 3D, spinnable globe of the world of Seron Myrr, built from the original parchment map of the
known lands. The finished page is a single self-contained HTML file with no outside dependencies.

- **Live page:** https://claude.ai/artifact/91R2BoMqHxvkyRvFVfqR9Z
- **GitHub Pages:** https://wicc-code.github.io/seron-myr-claude-map-/ (published from `site/` on every push to `main`)
- **Deployable file:** `site/index.html` (open it in a browser, or host it anywhere)

![Title card](assets/seron-myrr-title-card.jpg)

## What the globe does

- Spin and zoom the globe, or **Unfold map** to flatten it into a regional map.
- Toggles: Names, Borders, Clouds, Spin, Detail. **Veil** is locked on, so the unexplored world stays hidden.
- Labels declutter by zoom level and priority. Realms show from orbit, kingdoms at regional zoom,
  then cities, then towns. Names fade out in deep space, where the twin suns appear.
- Cities marked ❖ open their city map in a zoomable viewer. Only Lyse has one so far.
- Tap **The Stone Forest** in Subu to fly down among its 3D pillars.

## Repository layout

| Path | Contents |
|---|---|
| `site/index.html` | Built page, ready to share or host |
| `site/index.src.html` | Page source, readable and commented |
| `site/maps/` | City maps embedded in the page (Lyse) |
| `pipeline/` | Python scripts that generate the terrain, rivers, climate, borders and labels, and build the page |
| `src/` | Source data: the original map (`map.jpg`) and the masks traced from it (land, lakes, rivers, borders, realms) |
| `out/` | Generated data and textures the build reads (climate, tectonics, labels, world textures) |
| `assets/` | Title card, climate reference sheet, numbered kingdom map, the Aurevaux city map |
| `tools/` | Test helpers: headless screenshots and low-res test renders |

## Rebuilding

Run every command from the repository root. Requirements: Python 3 with `numpy`, `scipy`,
`opencv-python`, `pillow`, `scikit-image` and `shapely`, plus `playwright` for `tools/shot.py`.

Rebuild only the page, from the committed textures and data:

```
python3 pipeline/build.py site/index.src.html ""
```

Full regeneration, in dependency order (later steps read earlier outputs):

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
python3 pipeline/build.py site/index.src.html ""
```

`out/three_inline.js` bundles three.js r170 into the page. To regenerate it, run
`npm install three@0.170.0` in `./node`, then `python3 pipeline/inline_three.py`.

### Where to change things

- **Place names and positions:** `pipeline/extras_labels.py`, in map-pixel coordinates of `src/map.jpg`.
- **Kingdom names and styles:** `pipeline/kingdoms.json`. Numbers match `assets/seron-myrr-kingdoms-numbered.jpg`.
- **Extra ranges and hills:** `pipeline/topo_ranges.json`.
- **Southern continent shape and biomes:** `pipeline/south.py`.
- **City maps:** add the image to `site/maps/` and its entry to `citymaps` in `pipeline/meta_extra.py`.

## Constraints to respect

- **Size.** claude.ai artifacts cap a page at 16 MiB, and the page is about 14.7 MB now. More city maps
  need to load as separate files, or the page needs hosting elsewhere (for example GitHub Pages, which has no such cap).
- **iPhone texture limit.** The globe shader may use at most 16 textures, and it uses 15. Adding a 17th makes the
  globe render blank on iOS (that happened in v12).
- **Hidden world.** The veil hides the unexplored continents only visually; they're still in the page file.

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
| v20 | three.js built into the page so it works with ad blockers (this commit) |
