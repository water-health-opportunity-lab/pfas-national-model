"""Color grid cells by their predicted probabilities."""

import json
from pathlib import Path

import numpy as np


def color_probability_grid(chunks, manifest_path, output, analyte):
    import matplotlib
    from PIL import Image

    manifest = json.loads(Path(manifest_path).read_text())
    xmin, xmax, ymin, ymax = manifest["extent"]
    dx, dy = manifest["cell_dimensions"][0]
    width, height = round((xmax - xmin) / dx), round((ymax - ymin) / dy)
    colours = matplotlib.colormaps["RdYlGn_r"].copy()
    colours.set_bad("white")
    output = Path(output)
    (output / "grid_manifest.json").write_text(json.dumps(manifest, indent=2))
    palette = ["#%02X%02X%02X" % tuple(colour[:3]) for colour in colours(np.linspace(0, 1, 256), bytes=True)]
    (output / "palette.json").write_text(json.dumps(palette))
    for category in ("medium", "high", "medium_high"):
        values = np.full((height, width), np.nan, dtype="float32")
        for path in sorted(Path(chunks).glob("chunk_*.npz")):
            with np.load(path, allow_pickle=False) as chunk:
                columns = np.floor((chunk["x"] - xmin) / dx).astype(int)
                rows = np.floor((ymax - chunk["y"]) / dy).astype(int)
                if not ((columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)).all():
                    raise ValueError("Grid coordinates fall outside the manifest extent.")
                values[rows, columns] = chunk[f"prob_{category}"]
        display = Image.fromarray(colours(values, bytes=True))
        display = display.resize((2000, round(height * 2000 / width)), Image.Resampling.NEAREST)
        display.save(output / f"{analyte}_{category}.png")
