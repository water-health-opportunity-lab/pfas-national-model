"""Read the revised 1 km GeoPackage in batches for model prediction."""

import argparse
import json
from pathlib import Path
import sqlite3
import struct

import numpy as np

HERE = Path(__file__).resolve().parent


def prepare_grid(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    reference = json.loads((HERE / "surface_config/grid_manifest.json").read_text())
    numeric, categorical = reference["numeric"], reference["categorical"]
    before = source.stat()
    with sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True) as database:
        fields = {row[1] for row in database.execute("PRAGMA table_info(conus_predictors)")}
        required = {"fid", "cell_id", "geom", *numeric, *categorical}
        if not required <= fields:
            raise ValueError(f"Missing grid fields: {sorted(required - fields)}")
        crs = database.execute("SELECT srs_id FROM gpkg_geometry_columns WHERE table_name='conus_predictors'").fetchone()
        if crs != (5070,):
            raise ValueError("The supplied national grid must use EPSG:5070.")
        columns = ",".join('"' + name.replace('"', '""') + '"' for name in numeric + categorical)
        cursor = database.execute(f"SELECT fid,cell_id,geom,{columns} FROM conus_predictors ORDER BY fid")
        output.mkdir(parents=True)
        count, index = 0, 0
        extent = np.array([np.inf, -np.inf, np.inf, -np.inf])
        while rows := cursor.fetchmany(100000):
            envelopes = []
            for row in rows:
                geometry = row[2]
                # The GeoPackage header stores the cell's bounding rectangle.
                if geometry[:2] != b"GP" or ((geometry[3] >> 1) & 7) not in (1, 2, 3, 4):
                    raise ValueError("Expected a GeoPackage cell geometry with an XY envelope.")
                envelopes.append(struct.unpack(("<" if geometry[3] & 1 else ">") + "dddd", geometry[8:40]))
            bounds = np.asarray(envelopes)
            if not np.allclose(bounds[:, 1] - bounds[:, 0], 1000, rtol=0, atol=1e-6) or not np.allclose(bounds[:, 3] - bounds[:, 2], 1000, rtol=0, atol=1e-6):
                raise ValueError("Expected 1 km square grid cells.")
            extent = np.array([min(extent[0], bounds[:, 0].min()), max(extent[1], bounds[:, 1].max()),
                               min(extent[2], bounds[:, 2].min()), max(extent[3], bounds[:, 3].max())])
            np.savez_compressed(
                output / f"chunk_{index:03d}.npz",
                fid=np.array([row[0] for row in rows], dtype=np.int64),
                cell_id=np.array([row[1] for row in rows]),
                x=bounds[:, :2].mean(axis=1), y=bounds[:, 2:4].mean(axis=1),
                numeric=np.array([row[3:3 + len(numeric)] for row in rows], dtype=float),
                categorical=np.array([[str(value) if value is not None else "__MISSING__"
                                       for value in row[3 + len(numeric):]] for row in rows]),
            )
            count += len(rows)
            index += 1
        expected = database.execute("SELECT COUNT(*) FROM conus_predictors").fetchone()[0]
    after = source.stat()
    if not count or count != expected or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Grid transfer is incomplete or the source changed during reading.")
    manifest = dict(n_cells=count, numeric=numeric, categorical=categorical,
                    crs="EPSG:5070", extent=extent.tolist(), cell_dimensions=[[1000, 1000]],
                    source_geopackage=source.name)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {count:,} cells in {index} chunks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="11.06.2026_conus_map_predictors_well_depth_updated.gpkg")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare_grid(args.data, args.output)
