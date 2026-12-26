"""Download the open sample from eo-learn and reduce it to four seasonal composites.

The result is already saved in data/, so you only need this to rebuild it (about 40 MB).
"""
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

ROOT = Path(__file__).parent
BASE = "https://raw.githubusercontent.com/sentinel-hub/eo-learn/master/example_data/TestEOPatch/"
FILES = {"bands.npy": "data/BANDS-S2-L1C.npy", "clouds.npy": "mask/CLM.npy",
         "labels.npy": "mask_timeless/LULC.npy", "dates.json": "timestamps.json"}
ALL_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
BANDS = [b for b in ALL_BANDS if b not in ("B01", "B09", "B10")]   # atmospheric bands
SEASONS = {"winter": (12, 1, 2), "spring": (3, 4, 5), "summer": (6, 7, 8), "autumn": (9, 10, 11)}


def composites(bands, clouds, months):
    """Median of the cloud-free observations of each pixel in each season."""
    clear = np.where(clouds, np.nan, bands)      # clouds has one channel and broadcasts
    out = []
    for wanted in SEASONS.values():
        out.append(np.nanmedian(clear[np.isin(months, wanted)], axis=0))
    return np.stack(out).astype("float32")


def main():
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, source in FILES.items():
        if not (raw / name).exists():
            urlretrieve(BASE + source, raw / name)
    months = np.array([int(d[5:7]) for d in json.loads((raw / "dates.json").read_text())])
    bands = np.load(raw / "bands.npy")[..., [ALL_BANDS.index(b) for b in BANDS]]
    clouds = np.load(raw / "clouds.npy").astype(bool)
    image = composites(bands, clouds, months)
    if np.isnan(image).any():
        raise ValueError("Some pixels have no clear observation in a season")
    np.savez_compressed(ROOT / "data" / "seasonal_composites.npz", image=image,
                        labels=np.load(raw / "labels.npy")[..., 0].astype("uint8"))
    print("Saved", image.shape, "(season, row, column, band)")


if __name__ == "__main__":
    main()
