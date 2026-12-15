#!/usr/bin/env python
# coding: utf-8
"""Monthly root-mean-square 10 m wind speed, for air-sea gas exchange.

    python wind_speed_rms.py MODEL INTERVAL_START INTERVAL_LENGTH [OUTDIR]

e.g. ``python wind_speed_rms.py CM4Xp125 2010 5``. Same arguments as
`coarsen_sigma2_budgets.py`, and one store per 5-year interval with the same `exp` and
`time` axes as the budget stores, so the two can be used together. The fields
themselves are on the atmospheric 0.5-degree lat-lon grid, not the ocean grid, which is
why they are written to their own directory rather than merged into the budgets.

Each interval reads four ~4.8 GB files from tape (`u_ref` and `v_ref`, control and
forced); pre-stage them with `stage_wind_speed_rms.sh`.
"""
import os
import sys
import numpy as np
from CM4Xutils import (
    __version__, chunk_dataset, finalize_metadata, load_wind_speed_ds
)

version_notes = f"""v{__version__} is the first release of this product: the monthly mean of the squared 10 m wind speed, and its square root, accumulated from the 6-hourly "u_ref" and "v_ref" atmospheric diagnostics."""


def main():
    # model options: ["CM4Xp25", "CM4Xp125"]
    model = sys.argv[1]
    # interval_start options: multiples of 5 between 1750 and 2095
    interval_start = np.int64(sys.argv[2])
    # interval_length options: multiples of 5
    interval_length = np.int64(sys.argv[3])
    outdir = sys.argv[4] if len(sys.argv) > 4 else "../data/gas_exchange_winds"
    os.makedirs(outdir, exist_ok=True)

    for start_year in np.arange(interval_start,
                                interval_start + interval_length, 5):
        year_range = f"{str(start_year).zfill(4)}-{str(start_year+4).zfill(4)}"
        print(f"Processing wind speed for {year_range}", end="\n")

        filename = os.path.join(
            outdir, f"{model}_wind_speed_rms_{year_range}.zarr"
        )
        ds = load_wind_speed_ds(model, interval=str(start_year))
        # One month of the 360 x 576 field is under 1 MB, so a year per chunk keeps
        # the store to a handful of objects without making any read expensive.
        ds = chunk_dataset(ds, {"exp": 1, "time": 12, "lat": -1, "lon": -1})
        ds = finalize_metadata(
            ds,
            model=model,
            product="winds",
            time_range=year_range,
            version_notes=version_notes,
        )
        # Unlike the budgets, this needs no batched write: the whole interval is
        # ~100 MB of output, and the 6-hourly input is reduced a month at a time.
        ds.to_zarr(filename, mode="w")


if __name__ == "__main__":
    main()
