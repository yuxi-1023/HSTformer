"""Prepare the three regional ERA5 benchmarks for HSTformer.

Each input is a full-year hourly NetCDF file with u10 and v10 on the native
0.25-degree grid. Provide the requested region with latitude descending and
longitude ascending. The East China domain is 20–40°N and 110–130°E. The
Northwest Europe domain is 45–65°N and 10°W–10°E.

Usage:
    python prepare_era5.py DATASET SOURCE_NC OUTPUT_DIR

DATASET is east_china_2019, east_china_2020, or northwest_europe_2019.
Each run writes train, validation, and test NPZ files and a preparation report.
Requires NumPy and netCDF4.
"""

import argparse
import calendar
import json
from pathlib import Path

import netCDF4
import numpy as np


DATASETS = ("east_china_2019", "east_china_2020", "northwest_europe_2019")
CHANNELS = ("u10", "v10")
GRID_SHAPE = (27, 27)
INPUT_STEPS = 8
OUTPUT_STEPS = 4
SAMPLE_STRIDE = 3
EAST_CHINA_2019_BOUNDARIES = (
    "2019-09-13T09:00:00",
    "2019-10-19T15:00:00",
    "2019-12-31T21:00:00",  # Exclusive end of the test target period.
)


def read_era5(source, year):
    """Sample the hourly wind field in time and along both spatial axes."""
    with netCDF4.Dataset(source) as dataset:
        time_name = "valid_time" if "valid_time" in dataset.variables else "time"
        time = dataset.variables[time_name]
        dates = netCDF4.num2date(time[:], time.units, calendar=getattr(time, "calendar", "standard"))
        timestamps = np.array(
            [date.strftime("%Y-%m-%dT%H:%M:%S") for date in dates], dtype="datetime64[s]"
        )
        expected_hours = (366 if calendar.isleap(year) else 365) * 24
        first_hour = np.datetime64(f"{year}-01-01T00:00:00")
        expected = first_hour + np.arange(expected_hours) * np.timedelta64(1, "h")
        if not np.array_equal(timestamps, expected):
            raise ValueError(f"{source} must contain all hourly timestamps for {year} in order.")

        latitude = np.asarray(dataset.variables["latitude"][:], dtype=np.float64)[::SAMPLE_STRIDE]
        longitude = np.asarray(dataset.variables["longitude"][:], dtype=np.float64)[::SAMPLE_STRIDE]
        if (len(latitude), len(longitude)) != GRID_SHAPE:
            raise ValueError(f"Spatial sampling must produce a grid of shape {GRID_SHAPE}.")
        if not (np.all(np.diff(latitude) < 0) and np.all(np.diff(longitude) > 0)):
            raise ValueError("Expected descending latitude and ascending longitude coordinates.")

        fields = []
        expected_dimensions = (time.dimensions[0], "latitude", "longitude")
        for channel in CHANNELS:
            variable = dataset.variables[channel]
            if variable.dimensions != expected_dimensions:
                raise ValueError(f"{channel} must have dimensions {expected_dimensions}.")
            values = variable[::SAMPLE_STRIDE, ::SAMPLE_STRIDE, ::SAMPLE_STRIDE]
            if np.ma.getmaskarray(values).any() or not np.isfinite(values).all():
                raise ValueError(f"{channel} contains missing or non-finite values after sampling.")
            fields.append(np.asarray(values, dtype=np.float32))

    sampled_time = timestamps[::SAMPLE_STRIDE]
    wind = np.stack(fields, axis=-1).reshape(len(sampled_time), -1, len(CHANNELS))
    return sampled_time, wind, latitude, longitude


def split_bounds(dataset, timestamps):
    if dataset == "east_china_2019":
        boundaries = np.array(EAST_CHINA_2019_BOUNDARIES, dtype=timestamps.dtype)
        indices = np.searchsorted(timestamps, boundaries)
        if np.any(indices >= len(timestamps)) or not np.array_equal(timestamps[indices], boundaries):
            raise ValueError("The East China 2019 split boundaries are absent from the sampled timeline.")
        return (0, *map(int, indices))

    length = len(timestamps)
    return 0, 7 * length // 10, 8 * length // 10, length


def phase_indices(timestamps):
    """Return hour, daytime indicator, zero-based month, and season index."""
    hours = timestamps.astype("datetime64[h]").astype(np.int64) % 24
    months = timestamps.astype("datetime64[M]").astype(np.int64) % 12
    seasons = ((months + 1) // 3) % 4
    daytimes = (hours >= 6) & (hours < 18)
    return np.column_stack((hours, daytimes, months, seasons))


def prepare(dataset, source, output_dir):
    """Write chronological windows whose targets lie entirely in one split."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    source = Path(source)
    output_dir = Path(output_dir)
    year = int(dataset.rsplit("_", maxsplit=1)[1])
    timestamps, wind, latitude, longitude = read_era5(source, year)
    bounds = split_bounds(dataset, timestamps)
    coordinates = np.stack(np.meshgrid(latitude, longitude, indexing="ij"), axis=-1).reshape(-1, 2)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = {}
    for name, start, end in zip(("train", "val", "test"), bounds, bounds[1:]):
        first_targets = np.arange(max(start, INPUT_STEPS), end - OUTPUT_STEPS + 1)
        inputs = first_targets[:, None] + np.arange(-INPUT_STEPS, 0)
        targets = first_targets[:, None] + np.arange(OUTPUT_STEPS)
        target_times = timestamps[targets]
        path = output_dir / f"era5_wind_{name}.npz"
        np.savez_compressed(
            path,
            X=wind[inputs],
            Y=wind[targets],
            sample_time=timestamps[first_targets],
            input_time=timestamps[inputs],
            target_time=target_times,
            forecast_origin_time=timestamps[first_targets - 1],
            phase_indices=phase_indices(timestamps[first_targets]),
            phase_fields=np.array(["hour", "daynight", "month", "season"]),
            coordinates=coordinates,
            latitude=latitude,
            longitude=longitude,
            grid_shape=np.array(GRID_SHAPE, dtype=np.int64),
            channels=np.array(CHANNELS),
        )
        splits[name] = {
            "samples": len(first_targets),
            "first_target": str(target_times[0, 0]),
            "last_target": str(target_times[-1, -1]),
            "file": path.name,
        }

    report = {
        "dataset": dataset,
        "source": source.name,
        "grid_shape": GRID_SHAPE,
        "sample_interval_hours": SAMPLE_STRIDE,
        "input_steps": INPUT_STEPS,
        "output_steps": OUTPUT_STEPS,
        "horizons_hours": list(range(SAMPLE_STRIDE, SAMPLE_STRIDE * (OUTPUT_STEPS + 1), SAMPLE_STRIDE)),
        "wind_units": "m/s",
        "splits": splits,
    }
    report_path = output_dir / "preparation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare a regional ERA5 benchmark for HSTformer.")
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("source", type=Path, help="Full-year hourly ERA5 NetCDF file")
    parser.add_argument("output_dir", type=Path, help="Directory for the three NPZ splits and report")
    args = parser.parse_args()
    result = prepare(args.dataset, args.source, args.output_dir)
    for split, details in result["splits"].items():
        print(f"{split}: {details['samples']} windows")
