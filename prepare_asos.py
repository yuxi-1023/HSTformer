"""Prepare the 2021–2025 Great Plains ASOS benchmark for HSTformer.

Usage with existing IEM CSV exports:
    python prepare_asos.py RAW_DIR OUTPUT_DIR

To fetch missing CSVs using the original IEM export settings, add --download.
The IEM ASOS archive links to both the one-minute data and routine METAR reports:
    https://mesonet.agron.iastate.edu/ASOS/
The script uses hourly extracts of the one-minute data and routine reports.

The output contains train, validation and test NPZ files, normalization
statistics and a preparation report. Requires Python 3.9+ and NumPy.
"""

import argparse
import csv
import io
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np


IEM = "https://mesonet.agron.iastate.edu/"
YEARS = range(2021, 2026)
SPLITS = {"train": (2021, 2024), "val": (2024, 2025), "test": (2025, 2026)}
HISTORY = 8
HORIZONS = (3, 6, 9, 12)
STEP = timedelta(hours=3)
MAX_REPORT_AGE = 20
MISSING_AGE = 255
MIN_TRAINING_COVERAGE = 0.90

# Candidate station IDs and coordinates from the IEM inventory used in the
# study. The training-year coverage rule selects the 39 evaluated stations.
STATIONS = (
    ("AAO", 37.75, -97.22),
    ("AIA", 42.0572, -102.8),
    ("AMA", 35.2194, -101.7059),
    ("BBW", 41.4366, -99.6385),
    ("BGD", 35.7009, -101.3937),
    ("BVO", 36.7625, -96.0112),
    ("CNK", 39.55, -97.65),
    ("CSM", 35.3398, -99.2005),
    ("DDC", 37.7631, -99.9654),
    ("DHT", 36.0226, -102.5473),
    ("EMP", 38.3306, -96.1897),
    ("GAG", 36.2955, -99.7764),
    ("GCK", 37.9275, -100.7244),
    ("GLD", 39.3672, -101.6933),
    ("GOK", 35.8498, -97.4156),
    ("GRI", 40.9675, -98.3096),
    ("GUY", 36.6817, -101.5053),
    ("HLC", 39.3756, -99.8297),
    ("HSI", 40.6052, -98.4279),
    ("HUT", 38.0655, -97.8606),
    ("ICT", 37.65, -97.43),
    ("IML", 40.5103, -101.6202),
    ("ITR", 39.2425, -102.2854),
    ("LAA", 38.07, -102.6881),
    ("LBF", 41.1219, -100.669),
    ("LNK", 40.8312, -96.7633),
    ("MCK", 40.2063, -100.5921),
    ("MHK", 39.1353, -96.6778),
    ("ODX", 41.6236, -98.9517),
    ("OFK", 41.9855, -97.4351),
    ("OKC", 35.3889, -97.6006),
    ("P28", 37.2839, -98.5528),
    ("PNC", 36.73, -97.1),
    ("PWA", 35.5342, -97.6471),
    ("RSL", 38.8721, -98.8118),
    ("SLN", 38.791, -97.6522),
    ("SNY", 41.1014, -102.9847),
    ("SPD", 37.2833, -102.6139),
    ("SWO", 36.1612, -97.0857),
    ("TQE", 41.7635, -96.1779),
    ("WLD", 37.1681, -97.0369),
)


def requests_for(routine):
    ids = [station[0] for station in STATIONS]
    group_size = 14 if routine else 9
    for year in YEARS:
        for index, offset in enumerate(range(0, len(ids), group_size), 1):
            stations = ids[offset:offset + group_size]
            if routine:
                params = [("station", station) for station in stations]
                params += [("data", "drct"), ("data", "sknt")]
                # Include the previous evening for fallback near midnight.
                params.extend(dict(year1=year - 1, month1=12, day1=31, year2=year + 1,
                                   month2=1, day2=1, tz="Etc/UTC", format="onlycomma",
                                   missing="M", trace="T", direct="no", report_type=3).items())
                yield f"routine_{year}_group{index}.csv", year, IEM + "cgi-bin/request/asos.py?" + urlencode(params)
            else:
                params = dict(station=",".join(stations), vars="drct,sknt", sample="1hour", tz="UTC",
                              sts=f"{year}-01-01T00:00Z", ets=f"{year + 1}-01-01T00:00Z", what="download")
                yield f"{year}_group{index}.csv", year, IEM + "cgi-bin/request/asos1min.py?" + urlencode(params)


def check_columns(reader, time_column, path):
    expected = {"station", time_column, "sknt", "drct"}
    if not expected.issubset(reader.fieldnames or ()):
        raise ValueError(f"{path}: missing IEM wind columns {sorted(expected)}")


def fetch_missing(path, url, time_column):
    if path.is_file():
        return
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "HSTformer ASOS benchmark preprocessing"})
            with urlopen(request, timeout=90) as response:
                data = response.read()
            reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
            check_columns(reader, time_column, path)
            if next(reader, None) is None:
                raise ValueError(f"{path}: the IEM export contains no records")
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(data)
            temporary.replace(path)
            print(f"Downloaded {path.name}", flush=True)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def read_wind(raw_dir, station_index, time_year, routine, download):
    shape = (len(time_year), len(station_index))
    speed = np.full(shape, np.nan, dtype=np.float32)
    direction = np.full_like(speed, np.nan)
    age = np.full(shape, MISSING_AGE, dtype=np.uint8)
    conflicted = np.zeros(shape, dtype=bool)
    start = datetime(YEARS.start, 1, 1)
    time_column = "valid" if routine else "valid(UTC)"
    for filename, year, url in requests_for(routine):
        path = raw_dir / filename
        if download:
            fetch_missing(path, url, time_column)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run with --download to fetch the IEM exports.")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            check_columns(rows, time_column, path)
            for row in rows:
                timestamp = datetime.fromisoformat(row[time_column])
                index, remainder = divmod(timestamp - start, STEP)
                minutes = 0
                if remainder and routine:
                    index += 1
                    minutes = (STEP - remainder).total_seconds() / 60
                if (not 0 <= index < len(time_year) or time_year[index] != year
                        or timestamp.second or (remainder and not routine) or minutes > MAX_REPORT_AGE):
                    continue
                station = station_index[row["station"]]
                try:
                    knots = float(row["sknt"])
                except (ValueError, TypeError):
                    continue
                try:
                    angle = float(row["drct"])
                except (ValueError, TypeError):
                    angle = np.nan
                if knots == 0:
                    angle = 0.0
                if not (0 <= knots < 195 and 0 <= angle <= 360):
                    continue
                value = np.float32(knots * 1852 / 3600)
                angle = np.float32(angle % 360)
                if age[index, station] < minutes:
                    continue
                if age[index, station] == minutes:
                    conflicted[index, station] |= speed[index, station] != value or direction[index, station] != angle
                    continue
                speed[index, station] = value
                direction[index, station] = angle
                age[index, station] = int(minutes)
                conflicted[index, station] = False
    speed[conflicted] = np.nan
    direction[conflicted] = np.nan
    age[conflicted] = MISSING_AGE
    radians = np.deg2rad(direction)
    uv = np.stack([-speed * np.sin(radians), -speed * np.cos(radians)], axis=-1)
    return uv, age


def fill_inputs(uv, observed, training_mean):
    filled = np.empty_like(uv)
    codes = np.empty(observed.shape, dtype=np.uint8)
    last = training_mean.copy()
    age = np.full(observed.shape[1], 3, dtype=np.int64)
    for index, valid in enumerate(observed):
        age += 1
        age[valid] = 0
        last[valid] = uv[index, valid]
        use_last = (~valid) & (age <= 2)
        filled[index] = training_mean
        filled[index, valid | use_last] = last[valid | use_last]
        codes[index] = np.where(valid, 0, np.where(use_last, 1, 2))
    return filled, codes


def write_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def prepare(raw_dir, output_dir, download):
    if download:
        raw_dir.mkdir(parents=True, exist_ok=True)
    times = np.arange(np.datetime64("2021-01-01", "h"), np.datetime64("2026-01-01", "h"), np.timedelta64(3, "h"))
    years = times.astype("datetime64[Y]").astype(int) + 1970
    ids = np.array([station[0] for station in STATIONS])
    coordinates = np.array([station[1:] for station in STATIONS], dtype=np.float64)
    station_index = {station: index for index, station in enumerate(ids)}

    uv, exact_age = read_wind(raw_dir, station_index, years, routine=False, download=download)
    routine_uv, routine_age = read_wind(raw_dir, station_index, years, routine=True, download=download)
    use_routine = (exact_age == MISSING_AGE) & (routine_age <= MAX_REPORT_AGE)
    uv[use_routine] = routine_uv[use_routine]
    sample_age = np.where(use_routine, routine_age, exact_age)
    observed = np.isfinite(uv).all(axis=-1)

    annual_coverage = np.stack([observed[years == year].mean(axis=0) for year in range(2021, 2024)])
    keep = (annual_coverage >= MIN_TRAINING_COVERAGE).all(axis=0)
    if keep.sum() < 2:
        raise ValueError("Fewer than two stations meet the training-year coverage threshold.")
    ids, coordinates = ids[keep], coordinates[keep]
    uv, observed, sample_age = uv[:, keep], observed[:, keep], sample_age[:, keep]
    months = times.astype("datetime64[M]")
    missing = [str(month) for month in np.unique(months) if not observed[months == month].any()]
    if missing:
        raise ValueError(f"No valid reports in these months: {', '.join(missing)}")

    training = uv[years <= 2023].astype(np.float64)
    mean, std = np.nanmean(training, axis=0), np.nanstd(training, axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid training-only normalization statistics.")
    filled, codes = fill_inputs(uv, observed, mean.astype(np.float32))
    normalized = ((filled - mean) / std).astype(np.float32)

    output_dir.mkdir(parents=True, exist_ok=True)
    first = np.arange(HISTORY, len(times) - len(HORIZONS) + 1)
    splits = {}
    previous_target = None
    for name, (start, end) in SPLITS.items():
        selected = first[(years[first] >= start) & (years[first + len(HORIZONS) - 1] < end)]
        targets = selected[:, None] + np.arange(len(HORIZONS))
        valid = observed[targets].any(axis=-1).all(axis=-1)
        targets = targets[valid]
        inputs = selected[valid, None] + np.arange(-HISTORY, 0)
        target_time = times[targets]
        if not len(target_time) or (previous_target is not None and target_time.min() <= previous_target):
            raise ValueError(f"Invalid target chronology for {name}.")
        previous_target = target_time.max()
        origins = times[inputs[:, -1]]
        leads = np.asarray(HORIZONS, dtype="timedelta64[h]")
        np.testing.assert_array_equal(target_time - origins[:, None], np.broadcast_to(leads, target_time.shape))

        write_npz(output_dir / f"asos_{name}.npz", X=normalized[inputs], Y=uv[targets],
                  X_mask=observed[inputs, ..., None], Y_mask=observed[targets, ..., None],
                  X_fill_code=codes[inputs], input_time=times[inputs], target_time=target_time,
                  forecast_origin_time=origins, sample_time=target_time[:, 0],
                  Y_observation_age_minutes=sample_age[targets], station_ids=ids, coordinates=coordinates)
        splits[name] = dict(windows=len(target_time), first_target=str(target_time.min()),
                            last_target=str(target_time.max()), observed_target_fraction=float(observed[targets].mean()))

    scaler = dict(station_ids=ids.tolist(), mean=mean.tolist(), std=std.tolist(), units="m/s")
    (output_dir / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    report = dict(stations=ids.tolist(), input_steps=HISTORY, horizons_hours=HORIZONS, splits=splits)
    (output_dir / "preparation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"stations": len(ids), "windows": {name: item["windows"] for name, item in splits.items()}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path, help="Directory for the IEM CSV exports")
    parser.add_argument("output_dir", type=Path, help="Directory for the prepared benchmark")
    parser.add_argument("--download", action="store_true", help="Fetch the missing CSV exports from IEM")
    args = parser.parse_args()
    prepare(args.raw_dir, args.output_dir, args.download)
