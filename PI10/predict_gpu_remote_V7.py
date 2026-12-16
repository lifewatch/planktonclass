"""
Project: VLIZ Pi-10 processing pipeline (GPU / remote)
Module:  predict_gpu_remote_V7.py
Config:  predict_gpu_configV7.json (same folder), or set PI10_PREDICT_CONFIG

Metadata
--------
- Authors: Jonas Mortelmans, Wout Decrop (VLIZ)
- Created: 2025-10-03
- Updated: 2026-12-11
- Version: 7.0.0
- Documentation: Mortelmans J., Decrop W., Heynderickx H., Cattrijsse A., Depaepe M., Van Walraeven L., Scott J., Van Oevelen D., Deneudt K., Muniz C. (2025, submitted). High-throughput image classification and morphometry though the Pi-10 imaging pipeline
- Source: https://github.com/lifewatch/planktonclass/tree/PI10

Changes in V7 (compared with V6)
--------------------------------
Config
- Loads predict_gpu_configV7.json by default.
- New optional config sections "run" and "performance", and "model.label_overrides".
- "model.top_k" is now really used for the prediction and the top-species CSV.

GPS
- Position 0,0 (written by the Pi-10 when it has no GPS fix) counts as "no position":
  a TAR with only 0,0 goes to quarantine-nogps, and 0,0 images are left out of the
  position per minute.

Labels / bio-metrics
- Bio-metrics group copepod_calanoida also counts the translated label "copepod"
  (copepod-moults are not counted).
- "model.label_overrides" adds/overrules rows of class_name_translation.csv.
- A missing translation is reported once per label, not once per image.
- by_taxon high-gap / low-gap is decided on the TAXON level: the probabilities of all
  clusters of the same translated taxon (within the top-k) are summed first.
- Images are assigned to a minute by their capture time, not by equal image counts.
  A QC line per TAR is written to minute_assignment_<run>.csv in the log folder.

Robustness
- Errors are printed with a traceback and written to processing_errors_<run>.log.
- A TAR that keeps failing is parked after "run.max_attempts_per_tar" attempts and
  retried once per hour when the queue is otherwise empty.
- A failed quarantine move counts as a failure (no endless loop).
- Output files are written to a .tmp file first and then renamed, so a killed job
  never leaves a half-written file that looks complete.
- Bio-metrics: nothing is written when the calculation fails.
- Predictions are saved directly after the prediction, before the morphology.
- ExifTool output is used even when ExifTool reports an error for a single file.
- Lock files have a heartbeat; a lock that was not refreshed for
  "run.stale_lock_hours" is treated as left behind by a killed job and removed.
- SIGTERM (job scheduler stop) is handled like Ctrl+C: cleanup + lock release.
- The .done marker records the model.

Speed
- Prediction: images are prepared by several threads and sent to the GPU in batches of
  "performance.prediction_images_per_batch" images x "performance.prediction_crops"
  crops, instead of one image per step. Loading, cropping, resizing and averaging use
  the planktonclass functions themselves, so the method is unchanged. The random crop
  positions are now fixed per image (seed from the file name): a rerun gives the same
  predictions. If anything in this path fails, the script falls back to the
  planktonclass predict() ("performance.batched_prediction": false does that always).
- Batches are predicted with predict_on_batch(), because model.predict() leaks memory on
  every call (fixed 2026-12-16).
- Morphology runs in parallel worker processes ("performance.morphology_workers"),
  at the same time as the prediction.
- ExifTool runs as a few parallel processes on file lists
  ("performance.exiftool_workers") instead of one call per 200 images.
- The TIFF list is made once per TAR; hitsmisses.txt is read from the extracted folder.
- The TAR is not copied when the work folder is on the same filesystem as the source
  ("performance.copy_tar_to_work_dir": "auto").
- "performance.use_local_scratch": true puts the work folder on a local disk of the
  machine (copy, untar and all image reads happen there); false keeps it on the
  share (paths.work_dir), as before.

Switches / logs
- "run.export_images_by_taxon": false skips the by_taxon image folders (validation
  subsets per predicted taxon); true writes them as before.
- Every job writes its own log files; the file names contain start time, machine,
  GPU (CUDA_VISIBLE_DEVICES) and process id, and the timing CSV has Host / GPU columns.
  Two jobs (e.g. GPU0 and GPU1) on the same folder never write to the same log file.

Cleanup
- Removed unused functions/variables and repeated imports, fixed garbled messages.
"""

# === LIBRARIES ===
# TensorFlow / planktonclass are imported further down, AFTER the morphology worker
# processes have been started (forking a process that already runs TensorFlow is unsafe).
import atexit
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'

import csv
import datetime
import gc
import json
import multiprocessing
import random
import re
import shutil
import signal
import socket
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import traceback
import warnings
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff
from skimage import measure, morphology
from skimage.color import rgb2gray
from skimage.io import imread

# scikit-image repeats this for every image (it made the job logs 25 GB).
# The old property names still work in the installed version.
warnings.filterwarnings("ignore", message=r"`RegionProperties\.", category=FutureWarning)


# =============================================================================
# CONFIG
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_ENV_VAR = "PI10_PREDICT_CONFIG"
DEFAULT_CONFIG_NAME = "predict_gpu_configV7.json"
DEFAULT_CONFIG_PATH = SCRIPT_DIR / DEFAULT_CONFIG_NAME


def _load_predict_config():
    config_path = Path(os.getenv(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH)).expanduser()
    if not config_path.is_absolute():
        config_path = (SCRIPT_DIR / config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing PI10 predict config file: {config_path}\n"
            f"Put {DEFAULT_CONFIG_NAME} next to this script, or set {CONFIG_ENV_VAR}."
        )

    try:
        with open(config_path, "r", encoding="utf-8") as config_file:
            return json.load(config_file), config_path
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in PI10 predict config: {config_path} ({exc}). "
            "Note: JSON files cannot contain comments."
        ) from exc


def _config_section(config, section_name):
    section = config.get(section_name, {})
    if not isinstance(section, dict):
        raise ValueError(f"Config section '{section_name}' must be an object.")
    return section


def _require_config_value(config_section, key):
    value = config_section.get(key)
    if value in (None, ""):
        raise ValueError(f"Missing required config value: {key}")
    return value


def _resolve_path(value, base_dir):
    path = Path(os.path.expandvars(str(value))).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _path_from_config(config_section, key, default, base_dir):
    value = config_section.get(key)
    if value in (None, ""):
        return Path(default)
    return _resolve_path(value, base_dir)


def _path_from_pi10_root(config_section, key, *default_parts):
    return _path_from_config(
        config_section,
        key,
        PI10_ROOT.joinpath(*default_parts),
        PI10_ROOT,
    )


def _executable_from_config(config_section, key, default, base_dir):
    value = config_section.get(key)
    if value in (None, ""):
        value = default

    value = os.path.expandvars(str(value)).strip()
    if not value:
        return shutil.which("exiftool") or "exiftool"

    # A bare command such as "exiftool" should be resolved from PATH.
    if not Path(value).is_absolute() and "/" not in value and "\\" not in value:
        return shutil.which(value) or value

    path = _resolve_path(value, base_dir)
    if path.is_dir():
        path = path / ("exiftool.exe" if os.name == "nt" else "exiftool")

    # Avoid trying to execute the Windows binary on Linux.
    if os.name != "nt" and path.suffix.lower() == ".exe":
        return shutil.which("exiftool") or "exiftool"

    if not path.exists() and path.name.startswith("exiftool"):
        return shutil.which("exiftool") or path

    return path


def _available_cpus():
    try:
        return len(os.sched_getaffinity(0))  # respects job-scheduler CPU limits
    except AttributeError:
        return os.cpu_count() or 1


def _worker_count(value, auto_cap):
    """0 / null / "auto" -> automatic (all CPUs but one, at most auto_cap)."""
    try:
        n = int(value or 0)
    except (TypeError, ValueError):
        n = 0
    if n <= 0:
        n = min(auto_cap, max(1, _available_cpus() - 1))
    return max(1, n)


PREDICT_CONFIG, PREDICT_CONFIG_PATH = _load_predict_config()
PATH_CONFIG = _config_section(PREDICT_CONFIG, "paths")
MODEL_CONFIG = _config_section(PREDICT_CONFIG, "model")
VALIDATION_CONFIG = _config_section(PREDICT_CONFIG, "validation")
GPS_QUARANTINE_CONFIG = _config_section(PREDICT_CONFIG, "gps_quarantine")
RUN_CONFIG = _config_section(PREDICT_CONFIG, "run")
PERFORMANCE_CONFIG = _config_section(PREDICT_CONFIG, "performance")

PI10_ROOT = _resolve_path(
    _require_config_value(PATH_CONFIG, "pi10_root"),
    PREDICT_CONFIG_PATH.parent,
)

# --- Logging ---
log_dir = _path_from_pi10_root(PATH_CONFIG, "log_dir", "not_processed", "GPU_ENVIRONMENT", "logs")
log_dir.mkdir(parents=True, exist_ok=True)
now_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
HOST_NAME = socket.gethostname()
GPU_LABEL = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()   # e.g. "0" or "1"; "" = not set
# One set of log files per job: start time + machine + GPU + process id.
RUN_TAG = "_".join(
    part for part in [
        now_time,
        re.sub(r"[^A-Za-z0-9.-]+", "-", HOST_NAME),
        ("gpu" + re.sub(r"[^A-Za-z0-9]+", "-", GPU_LABEL)) if GPU_LABEL else "",
        f"pid{os.getpid()}",
    ] if part
)
log_file_path = log_dir / f"processing_times_{RUN_TAG}.csv"
error_log_path = log_dir / f"processing_errors_{RUN_TAG}.log"
minute_log_path = log_dir / f"minute_assignment_{RUN_TAG}.csv"
quarantine_log_path = log_dir / f"quarantine_{RUN_TAG}.csv"

# --- ExifTool ---
exiftool_path = _executable_from_config(PATH_CONFIG, "exiftool_path", "exiftool", PI10_ROOT)

# --- Directories ---
source_dir = _path_from_pi10_root(PATH_CONFIG, "source_dir", "processed", "2026")
work_dir = _path_from_pi10_root(
    PATH_CONFIG, "work_dir", "not_processed", "GPU_ENVIRONMENT", "PI10_tempUntarred"
)

QUARANTINE_DIRS = {
    "bubbles": _path_from_config(
        PATH_CONFIG, "quarantine_bubbles_dir", source_dir / "quarantine-bubbles", PI10_ROOT),
    "hitsmisses": _path_from_config(
        PATH_CONFIG, "quarantine_hitsmiss_dir", source_dir / "quarantine-hitsmisses", PI10_ROOT),
    "gray_edge": _path_from_config(
        PATH_CONFIG, "quarantine_gray_edge_dir", source_dir / "quarantine-gray-edge", PI10_ROOT),
    "raisingfactor": _path_from_config(
        PATH_CONFIG, "quarantine_raisingfactor_dir", source_dir / "quarantine-raisingfactor", PI10_ROOT),
    "near_point": _path_from_config(
        PATH_CONFIG, "quarantine_near_point_dir", source_dir / "quarantine-location-50m", PI10_ROOT),
    "nogps": _path_from_config(
        PATH_CONFIG, "quarantine_nogps_dir", source_dir / "quarantine-nogps", PI10_ROOT),
}
for _quarantine_dir in QUARANTINE_DIRS.values():
    _quarantine_dir.mkdir(parents=True, exist_ok=True)

# --- Validation / quarantine thresholds ---
MAX_MISS_HIT_RATIO = float(VALIDATION_CONFIG.get("max_miss_hit_ratio", 100))
REQUIRED_HITSMISSES_ROWS = int(VALIDATION_CONFIG.get("required_hitsmisses_rows", 10))
GRAY_EDGE_SAMPLE_SIZE = int(VALIDATION_CONFIG.get("gray_edge_sample_size", 20))
GRAY_EDGE_FRACTION = float(VALIDATION_CONFIG.get("gray_edge_fraction", 0.01))
_gray_edge_mean_min = VALIDATION_CONFIG.get("gray_edge_mean_min", 150.0)
GRAY_EDGE_MEAN_MIN = None if _gray_edge_mean_min in (None, "") else float(_gray_edge_mean_min)
PREVIEW_BUBBLE_THRESHOLD = float(VALIDATION_CONFIG.get("preview_bubble_threshold", 0.4))
QUARANTINE_LAT = float(GPS_QUARANTINE_CONFIG.get("latitude", 51.235293843807796))
QUARANTINE_LON = float(GPS_QUARANTINE_CONFIG.get("longitude", 2.9310864728604327))
QUARANTINE_RADIUS_M = float(GPS_QUARANTINE_CONFIG.get("radius_m", 50))

# --- Run behaviour ---
STALE_LOCK_SECONDS = max(0.0, float(RUN_CONFIG.get("stale_lock_hours", 2))) * 3600.0
LOCK_HEARTBEAT_SECONDS = 120
MAX_ATTEMPTS_PER_TAR = max(1, int(RUN_CONFIG.get("max_attempts_per_tar", 3)))
EXPORT_IMAGES_BY_TAXON = str(RUN_CONFIG.get("export_images_by_taxon", False)).strip().lower() in {
    "true", "1", "yes"
}
SLEEP_WHEN_IDLE_SECONDS = 3600
SLEEP_BETWEEN_PASSES_SECONDS = 60

# --- Performance ---
def _config_true(section, key, default):
    return str(section.get(key, default)).strip().lower() in {"true", "1", "yes"}


def _explicit_count(value):
    """A worker count from the config, or None for 0 / null / "auto"."""
    try:
        n = int(value or 0)
    except (TypeError, ValueError):
        n = 0
    return n if n > 0 else None


# CPU budget: morphology (worker processes) runs while the GPU predicts, so the CPUs
# are shared between the morphology workers and the image-preparation threads.
_CPUS = _available_cpus()
MORPHOLOGY_WORKERS = (
    _explicit_count(PERFORMANCE_CONFIG.get("morphology_workers"))
    or min(4, max(1, (_CPUS - 1) // 3))
)
PREDICTION_WORKERS = (
    _explicit_count(PERFORMANCE_CONFIG.get("prediction_workers"))
    or min(12, max(2, _CPUS - 1 - MORPHOLOGY_WORKERS))
)
EXIFTOOL_WORKERS = _worker_count(PERFORMANCE_CONFIG.get("exiftool_workers"), auto_cap=4)

BATCHED_PREDICTION = _config_true(PERFORMANCE_CONFIG, "batched_prediction", True)
PREDICTION_IMAGES_PER_BATCH = max(1, int(PERFORMANCE_CONFIG.get("prediction_images_per_batch", 16)))
PREDICTION_CROPS = max(1, int(PERFORMANCE_CONFIG.get("prediction_crops", 10)))  # package default: 10
COPY_TAR_MODE = str(PERFORMANCE_CONFIG.get("copy_tar_to_work_dir", "auto")).strip().lower()

# Local scratch: true = work on a local disk of this machine, false = work on the share.
USE_LOCAL_SCRATCH = str(PERFORMANCE_CONFIG.get("use_local_scratch", False)).strip().lower() in {
    "true", "1", "yes"
}
LOCAL_SCRATCH_DIR = str(PERFORMANCE_CONFIG.get("local_scratch_dir") or "").strip()
LOCAL_SCRATCH_MIN_FREE_GB = float(PERFORMANCE_CONFIG.get("local_scratch_min_free_gb", 10))
LOCAL_SCRATCH_HEARTBEAT_SECONDS = 120

# --- Model ---
TIMESTAMP = _require_config_value(MODEL_CONFIG, "timestamp")
MODEL_NAME = MODEL_CONFIG.get("model_name", "best_model.keras")
TOP_K = max(1, int(MODEL_CONFIG.get("top_k", 5)))
LABEL_OVERRIDES = {
    str(key).strip(): str(value).strip()
    for key, value in (MODEL_CONFIG.get("label_overrides") or {}).items()
}

# --- Pipeline constants ---
PREVIEW_SAMPLE_N = 200
PREVIEW_HIGH_GAP_MARGIN = 0.995
PREVIEW_HIGH_GAP_LIMIT = 100
PREVIEW_LOW_GAP_LIMIT = 250
PREVIEW_HIGH_GAP_SUFFIX = "__highgap"
PREVIEW_LOW_GAP_SUFFIX = "__lowgap"
VALIDATION_OUTPUT_SUFFIX = "_validated_cleaned.csv"
VALIDATION_USER = "CNN"
IGNORED_TIF_NAMES = {"Background.tif", "FlowCellEdges.tif"}
FLOW_VOLUME_M3_PER_MIN = 0.034  # 34 L/min

# Minute assignment: a time reference is accepted when at least this fraction of the
# images falls inside the minutes covered by hitsmisses.txt.
MINUTE_FIT_MIN = 0.99
MINUTE_FIT_LOOSE = 0.90   # accepted as "<method>_loose" when nothing reaches MINUTE_FIT_MIN
MAX_TIMEZONE_SHIFT_HOURS = 14

REQUIRED_SUFFIXES = [
    "_gpstag.csv",
    "_hitsmisses.txt",
    "_Background.tif",
    "_predictions_relative.json",
    "_image_properties.csv",
    "_topspecies.csv",
    "_bio-metrics.csv",
]

STEP_NAMES = [
    "Copy TAR to working directory",
    "Untar",
    "Gray edge quarantine check",
    "Extract hitsmisses.txt",
    "Count images",
    "Create preview images",
    "Early preview classification",
    "Copy Background.tif",
    "Extract and save EXIF metadata",
    "Classification and morphology extraction",
    "Export images by taxon",
    "Generate top species CSV",
    "Per-minute bio metrics",
]


# =============================================================================
# MORPHOLOGY (defined before the worker pool is started)
# =============================================================================
def getImageRegionList(filename):
    image = imread(filename)
    if image.ndim == 3:
        image = rgb2gray(image)
    image_threshold = np.where(image > np.mean(image), 0., 1.0)
    image_dilated = morphology.dilation(image_threshold, np.ones((4, 4)))
    label_list = measure.label(image_dilated)
    label_list = (image_threshold * label_list).astype(int)
    return measure.regionprops(label_list)


def getMaxAreaDict(filename):
    regions = getImageRegionList(filename)
    if not regions:
        return {'object_additional_area': 0}
    r = max(regions, key=lambda x: x.area)
    return {
        'object_additional_diameter_equivalent': r.equivalent_diameter,
        'object_additional_length_minor_axis': r.minor_axis_length,
        'object_additional_length_major_axis': r.major_axis_length,
        'object_additional_eccentricity': r.eccentricity,
        'object_additional_area': r.area,
        'object_additional_perimeter': r.perimeter,
        'object_additional_orientation': r.orientation,
        'object_additional_area_convex': r.convex_area,
        'object_additional_area_filled': r.filled_area,
        'object_additional_box_min_row': r.bbox[0],
        'object_additional_box_max_row': r.bbox[2],
        'object_additional_box_min_col': r.bbox[1],
        'object_additional_box_max_col': r.bbox[3],
        'object_additional_ratio_extent': r.extent,
        'object_additional_ratio_solidity': r.solidity,
        'object_additional_inertia_tensor_eigenvalue1': r.inertia_tensor_eigvals[0],
        'object_additional_inertia_tensor_eigenvalue2': r.inertia_tensor_eigvals[1],
        'object_additional_moments_hu1': r.moments_hu[0],
        'object_additional_moments_hu2': r.moments_hu[1],
        'object_additional_moments_hu3': r.moments_hu[2],
        'object_additional_moments_hu4': r.moments_hu[3],
        'object_additional_moments_hu5': r.moments_hu[4],
        'object_additional_moments_hu6': r.moments_hu[5],
        'object_additional_moments_hu7': r.moments_hu[6],
        'object_additional_euler_number': r.euler_number,
        'object_additional_countcoords': len(r.coords)
    }


def _morphology_task(task):
    """Worker: (absolute path, relative path) -> (properties dict | None, error | None)."""
    path, rel_path = task
    try:
        props = getMaxAreaDict(path)
        props["filepath"] = rel_path
        return props, None
    except Exception as e:
        return None, f"{rel_path}: {e}"


def _morphology_chunk(tasks):
    """Worker: a list of tasks -> a list of outcomes (same order)."""
    return [_morphology_task(task) for task in tasks]


def _pool_worker_init():
    # Ctrl+C / SIGTERM are handled by the main process only.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _pool_warmup(_):
    time.sleep(0.5)
    return os.getpid()


def _start_morphology_pool(n_workers):
    """Start the worker processes now, while this process is still light and single-purpose."""
    if n_workers < 1:
        return None
    if "fork" not in multiprocessing.get_all_start_methods():
        print("⚙ Morphology: worker processes not available on this system; using one process.")
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pool = ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=multiprocessing.get_context("fork"),
                initializer=_pool_worker_init,
            )
            # Force every worker to exist now (no forks after TensorFlow is loaded).
            warmups = [pool.submit(_pool_warmup, i) for i in range(n_workers)]
            started = {future.result(timeout=120) for future in warmups}
        print(f"⚙ Morphology: {len(started)} worker process(es) started.")
        return pool
    except Exception as e:
        print(f"⚠️ Morphology: could not start worker processes ({e}); using one process.")
        return None


MORPH_POOL = _start_morphology_pool(MORPHOLOGY_WORKERS)


# =============================================================================
# TENSORFLOW / MODEL
# =============================================================================
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)
from tensorflow.keras.models import load_model
from planktonclass import paths as plk_paths, utils
from planktonclass.test_utils import predict
from planktonclass.data_utils import load_class_names

def _free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def _setup_local_scratch():
    """Work folder on a local disk of this machine, or None to use the share.

    Folder: <local_scratch_dir or the system temp folder>/pi10_work/job_<host>_<pid>.
    It is removed when the script stops. Folders left behind by killed jobs (no
    heartbeat for STALE_LOCK_SECONDS) are removed at the next start.
    """
    scratch_root = Path(
        os.path.expandvars(LOCAL_SCRATCH_DIR) if LOCAL_SCRATCH_DIR else tempfile.gettempdir()
    ).expanduser()
    base = scratch_root / "pi10_work"
    try:
        base.mkdir(parents=True, exist_ok=True)

        # Leftovers of killed jobs.
        stale_after = STALE_LOCK_SECONDS if STALE_LOCK_SECONDS > 0 else 2 * 3600
        for old_job in base.glob("job_*"):
            alive = old_job / "alive"
            try:
                last_seen = alive.stat().st_mtime if alive.exists() else old_job.stat().st_mtime
                if time.time() - last_seen > stale_after:
                    shutil.rmtree(old_job, ignore_errors=True)
                    print(f"⚙ Local scratch: removed leftover folder {old_job.name}")
            except Exception:
                pass

        free_gb = _free_gb(base)
        if free_gb < LOCAL_SCRATCH_MIN_FREE_GB:
            print(f"⚠️ Local scratch {base} has only {free_gb:.1f} GB free "
                  f"(minimum {LOCAL_SCRATCH_MIN_FREE_GB:g} GB): using the share instead.")
            return None

        job_dir = base / f"job_{socket.gethostname()}_{os.getpid()}"
        job_dir.mkdir(parents=True, exist_ok=True)
        alive = job_dir / "alive"
        alive.write_text(f"started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")

        def _keep_alive():
            while True:
                time.sleep(LOCAL_SCRATCH_HEARTBEAT_SECONDS)
                try:
                    os.utime(alive, None)
                except Exception:
                    pass

        threading.Thread(target=_keep_alive, daemon=True).start()
        atexit.register(shutil.rmtree, str(job_dir), True)
        print(f"⚙ Local scratch: working in {job_dir} ({free_gb:.0f} GB free).")
        return job_dir
    except Exception as e:
        print(f"⚠️ Local scratch {base} cannot be used ({e}): using the share instead.")
        return None


share_work_dir = work_dir
USING_LOCAL_SCRATCH = False
if USE_LOCAL_SCRATCH:
    _local_work_dir = _setup_local_scratch()
    if _local_work_dir is not None:
        work_dir = _local_work_dir
        USING_LOCAL_SCRATCH = True

os.makedirs(work_dir, exist_ok=True)
os.chdir(work_dir)

paths = {
    'tarred': work_dir / "data/tarred",
    'untarred': work_dir / "data/untarred",
    'output': work_dir / "output",
}
for _path in paths.values():
    _path.mkdir(parents=True, exist_ok=True)

taxon_export_root = source_dir / "by_taxon"
if EXPORT_IMAGES_BY_TAXON:
    taxon_export_root.mkdir(parents=True, exist_ok=True)

BASE = Path(__file__).resolve().parent
if BASE.name == "PI10":
    BASE = BASE.parent  # BASE should be .../planktonclass

model_root = _path_from_pi10_root(PATH_CONFIG, "model_dir", "not_processed", "models")
model_path = model_root / TIMESTAMP
CLASS_TRANSLATION_CSV = _path_from_config(
    PATH_CONFIG,
    "class_translation_csv",
    model_path / "class_name_translation.csv",
    PI10_ROOT,
)

plk_paths.homedir = str(BASE)
plk_paths.timestamp = TIMESTAMP
plk_paths.get_ts_splits_dir = lambda: str(model_path / "dataset_files")
plk_paths.get_checkpoints_dir = lambda: str(model_path / "ckpts")
plk_paths.get_conf_dir = lambda: str(model_path / "conf")

print("\n📁 RESOLVED PATHS")
print("config:", PREDICT_CONFIG_PATH)
print("source:", source_dir)
print("work  :", work_dir)
print("model :", model_path)
print("splits:", plk_paths.get_ts_splits_dir())
print("ckpts :", plk_paths.get_checkpoints_dir())
print("conf  :", plk_paths.get_conf_dir())

class_names = load_class_names(splits_dir=plk_paths.get_ts_splits_dir())
model = load_model(os.path.join(plk_paths.get_checkpoints_dir(), MODEL_NAME),
                   custom_objects=utils.get_custom_objects())
with open(os.path.join(plk_paths.get_conf_dir(), 'conf.json')) as f:
    conf = json.load(f)

PREDICTION_TOP_K = min(TOP_K, len(class_names))


# =============================================================================
# SMALL HELPERS
# =============================================================================
def _basename(path_text):
    """File name of a path written on Windows or Linux."""
    return re.split(r"[\\/]", str(path_text))[-1]


def _is_ignored_tif(name):
    return any(ignored in name for ignored in IGNORED_TIF_NAMES)


def _tmp_path(path):
    path = Path(path)
    return path.with_name(path.name + ".tmp")


def atomic_to_csv(df, path, **kwargs):
    """Write to <name>.tmp and rename, so a killed job never leaves a half file."""
    tmp = _tmp_path(path)
    df.to_csv(tmp, **kwargs)
    os.replace(tmp, path)


def atomic_write_json(data, path, **kwargs):
    tmp = _tmp_path(path)
    with open(tmp, "w") as f:
        json.dump(data, f, **kwargs)
    os.replace(tmp, path)


def _retry_remove_readonly(func, path, exc_info):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _safe_rglob(path, pattern):
    path = Path(path)
    try:
        return list(path.rglob(pattern))
    except PermissionError as exc:
        print(f"       ⚠️ Skipping unreadable path during scan: {path} ({exc})")
        return []


def _safe_iterdir(path):
    path = Path(path)
    try:
        return list(path.iterdir())
    except PermissionError as exc:
        print(f"       ⚠️ Skipping unreadable directory: {path} ({exc})")
        return []


def remove_dir(dir_path, recreate=False, retries=8, delay=1.0):
    """Remove a folder (with retries); optionally create it again, empty."""
    dir_path = Path(dir_path)
    for attempt in range(1, retries + 1):
        try:
            gc.collect()
            if dir_path.exists():
                shutil.rmtree(dir_path, onerror=_retry_remove_readonly)
            if recreate:
                dir_path.mkdir(parents=True, exist_ok=True)
            return
        except Exception as e:
            if attempt < retries:
                print(f"       ⚠️ Cleanup retry {attempt}/{retries - 1} for {dir_path}: {e}")
                time.sleep(delay)
            else:
                raise RuntimeError(f"Failed to clear directory {dir_path}: {e}") from e


def clear_temp_output_dir(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in _safe_iterdir(output_dir):
        try:
            if item.is_file() or item.is_symlink():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item, onerror=_retry_remove_readonly)
        except Exception as e:
            print(f"       ⚠️ Could not remove temp output item {item}: {e}")


def remove_empty_dirs(root_dir):
    root_dir = Path(root_dir)
    if not root_dir.exists():
        return
    for dirpath, _, _ in os.walk(root_dir, topdown=False):
        path = Path(dirpath)
        if path == root_dir:
            continue
        try:
            if not _safe_iterdir(path):
                path.rmdir()
        except Exception as e:
            print(f"       ⚠️ Could not remove empty folder {path}: {e}")


# =============================================================================
# LOGS
# =============================================================================
def init_log_file():
    headers = ["TAR Name"] + STEP_NAMES + [
        "Total pipeline time (h)",
        "Number of images in TAR",
        "Model used",
        "Logged at",
        "Host",
        "GPU",
    ]
    if not Path(log_file_path).exists():
        with open(log_file_path, "w", newline="") as log_file:
            csv.writer(log_file).writerow(headers)


def log_time_to_file(tar_name, times_dict, num_images):
    total_hours = sum(times_dict.values()) / 3600.0
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = [tar_name] + [times_dict.get(name, 0.0) for name in STEP_NAMES] \
          + [total_hours, num_images, TIMESTAMP, timestamp, HOST_NAME, GPU_LABEL]
    with open(log_file_path, "a", newline="") as log_file:
        csv.writer(log_file).writerow(row)


def report_problem(tar_name, headline, status_log=None, details=None):
    """Print a problem and append it (with the step history) to the error log."""
    print(f"❌ {tar_name}: {headline}")
    if details:
        print(details.rstrip())
    try:
        with open(error_log_path, "a", encoding="utf-8") as f:
            f.write(f"=== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {tar_name} ===\n")
            f.write(f"{headline}\n")
            if details:
                f.write(details.rstrip() + "\n")
            if status_log:
                f.write("Steps before the problem:\n")
                for line in status_log:
                    f.write(f"  - {line}\n")
            f.write("\n")
    except Exception as log_err:
        print(f"⚠️ Could not write to error log {error_log_path}: {log_err}")


def log_quarantine(tar_name, target_dir, reason):
    """One line per quarantined TAR (read by the daily mailer)."""
    write_header = not quarantine_log_path.exists()
    try:
        with open(quarantine_log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["logged_at", "tar_name", "quarantine_folder", "reason", "host", "gpu"])
            writer.writerow([
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                tar_name, Path(target_dir).name, reason, HOST_NAME, GPU_LABEL,
            ])
    except Exception as e:
        print(f"       ⚠️ Could not write quarantine log: {e}")


def log_minute_assignment(tar_name, info, images_per_minute, hits_per_minute):
    header = [
        "logged_at", "tar_name", "method", "time_reference", "n_images",
        "n_without_timestamp", "n_outside_minutes", "images_per_minute", "hits_per_minute",
    ]
    write_header = not minute_log_path.exists()
    try:
        with open(minute_log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(header)
            writer.writerow([
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                tar_name,
                info.get("method", ""),
                info.get("t0", ""),
                info.get("n_images", ""),
                info.get("n_no_timestamp", ""),
                info.get("n_outside", ""),
                "|".join(str(v) for v in images_per_minute),
                "|".join(str(v) for v in hits_per_minute),
            ])
    except Exception as e:
        print(f"       ⚠️ Could not write minute-assignment log: {e}")


# =============================================================================
# OUTPUT BOOKKEEPING (.done markers, locks)
# =============================================================================
def missing_outputs(tar_name):
    return [
        suffix for suffix in REQUIRED_SUFFIXES
        if not (source_dir / f"{tar_name}{suffix}").exists()
    ]


def all_required_outputs_exist(tar_name):
    return not missing_outputs(tar_name)


def remove_partial_outputs(tar_name, status_log):
    for suffix in REQUIRED_SUFFIXES:
        for partial_file in (
            source_dir / f"{tar_name}{suffix}",
            _tmp_path(source_dir / f"{tar_name}{suffix}"),
        ):
            try:
                if partial_file.exists():
                    partial_file.unlink()
                    status_log.append(f"Removed partial output: {partial_file.name}")
            except Exception as rm_err:
                status_log.append(f"⚠️ Failed to remove {partial_file.name}: {rm_err}")


def _model_of_existing_outputs(tar_name):
    """Model name stored in an existing bio-metrics file, or None."""
    try:
        df = pd.read_csv(source_dir / f"{tar_name}_bio-metrics.csv", usecols=["model_name"], nrows=1)
        value = str(df["model_name"].iloc[0]).strip()
        return value if value and value.lower() != "nan" else None
    except Exception:
        return None


def _read_done_model(done_path):
    try:
        text = Path(done_path).read_text(errors="ignore")
    except Exception:
        return "unreadable"
    match = re.search(r"^model:\s*(.+)$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else "not recorded"


def write_done_marker(tar_name, preexisting=False):
    """Create a .done marker (with the model) when every required output exists."""
    if not all_required_outputs_exist(tar_name):
        return False

    done_marker = source_dir / f"{tar_name}.done"
    try:
        if not done_marker.exists():
            if preexisting:
                # Outputs were already there: do not claim them for the current model.
                model_text = _model_of_existing_outputs(tar_name) or "unknown"
                note = " (outputs already existed)"
            else:
                model_text = TIMESTAMP
                note = ""
            done_marker.write_text(
                f"Processed at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}{note}\n"
                f"model: {model_text}\n"
            )
            print(f"       ✅ Created {done_marker.name}")
        return True
    except Exception as error:
        print(f"       ⚠️ Could not write done marker for {tar_name}: {error}")
        return False


class TarLock:
    """Lock file with a heartbeat.

    While a TAR is processed the lock file is touched every LOCK_HEARTBEAT_SECONDS.
    A lock that was not touched for STALE_LOCK_SECONDS belongs to a job that was
    killed, and is removed. (stale_lock_hours = 0 switches this off.)
    """

    def __init__(self, path):
        self.path = Path(path)
        self.owned = False
        self._stop = threading.Event()
        self._thread = None

    def _create(self):
        fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as f:
            f.write(
                f"host: {socket.gethostname()}\npid: {os.getpid()}\n"
                f"started: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
            )

    def acquire(self):
        try:
            self._create()
        except FileExistsError:
            if not self._remove_if_stale():
                return False
            try:
                self._create()
            except FileExistsError:
                return False  # another job was faster
        self.owned = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()
        return True

    def _remove_if_stale(self):
        if STALE_LOCK_SECONDS <= 0:
            return False
        try:
            age = time.time() - self.path.stat().st_mtime
        except FileNotFoundError:
            return True
        except Exception:
            return False
        if age <= STALE_LOCK_SECONDS:
            return False
        try:
            self.path.unlink()
            print(f"⚠️ Removed stale lock ({age / 3600:.1f} h without heartbeat): {self.path.name}")
            return True
        except FileNotFoundError:
            return True
        except Exception as e:
            print(f"⚠️ Could not remove stale lock {self.path.name}: {e}")
            return False

    def _heartbeat(self):
        while not self._stop.wait(LOCK_HEARTBEAT_SECONDS):
            try:
                os.utime(self.path, None)
            except Exception:
                pass

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        if self.owned:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            except Exception as e:
                print(f"⚠️ Could not remove lock {self.path.name}: {e}")
            self.owned = False


# =============================================================================
# LABELS
# =============================================================================
def load_label_translation(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"⚠️ Translation CSV not found: {csv_path}")
        return {}

    df = pd.read_csv(csv_path)
    missing_cols = {"original_label", "translated_label"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"Translation CSV is missing required column(s): {missing_cols}")

    df = df[["original_label", "translated_label"]].dropna()
    return {
        str(original).strip(): str(translated).strip()
        for original, translated in zip(df["original_label"], df["translated_label"])
    }


LABEL_TRANSLATION = load_label_translation(CLASS_TRANSLATION_CSV)
LABEL_TRANSLATION.update(LABEL_OVERRIDES)  # config overrules / completes the CSV
_untranslated_warned = set()

_classes_without_translation = [
    name for name in class_names if str(name).strip() not in LABEL_TRANSLATION
]
print(f"\n🏷  Labels: {len(class_names)} model classes, "
      f"{len(set(LABEL_TRANSLATION.get(str(n).strip(), str(n).strip()) for n in class_names))} translated taxa, "
      f"{len(LABEL_OVERRIDES)} override(s) from config.")
if _classes_without_translation:
    print(f"⚠️ {len(_classes_without_translation)} model class(es) have no translation "
          "and keep their own name:")
    for _name in _classes_without_translation[:20]:
        print(f"       - {_name}")
    print("       Add them to class_name_translation.csv or to model.label_overrides in the config.")


def translate_label(label):
    label = str(label).strip()
    translated = LABEL_TRANSLATION.get(label)
    if translated is None:
        if label not in _untranslated_warned:
            _untranslated_warned.add(label)
            print(f"⚠️ No translation found for label '{label}', using original label")
        translated = label
    return translated


def sanitize_taxon_name(name):
    name = str(name).strip() if name is not None else "unclassified"
    if not name:
        name = "unclassified"
    name = re.sub(r'-\d+$', '', name)
    name = re.sub(r'[<>:"/\\|?*]+', '_', name)
    name = name.rstrip(' .')
    return name or "unclassified"


def parse_prediction_lists(entry):
    """Labels and probabilities of one prediction entry (any top-k)."""
    ks = []
    for key in entry:
        match = re.fullmatch(r"top(\d+)_labels", str(key))
        if match and entry.get(key):
            ks.append(int(match.group(1)))
    if not ks:
        return [], []
    k = max(ks)
    labels = entry.get(f"top{k}_labels", [])
    probs = entry.get(f"top{k}_probs", [])

    if isinstance(labels, str):
        labels = [s.strip() for s in labels.split(",") if s.strip()]
    else:
        labels = list(labels or [])

    if isinstance(probs, str):
        raw_probs = [s.strip() for s in probs.split(",") if s.strip()]
    else:
        raw_probs = list(probs or [])

    clean_probs = []
    for value in raw_probs:
        try:
            clean_probs.append(float(value))
        except (TypeError, ValueError):
            clean_probs.append(None)

    while len(clean_probs) < len(labels):
        clean_probs.append(None)

    return labels, clean_probs


def taxon_level_margin(labels, probs):
    """Sum the probabilities of all clusters of the same translated taxon.

    Returns (probability of the top-1 taxon, second taxon, its probability, margin).
    """
    taxa = [sanitize_taxon_name(translate_label(label)) for label in labels]
    sums = {}
    for taxon, prob in zip(taxa, probs):
        if prob is not None:
            sums[taxon] = sums.get(taxon, 0.0) + float(prob)

    top_taxon = taxa[0]
    top_prob = sums.get(top_taxon)
    others = {taxon: prob for taxon, prob in sums.items() if taxon != top_taxon}
    if others:
        second_taxon, second_prob = max(others.items(), key=lambda item: item[1])
    else:
        second_taxon, second_prob = None, 0.0

    margin = (top_prob - second_prob) if top_prob is not None else None
    return top_prob, second_taxon, second_prob, margin


BIOMETRIC_GROUPS = [
    "appendicularia",
    "copepod_calanoida",
    "diatoms",
    "dinoflagellate",
    "meroplankton",
]


def get_biometric_group(label):
    """Map a translated biological label to the bio-metrics groups."""
    label = str(label).strip().lower()

    if "appendicular" in label:
        return "appendicularia"

    # "copepod" is the translated label of the cluster models (e.g. epistrophella).
    # copepod-moults are not individuals and are not counted.
    if label == "copepod" or "calanoida" in label:
        return "copepod_calanoida"

    if "diatom" in label:
        return "diatoms"

    if "dinoflagellate" in label or "noctiluca" in label:
        return "dinoflagellate"

    meroplankton_terms = (
        "meroplankton",
        "mero_",
        "brachyura",
        "zoe",
        "fish-egg",
        "fish_egg",
        "echinopluteus",
        "ophiopluteus",
        "bipinnaria",
        "bipinaria",
        "brachiolaria",
        "branchiolaria",
        "annelida",
    )
    if any(term in label for term in meroplankton_terms):
        return "meroplankton"

    return None


# =============================================================================
# QUEUE
# =============================================================================
def tar_date_prefix_value(tar_path):
    """Return the leading 8-digit date prefix as an int, or -1 if absent."""
    prefix = tar_path.stem[:8]
    return int(prefix) if prefix.isdigit() else -1


def _quarantined_stems():
    stems = set()
    for quarantine_dir in QUARANTINE_DIRS.values():
        stems.update(tar.stem for tar in quarantine_dir.glob("*.tar"))
    return stems


def get_new_tar_files(source_dir):
    all_tar = list(source_dir.glob("*.tar"))
    quarantine_stems = _quarantined_stems()
    done_stems = {p.stem for p in source_dir.glob("*.done")}
    complete_stems = set()
    quarantined_stems = set()

    new_files = []
    for tar in all_tar:
        if tar.stem in quarantine_stems:
            quarantined_stems.add(tar.stem)
            continue
        if tar.stem in done_stems:
            continue
        if missing_outputs(tar.stem):
            new_files.append(tar)
        else:
            complete_stems.add(tar.stem)

    # Newest date prefix first.
    new_files.sort(key=lambda tar: (-tar_date_prefix_value(tar), tar.name.lower()))

    if not new_files:
        print(
            "       Queue summary: "
            f"{len(all_tar)} tar(s) seen, "
            f"{len(quarantined_stems)} quarantined, "
            f"{len(done_stems & {p.stem for p in all_tar})} done, "
            f"{len(complete_stems)} already complete."
        )
        if quarantined_stems:
            preview = ", ".join(sorted(quarantined_stems)[:10])
            suffix = "..." if len(quarantined_stems) > 10 else ""
            print(f"       Quarantined tar(s): {preview}{suffix}")

    return new_files


def report_queue_at_startup():
    """Show what is in the source folder, and which model made the existing outputs."""
    tar_stems = {p.stem for p in source_dir.glob("*.tar")}
    done_stems = {p.stem for p in source_dir.glob("*.done")} & tar_stems
    quarantined = _quarantined_stems() & tar_stems

    models = Counter(_read_done_model(source_dir / f"{stem}.done") for stem in done_stems)
    complete_without_marker = [
        stem for stem in sorted(tar_stems - done_stems - quarantined) if not missing_outputs(stem)
    ]
    for stem in complete_without_marker:
        models[_model_of_existing_outputs(stem) or "not recorded"] += 1

    n_finished = len(done_stems) + len(complete_without_marker)
    n_todo = len(tar_stems) - n_finished - len(quarantined - done_stems)

    print("\n📦 SOURCE FOLDER")
    print(f"       {len(tar_stems)} TAR file(s): {n_todo} to process, {n_finished} already finished "
          f"({len(done_stems)} with a .done marker).")
    for model_text, count in models.most_common():
        this = "  (this model)" if model_text == TIMESTAMP else ""
        print(f"       finished by model '{model_text}': {count}{this}")

    n_other = n_finished - models.get(TIMESTAMP, 0)
    if n_other:
        print(f"⚠️ {n_other} TAR(s) already have outputs that were NOT made by {TIMESTAMP}.")
        print("       They are skipped. To process them with this model, move their outputs "
              "and .done files away first.")


# =============================================================================
# QC CHECKS
# =============================================================================
def haversine_m(lat1, lon1, lat2, lon2):
    radius_m = 6371000
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * radius_m * np.arcsin(np.sqrt(a))


def valid_position_mask(lat, lon):
    """True where a position is a real GPS fix.

    The Pi-10 writes latitude 0, longitude 0 in the image when it has no GPS fix;
    that is not a position and is treated as missing.
    """
    return (
        lat.between(-90, 90)
        & lon.between(-180, 180)
        & ~((lat == 0) & (lon == 0))
    )


def count_positions_without_fix(exif_df):
    """Number of images with position 0,0 (no GPS fix)."""
    if exif_df is None or exif_df.empty or not {"GPSLatitude", "GPSLongitude"} <= set(exif_df.columns):
        return 0
    lat = pd.to_numeric(exif_df["GPSLatitude"], errors="coerce")
    lon = pd.to_numeric(exif_df["GPSLongitude"], errors="coerce")
    return int(((lat == 0) & (lon == 0)).sum())


def get_usable_coordinates(exif_df):
    """Return numeric GPS coordinates from EXIF, or an empty DataFrame if none are usable."""
    if exif_df is None or exif_df.empty:
        return pd.DataFrame(columns=["GPSLatitude", "GPSLongitude"])

    if "GPSLatitude" not in exif_df.columns or "GPSLongitude" not in exif_df.columns:
        return pd.DataFrame(columns=["GPSLatitude", "GPSLongitude"])

    coords = exif_df[["GPSLatitude", "GPSLongitude"]].copy()
    coords["GPSLatitude"] = pd.to_numeric(coords["GPSLatitude"], errors="coerce")
    coords["GPSLongitude"] = pd.to_numeric(coords["GPSLongitude"], errors="coerce")
    coords = coords.dropna(subset=["GPSLatitude", "GPSLongitude"])

    return coords[valid_position_mask(coords["GPSLatitude"], coords["GPSLongitude"])]


def has_usable_coordinates(exif_df):
    return not get_usable_coordinates(exif_df).empty


def should_quarantine_location(exif_df):
    coords = get_usable_coordinates(exif_df)
    if coords.empty:
        return False

    distances = haversine_m(
        coords["GPSLatitude"],
        coords["GPSLongitude"],
        QUARANTINE_LAT,
        QUARANTINE_LON,
    )
    return bool((distances <= QUARANTINE_RADIUS_M).any())


def to_gray(img):
    img = np.asarray(img)

    if img.ndim == 3:
        base = img[..., :3].astype(np.float32)
        gray = 0.299 * base[..., 0] + 0.587 * base[..., 1] + 0.114 * base[..., 2]
    else:
        gray = img.astype(np.float32)

    if np.issubdtype(img.dtype, np.integer):
        gray = gray / np.iinfo(img.dtype).max * 255.0

    return gray


def edge_mean_gray(path, edge_fraction=GRAY_EDGE_FRACTION):
    img = tiff.imread(path)
    gray = to_gray(img)

    h, w = gray.shape
    bw = max(1, int(min(h, w) * edge_fraction))

    mask = np.zeros_like(gray, dtype=bool)
    mask[:bw, :] = True
    mask[-bw:, :] = True
    mask[:, :bw] = True
    mask[:, -bw:] = True

    return float(gray[mask].mean())


def check_gray_edge_quarantine(
    image_tifs,
    tar_name,
    n_images=GRAY_EDGE_SAMPLE_SIZE,
    min_edge_mean=GRAY_EDGE_MEAN_MIN,
):
    print("⚙ Running gray-edge quarantine check...")

    if not image_tifs:
        print("       No valid TIFFs found for gray-edge check; continuing.")
        return True, None, None

    sample = random.sample(image_tifs, min(n_images, len(image_tifs)))
    values = []
    for tif_path in sample:
        try:
            values.append(edge_mean_gray(tif_path))
        except Exception as e:
            print(f"       Failed gray-edge read for {tif_path.name}: {e}")

    if not values:
        print("       No readable TIFFs for gray-edge check; continuing.")
        return True, None, None

    edge_mean = sum(values) / len(values)
    print(
        f"       Edge mean grayscale: {edge_mean:.2f} "
        f"from {len(values)} image(s); threshold: {min_edge_mean}"
    )
    quarantine = min_edge_mean is not None and edge_mean < min_edge_mean

    log_path = source_dir / "edge_mean_grayscale_quarantine_checks.csv"
    write_header = not log_path.exists()
    try:
        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "logged_at",
                    "tar_name",
                    "n_images_used",
                    "edge_mean_grayscale",
                    "threshold_min",
                    "result",
                ])
            writer.writerow([
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                tar_name,
                len(values),
                round(edge_mean, 2),
                min_edge_mean,
                "quarantine" if quarantine else "ok",
            ])
    except Exception as e:
        print(f"       Could not write gray-edge log: {e}")

    if quarantine:
        return False, f"edge mean grayscale {edge_mean:.2f} < {min_edge_mean}", edge_mean

    return True, None, edge_mean


def extract_hitsmisses(extract_dir, output_file, tar_name):
    """Check hitsmisses.txt from the extracted TAR and write it to the outputs.

    Returns (ok, reason, quarantine directory).
    """
    start = time.time()
    print("⚙ Fetching hits and misses...")

    candidates = [
        p for p in _safe_rglob(extract_dir, "*.[tT][xX][tT]")
        if "hitsmisses.txt" in p.name.lower()
    ]
    if not candidates:
        print(f"       ⚠️ hitsmisses.txt not found in {tar_name}")
        return False, "hitsmisses.txt not found in TAR", QUARANTINE_DIRS["hitsmisses"]

    try:
        df = pd.read_csv(candidates[0], header=None)
        df = df.iloc[:, :2]
        df.columns = ['hits', 'misses']
    except Exception as e:
        reason = f"hitsmisses.txt unreadable ({e})"
        print(f"       🚨 {reason}; will quarantine")
        return False, reason, QUARANTINE_DIRS["hitsmisses"]

    df['minute'] = range(len(df))
    df['tar_source'] = tar_name

    if len(df) != REQUIRED_HITSMISSES_ROWS:
        reason = f"hitsmisses row count {len(df)} != {REQUIRED_HITSMISSES_ROWS}"
        print(f"       🚨 {reason}; will quarantine")
        return False, reason, QUARANTINE_DIRS["hitsmisses"]

    total_hits = df["hits"].sum()
    total_misses = df["misses"].sum()
    if total_hits > 0 and total_misses > total_hits * MAX_MISS_HIT_RATIO:
        reason = f"misses too high ({total_misses} > {MAX_MISS_HIT_RATIO:g}x {total_hits})"
        print(f"       🚨 {reason}; will quarantine")
        return False, reason, QUARANTINE_DIRS["raisingfactor"]

    # Written only after the checks passed.
    atomic_to_csv(df, output_file, index=False)
    print(f"       ✅ Done in {time.time() - start:.2f} seconds.")
    return True, None, None


def check_preview_class_distribution(preview_tifs, threshold=PREVIEW_BUBBLE_THRESHOLD):
    print("⚙ Running preview classification check...")

    preview_tifs = list(preview_tifs or [])
    if not preview_tifs:
        print("       ⚠️ No preview sample available.")
        return True, None  # Allow pipeline to continue

    pred_lab, pred_prob, unreadable = predict_images(preview_tifs, top_K=1)
    unreadable = set(unreadable)
    top1_classes = [
        class_names[idx] for i, idx in enumerate(pred_lab[:, 0]) if i not in unreadable
    ]
    if not top1_classes:
        print("       ⚠️ No readable image in the preview sample.")
        return True, None

    class_counts = pd.Series(top1_classes).value_counts(normalize=True)
    taxon_counts = (
        pd.Series([translate_label(cls) for cls in top1_classes]).value_counts(normalize=True)
    )
    print(f"       ✅ Preview of {len(top1_classes)} images, most common taxa: "
          f"{taxon_counts.head(8).round(2).to_dict()}")

    bubble_classes = [cls for cls in class_counts.index if 'bubbles' in cls.lower()]
    bubble_fraction = float(class_counts[bubble_classes].sum())

    if bubble_fraction > threshold:
        print(f"       🚨 'bubbles' classes exceed threshold ({threshold:.0%}): {bubble_fraction:.2%}")
        return False, f"bubbles {bubble_fraction:.0%} > {threshold:.0%} in preview"

    return True, None


def quarantine_tar(tar_file, target_dir, reason, tar_name, status_log):
    """Move a TAR to a quarantine folder. Returns False when the move failed."""
    target_dir = Path(target_dir)
    quarantine_target = target_dir / tar_file.name
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        if tar_file.exists():
            if quarantine_target.exists():
                quarantine_target.unlink()
            shutil.move(str(tar_file), str(quarantine_target))
    except Exception as mv_err:
        status_log.append(f"Quarantine move to {target_dir.name} failed: {mv_err}")
        print(f"❌ Could not move {tar_file.name} to {target_dir.name}: {mv_err}")
        return False

    status_log.append(f"Moved to {target_dir.name}: {reason}")
    print(f"🚨 Quarantined {tar_file.name} → {target_dir.name}: {reason}")
    log_quarantine(tar_name, target_dir, reason)
    remove_partial_outputs(tar_name, status_log)
    return True


# =============================================================================
# TAR HANDLING
# =============================================================================
def should_copy_tar(tar_file):
    """Copy the TAR to the work folder only when that folder is on another filesystem."""
    if COPY_TAR_MODE in {"true", "1", "yes", "always"}:
        copy = True
    elif COPY_TAR_MODE in {"false", "0", "no", "never"}:
        copy = False
    else:
        try:
            copy = os.stat(tar_file).st_dev != os.stat(paths['tarred']).st_dev
        except Exception:
            copy = True

    if USING_LOCAL_SCRATCH:
        # Room needed on the local disk: the extracted files (+ the TAR copy), plus 1 GB.
        tar_gb = os.path.getsize(tar_file) / 1e9
        free_gb = _free_gb(work_dir)
        if free_gb < tar_gb + 1:
            raise RuntimeError(
                f"Local scratch is full: {free_gb:.1f} GB free in {work_dir}, "
                f"{tar_gb + 1:.1f} GB needed for {Path(tar_file).name}"
            )
        if copy and free_gb < 2 * tar_gb + 1:
            print(f"       ⚠️ Local scratch has {free_gb:.1f} GB free: TAR is read from the share "
                  "(not copied), files are extracted locally.")
            copy = False

    return copy


def extract_tar(tar_path, extract_to):
    start_time = time.time()
    print(f"⚙ Untarring {tar_path.name}...")
    with tarfile.open(tar_path) as tar:
        tar.extractall(path=extract_to)
    elapsed_time = time.time() - start_time
    print(f"       ✅ Done in {elapsed_time:.2f} seconds.")
    return elapsed_time


def copy_background_tif(all_tifs, dest_path):
    start = time.time()
    print("⚙ Copying Background..")
    background = next((p for p in all_tifs if p.name == "Background.tif"), None)
    if background is None:
        print("       ⚠️ Background.tif not found")
        return
    if not dest_path.exists():
        tmp = _tmp_path(dest_path)
        shutil.copy(background, tmp)
        os.replace(tmp, dest_path)
    print(f"       ✅ Done in {time.time() - start:.2f} seconds.")


def get_preview_sample_tifs(image_tifs, n=PREVIEW_SAMPLE_N):
    if not image_tifs:
        print("       ⚠️ No valid preview TIFFs found")
        return []
    if len(image_tifs) <= n:
        return list(image_tifs)
    return random.sample(image_tifs, n)


# =============================================================================
# EXIF
# =============================================================================
def parse_exif_datetime_series(series):
    parsed = pd.to_datetime(series, format="%Y:%m:%d %H:%M:%S", errors="coerce")

    mask = parsed.isna() & series.notna()
    if mask.any():
        parsed_tz = pd.to_datetime(
            series.loc[mask],
            format="%Y:%m:%d %H:%M:%S%z",
            errors="coerce",
            utc=True
        )
        if getattr(parsed_tz.dt, "tz", None) is not None:
            parsed_tz = parsed_tz.dt.tz_localize(None)
        parsed.loc[mask] = parsed_tz

    return parsed


EXIF_TAGS = [
    "-GPSLatitude",
    "-GPSLongitude",
    "-FileModifyDate",
    "-DateTimeOriginal",
    "-CreateDate",
    "-ModifyDate",
]


def _exiftool_base_args(exiftool_cmd):
    return [
        exiftool_cmd,
        "-j",            # JSON output
        "-n",            # numeric values (e.g., GPS as decimals)
        "-api", "QuickTimeUTC",
        "-api", "ExifToolVersion=12.31",
    ] + EXIF_TAGS


def _parse_exiftool_json(stdout_text):
    return json.loads(stdout_text) if stdout_text and stdout_text.strip() else []


def _exiftool_chunk(exiftool_cmd, files, tmp_dir, chunk_idx):
    """One ExifTool process for a list of files (passed through an argument file).

    The JSON output is used even when ExifTool exits with an error code, because one
    unreadable file is enough for that. Returns (rows, messages).
    """
    messages = []
    argfile = Path(tmp_dir) / f"exif_args_{chunk_idx}.txt"
    argfile.write_text("\n".join(files) + "\n", encoding="utf-8")

    result = subprocess.run(
        _exiftool_base_args(exiftool_cmd) + ["-@", str(argfile)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    try:
        rows = _parse_exiftool_json(result.stdout)
        if result.returncode != 0:
            first_lines = "; ".join(result.stderr.strip().splitlines()[:3])
            messages.append(f"ExifTool reported problems (part {chunk_idx}): {first_lines}")
        return rows, messages
    except json.JSONDecodeError:
        messages.append(
            f"ExifTool output unreadable (part {chunk_idx}): "
            f"{'; '.join(result.stderr.strip().splitlines()[:3])} -> retrying in batches of 200"
        )

    # Fallback: small batches on the command line, as in older versions.
    rows = []
    for start in range(0, len(files), 200):
        batch = files[start:start + 200]
        try:
            result = subprocess.run(
                _exiftool_base_args(exiftool_cmd) + batch,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
            )
            rows.extend(_parse_exiftool_json(result.stdout))
        except Exception as e:
            messages.append(f"ExifTool batch at file {start} failed: {e}")
    return rows, messages


def extract_exif_metadata(image_tifs, tar_source):
    print(f"⚙ Extracting EXIF metadata ({EXIFTOOL_WORKERS} ExifTool process(es))...")
    exiftool_cmd = str(exiftool_path)
    exiftool_on_path = shutil.which(exiftool_cmd)
    if exiftool_on_path:
        exiftool_cmd = exiftool_on_path
    elif not Path(exiftool_cmd).exists():
        raise FileNotFoundError(
            f"ExifTool executable not found: {exiftool_cmd}. "
            f"Install ExifTool or set paths.exiftool_path in {PREDICT_CONFIG_PATH.name}."
        )

    files = [str(p) for p in image_tifs if _basename(p) not in IGNORED_TIF_NAMES]
    if not files:
        print("       ⚠️ No valid TIFF files for EXIF extraction.")
        return pd.DataFrame()

    start_time = time.time()
    n_parts = EXIFTOOL_WORKERS if len(files) >= 1000 else 1
    part_size = -(-len(files) // n_parts)  # ceil
    parts = [files[i:i + part_size] for i in range(0, len(files), part_size)]

    all_rows = []
    with tempfile.TemporaryDirectory(prefix="pi10_exif_") as tmp_dir:
        with ThreadPoolExecutor(max_workers=len(parts)) as executor:
            results = list(executor.map(
                lambda item: _exiftool_chunk(exiftool_cmd, item[1], tmp_dir, item[0]),
                enumerate(parts),
            ))
    for rows, messages in results:
        all_rows.extend(rows)
        for message in messages:
            print(f"       ⚠️ {message}")

    elapsed = time.time() - start_time
    print(f"       ✅ Done in {elapsed:.2f} seconds ({len(all_rows)} rows)")
    if len(all_rows) < len(files):
        print(f"       ⚠️ {len(files) - len(all_rows)} image(s) without EXIF row "
              "(they cannot be assigned to a minute).")

    df = pd.DataFrame(all_rows)
    if df.empty:
        return df

    df["tar_source"] = tar_source
    if "SourceFile" in df.columns:
        df["tif_name"] = df["SourceFile"].apply(_basename)
    if "tif_name" in df.columns:
        df = df[~df["tif_name"].isin(IGNORED_TIF_NAMES)].copy()

    return df


def write_exif_csv(df, tar_name, output_dir):
    if df is None or df.empty:
        raise ValueError(f"No EXIF metadata rows available for {tar_name}")

    if "tif_name" not in df.columns and "SourceFile" in df.columns:
        df["tif_name"] = df["SourceFile"].apply(_basename)
    if "tif_name" in df.columns:
        df = df[~df["tif_name"].isin(IGNORED_TIF_NAMES)].copy()

    time_keys = ["DateTimeOriginal", "FileModifyDate", "CreateDate", "ModifyDate"]
    cols = []
    if "SourceFile" in df.columns:
        cols.append("SourceFile")
    cols.append("tif_name")
    for c in ["GPSLatitude", "GPSLongitude"] + time_keys:
        if c in df.columns:
            cols.append(c)

    atomic_to_csv(df[cols], Path(output_dir) / f"{tar_name}_gpstag.csv", index=False)


# =============================================================================
# CLASSIFICATION + MORPHOLOGY
# =============================================================================
# --- Batched prediction -------------------------------------------------------
# planktonclass' predict() gives the GPU one image (10 crops) per step and prepares
# the images in a single thread. Here the same preparation (the package's own
# load_image / augment / resize_im / preprocess_batch) runs in several threads and
# the GPU gets many images per step. Output handling is the same as in predict().
try:
    from tensorflow.keras.utils import Sequence as _KerasSequence
    from planktonclass.data_utils import (
        load_image as _plk_load_image,
        augment as _plk_augment,
        resize_im as _plk_resize_im,
        preprocess_batch as _plk_preprocess_batch,
        k_crop_data_sequence as _plk_crop_sequence,
    )
    _BATCHED_IMPORT_ERROR = None
except Exception as _import_error:  # other package version: use predict() instead
    _KerasSequence = object
    _BATCHED_IMPORT_ERROR = _import_error

BATCHED_PREDICTION_OK = BATCHED_PREDICTION and _BATCHED_IMPORT_ERROR is None
if BATCHED_PREDICTION and _BATCHED_IMPORT_ERROR is not None:
    print(f"⚠️ Batched prediction not available ({_BATCHED_IMPORT_ERROR}); "
          "using planktonclass predict().")

_PREDICTION_THREADS = (
    ThreadPoolExecutor(max_workers=PREDICTION_WORKERS, thread_name_prefix="pi10-prep")
    if BATCHED_PREDICTION_OK else None
)
_AUG_LOCK = threading.Lock()      # numpy's global random state is shared by all threads
_LOADER_CHECKED = False


def _image_seed(path):
    """Fixed seed per image (from its file name): the same crops in every run."""
    return zlib.crc32(_basename(path).encode("utf-8")) & 0xFFFFFFFF


def _prepare_image_crops(path, crop_number):
    """What planktonclass' k_crop_data_sequence does for one image (crop_mode 'random').

    Returns a float32 array (crop_number, size, size, 3), ready for the model.
    """
    im_size = conf["model"]["image_size"]
    aug_params = conf["augmentation"]["val_mode"]

    im = _plk_load_image(path, filemode="local")
    crops = []
    with _AUG_LOCK:
        np.random.seed(_image_seed(path))
        for _ in range(crop_number):
            if aug_params:
                crops.append(_plk_augment(im, params=aug_params))
            else:
                crops.append(np.copy(im))
    crops = [_plk_resize_im(crop, height=im_size, width=im_size) for crop in crops]
    return _plk_preprocess_batch(
        batch=crops,
        mean_RGB=conf["dataset"]["mean_RGB"],
        std_RGB=conf["dataset"]["std_RGB"],
        mode=conf["model"]["preprocess_mode"],
    )


class BatchedCropSequence(_KerasSequence):
    """Batches of (images_per_batch x crop_number) crops, prepared ahead by threads.

    Every batch has the same size (the last one is filled up with copies of its last
    image; those extra rows are dropped after the prediction). Unreadable images are
    replaced by zeros and listed in `failed`.
    """

    def __init__(self, inputs, crop_number, images_per_batch, executor, lookahead):
        try:
            super().__init__()
        except Exception:
            pass
        self.inputs = list(inputs)
        self.crop_number = crop_number
        self.images_per_batch = images_per_batch
        self.failed = {}            # image index -> error text
        self._executor = executor
        self._lookahead = max(1, lookahead)
        self._futures = {}
        self._lock = threading.Lock()

    def __len__(self):
        return -(-len(self.inputs) // self.images_per_batch)

    def _build_batch(self, idx):
        start = idx * self.images_per_batch
        stop = min(start + self.images_per_batch, len(self.inputs))
        parts = []
        for i in range(start, stop):
            try:
                parts.append(_prepare_image_crops(self.inputs[i], self.crop_number))
            except Exception as e:
                self.failed[i] = str(e)
                parts.append(None)

        template = next((part for part in parts if part is not None), None)
        if template is None:
            size = conf["model"]["image_size"]
            template = np.zeros((self.crop_number, size, size, 3), dtype=np.float32)
        parts = [np.zeros_like(template) if part is None else part for part in parts]
        while len(parts) < self.images_per_batch:
            parts.append(parts[-1])
        return np.concatenate(parts, axis=0)

    def __getitem__(self, idx):
        n_batches = len(self)
        if idx < 0:
            idx += n_batches
        with self._lock:
            for j in range(idx, min(idx + 1 + self._lookahead, n_batches)):
                if j not in self._futures:
                    self._futures[j] = self._executor.submit(self._build_batch, j)
            future = self._futures[idx]
            # Older batches are not needed again.
            for j in [k for k in self._futures if k < idx - 2]:
                del self._futures[j]
        return future.result()

    def close(self):
        with self._lock:
            for future in self._futures.values():
                future.cancel()
            self._futures.clear()


def _batched_loader_matches_package(files):
    """Compare this loader with planktonclass' own sequence on a few images."""
    checked = 0
    for path in files[:20]:
        try:
            mine = _prepare_image_crops(path, PREDICTION_CROPS)
        except Exception:
            continue  # unreadable image, try the next one
        reference_sequence = _plk_crop_sequence(
            inputs=[path],
            im_size=conf["model"]["image_size"],
            mean_RGB=conf["dataset"]["mean_RGB"],
            std_RGB=conf["dataset"]["std_RGB"],
            preprocess_mode=conf["model"]["preprocess_mode"],
            aug_params=conf["augmentation"]["val_mode"],
            crop_mode="random",
            crop_number=PREDICTION_CROPS,
            filemode="local",
        )
        with _AUG_LOCK:
            np.random.seed(_image_seed(path))
            reference = np.asarray(reference_sequence[0])
        if mine.shape != reference.shape or not np.array_equal(mine, reference):
            return False
        checked += 1
        if checked >= 3:
            break
    return checked > 0


def _predict_batched(files, top_K):
    sequence = BatchedCropSequence(
        files, PREDICTION_CROPS, PREDICTION_IMAGES_PER_BATCH,
        executor=_PREDICTION_THREADS, lookahead=PREDICTION_WORKERS + 1,
    )
    try:
        # Not model.predict(sequence): Keras never frees the sequence of a predict() call,
        # which cost ~100 MB per TAR until the server ran out of memory.
        output = np.concatenate(
            [np.asarray(model.predict_on_batch(sequence[i])) for i in range(len(sequence))]
        )
    finally:
        sequence.close()

    n_images = len(files)
    expected_rows = len(sequence) * PREDICTION_IMAGES_PER_BATCH * PREDICTION_CROPS
    if output.ndim != 2 or output.shape[0] != expected_rows:
        raise RuntimeError(
            f"unexpected model output shape {output.shape} (expected {expected_rows} rows)"
        )

    # Same as planktonclass predict(): mean over the crops, then the top-k classes.
    output = output[: n_images * PREDICTION_CROPS]
    output = output.reshape(n_images, PREDICTION_CROPS, output.shape[-1])
    output = np.mean(output, axis=1)
    lab = np.argsort(output, axis=1)[:, ::-1]
    lab = lab[:, :top_K]
    prob = output[np.repeat(np.arange(len(lab)), lab.shape[1]), lab.flatten()].reshape(lab.shape)
    return lab, prob, sequence.failed


def predict_images(files, top_K):
    """Predict a list of images. Returns (labels, probabilities, unreadable {index: error})."""
    global BATCHED_PREDICTION_OK, _LOADER_CHECKED
    files = list(files)

    if BATCHED_PREDICTION_OK and not _LOADER_CHECKED:
        _LOADER_CHECKED = True
        try:
            same = _batched_loader_matches_package(files)
        except Exception as e:
            same = False
            print(f"       ⚠️ Batched loader check failed: {type(e).__name__}: {e}")
        if same:
            print(f"       ✅ Batched loader gives the same crops as planktonclass "
                  f"({PREDICTION_IMAGES_PER_BATCH} images x {PREDICTION_CROPS} crops per GPU step, "
                  f"{PREDICTION_WORKERS} threads).")
        else:
            BATCHED_PREDICTION_OK = False
            print("⚠️ Batched loader does not reproduce the planktonclass crops: "
                  "using planktonclass predict() for this run.")

    if BATCHED_PREDICTION_OK:
        try:
            return _predict_batched(files, top_K)
        except Exception as e:
            BATCHED_PREDICTION_OK = False
            print(f"⚠️ Batched prediction failed ({type(e).__name__}: {e}); "
                  "using planktonclass predict() from now on.")
            report_problem("batched prediction", f"{type(e).__name__}: {e}", None, traceback.format_exc())

    pred_lab, pred_prob = predict(
        model, files, conf, top_K=top_K, crop_num=PREDICTION_CROPS, filemode='local'
    )
    return pred_lab, pred_prob, {}


def run_prediction(image_tifs, extract_dir, json_path):
    """Predict all images and save the JSON immediately."""
    start_time = time.time()
    how = "batched" if BATCHED_PREDICTION_OK else "planktonclass predict()"
    print(f"⚙ Predicting {len(image_tifs)} TIFF files ({how})")

    pred_lab, pred_prob, unreadable = predict_images(image_tifs, top_K=PREDICTION_TOP_K)

    results_json = []
    for i, path in enumerate(image_tifs):
        if i in unreadable:
            continue
        results_json.append({
            "filepath": str(path.relative_to(extract_dir)),
            f"top{PREDICTION_TOP_K}_labels": [class_names[pred_lab[i, j]] for j in range(PREDICTION_TOP_K)],
            f"top{PREDICTION_TOP_K}_probs": [float(pred_prob[i, j]) for j in range(PREDICTION_TOP_K)],
        })
    if unreadable:
        first = next(iter(unreadable.values()))
        print(f"       ❌ {len(unreadable)} unreadable image(s) left out of the predictions; "
              f"first: {str(first).strip()[:200]}")
    if not results_json:
        raise RuntimeError("No image could be predicted")

    atomic_write_json(results_json, json_path, indent=2)
    elapsed_time = time.time() - start_time
    print(f"       ✅ Predictions saved in {elapsed_time / 60:.1f} min "
          f"({len(image_tifs) / max(elapsed_time, 1e-9):.0f} images/s, {json_path.name}).")


MORPHOLOGY_CHUNK = 64


def start_morphology(image_tifs, extract_dir):
    """Hand all images to the worker processes; they work while the GPU predicts."""
    global MORPH_POOL
    tasks = [(str(p), str(p.relative_to(extract_dir))) for p in image_tifs]
    job = {"tasks": tasks, "futures": None, "start": time.time()}
    if MORPH_POOL is not None:
        try:
            job["futures"] = [
                MORPH_POOL.submit(_morphology_chunk, tasks[i:i + MORPHOLOGY_CHUNK])
                for i in range(0, len(tasks), MORPHOLOGY_CHUNK)
            ]
            print(f"⚙ Morphology for {len(tasks)} TIFFs started in the background "
                  f"({MORPHOLOGY_WORKERS} worker process(es)).")
        except Exception as e:
            # e.g. a worker process was killed earlier: work without the pool from now on.
            print(f"       ⚠️ Worker processes not usable ({type(e).__name__}: {e}); "
                  "morphology runs in one process from now on.")
            job["futures"] = None
            try:
                MORPH_POOL.shutdown(wait=False)
            except Exception:
                pass
            MORPH_POOL = None
    return job


def cancel_morphology(job):
    if job and job.get("futures"):
        for future in job["futures"]:
            future.cancel()


def finish_morphology(job, csv_path):
    """Collect the morphology results (or compute them here without worker processes)."""
    global MORPH_POOL
    tasks = job["tasks"]
    outcomes = []

    if job.get("futures"):
        try:
            for future in job["futures"]:
                outcomes.extend(future.result())
        except Exception as e:
            # e.g. a worker process was killed; finish the rest in this process.
            print(f"       ⚠️ Worker processes stopped ({type(e).__name__}: {e}); "
                  "continuing in one process.")
            cancel_morphology(job)
            try:
                MORPH_POOL.shutdown(wait=False)
            except Exception:
                pass
            MORPH_POOL = None

    remaining = tasks[len(outcomes):]
    if remaining:
        print(f"⚙ Extracting morphology for {len(remaining)} TIFFs (1 process)...")
        outcomes.extend(_morphology_task(task) for task in remaining)

    results_csv = [props for props, _ in outcomes if props is not None]
    errors = [error for _, error in outcomes if error]
    if errors:
        print(f"       ❌ Morphology failed for {len(errors)} image(s); first: {errors[0]}")

    if not results_csv:
        raise RuntimeError("No morphology results for any image")

    atomic_to_csv(pd.DataFrame(results_csv), csv_path, index=False)
    print(f"       ✅ Morphology saved ({csv_path.name}), "
          f"{(time.time() - job['start']) / 60:.1f} min after it was started.")


def run_morphology(image_tifs, extract_dir, csv_path):
    """Morphology on its own (used by tests and when nothing else has to run)."""
    finish_morphology(start_morphology(image_tifs, extract_dir), csv_path)


def generate_topspecies_csv(json_path, decimals=6):
    print("⚙ Generating top species CSV")

    json_path = Path(json_path)
    with open(json_path, "r") as f:
        data_list = json.load(f)

    if not isinstance(data_list, list) or not data_list:
        raise ValueError(f"Prediction JSON is empty or invalid: {json_path.name}")

    k = PREDICTION_TOP_K

    def species_col(rank):
        return "top_species" if rank == 1 else f"top_species_t{rank}"

    def confidence_col(rank):
        return "confidence" if rank == 1 else f"confidence_t{rank}"

    rows = []
    skipped = 0
    for entry in data_list:
        if not isinstance(entry, dict):
            continue

        filepath = entry.get("filepath", "")
        labels, probs = parse_prediction_lists(entry)

        # Raw top-1 … top-k predictions; no _AI99 rules here.
        if (not filepath or len(labels) < k or len(probs) < k
                or any(prob is None for prob in probs[:k])):
            skipped += 1
            continue

        row = {"filename": _basename(filepath)}
        for rank in range(1, k + 1):
            row[species_col(rank)] = str(labels[rank - 1]).strip()
            row[confidence_col(rank)] = float(probs[rank - 1])
        row["model"] = ""
        rows.append(row)

    if skipped:
        print(f"       ⚠️ {skipped} prediction(s) skipped (fewer than top-{k} values).")
    if not rows:
        raise ValueError(f"No valid top-{k} predictions in {json_path.name}")

    columns = ["filename"]
    for rank in range(1, k + 1):
        columns += [species_col(rank), confidence_col(rank)]
    columns.append("model")
    df = pd.DataFrame(rows, columns=columns)

    # Store the active model identifier in the first data row only.
    df.loc[df.index[0], "model"] = TIMESTAMP

    output_path = json_path.with_name(
        json_path.name.replace("_predictions_relative.json", "_topspecies.csv")
    )
    atomic_to_csv(df, output_path, index=False, float_format=f"%.{decimals}f")
    print(f"       ✅ Regenerated {output_path.name}")


# =============================================================================
# EXPORT BY TAXON (validation subsets)
# =============================================================================
def unique_flattened_destination(dest_dir, src_name):
    src_name = Path(src_name).name
    candidate = dest_dir / src_name
    if not candidate.exists():
        return candidate

    stem = Path(src_name).stem
    suffix = Path(src_name).suffix
    counter = 2
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def export_images_by_top1_taxon(
    extract_dir,
    json_path,
    tar_name,
    export_root,
    high_gap_margin=PREVIEW_HIGH_GAP_MARGIN,
    high_gap_limit=PREVIEW_HIGH_GAP_LIMIT,
    low_gap_limit=PREVIEW_LOW_GAP_LIMIT,
):
    """Copy a capped sample per translated top-1 taxon into high-gap / low-gap folders.

    High-gap = the summed probability of the top-1 TAXON minus that of the best other
    taxon is at least high_gap_margin (clusters of the same taxon are added together).
    """
    print("⚙ Exporting classified images by taxon (high-gap / low-gap preview buckets)...")

    json_path = Path(json_path)
    extract_dir = Path(extract_dir)
    export_root = Path(export_root)

    with open(json_path, "r") as f:
        data = json.load(f)
    data = [entry for entry in data if isinstance(entry, dict)]

    tar_export_dir = export_root / tar_name
    if tar_export_dir.exists():
        shutil.rmtree(tar_export_dir)
    tar_export_dir.mkdir(parents=True, exist_ok=True)

    prepared_entries = []
    missing = 0

    for entry in data:
        rel_path = entry.get("filepath", "")
        labels, probs = parse_prediction_lists(entry)
        if not labels:
            continue

        original_top1 = str(labels[0]).strip()
        translated_top1 = translate_label(original_top1)
        top1 = sanitize_taxon_name(translated_top1)
        top2 = sanitize_taxon_name(labels[1]) if len(labels) > 1 else None
        top1_prob = probs[0] if len(probs) > 0 else None
        top2_prob = probs[1] if len(probs) > 1 else 0.0
        raw_margin = (
            float(top1_prob) - float(top2_prob or 0.0) if top1_prob is not None else None
        )

        taxon_prob, second_taxon, second_taxon_prob, taxon_margin = taxon_level_margin(labels, probs)
        if taxon_margin is not None and taxon_margin >= high_gap_margin:
            bucket, folder_suffix, bucket_limit = "highgap", PREVIEW_HIGH_GAP_SUFFIX, high_gap_limit
        else:
            bucket, folder_suffix, bucket_limit = "lowgap", PREVIEW_LOW_GAP_SUFFIX, low_gap_limit

        src = extract_dir / rel_path
        if not src.exists():
            missing += 1
            continue

        prepared_entries.append({
            "src": src,
            "top1": top1,
            "original_top1": original_top1,
            "translated_top1": translated_top1,
            "top2": top2,
            "top1_prob": top1_prob,
            "top2_prob": top2_prob,
            "margin": raw_margin,
            "taxon_prob": taxon_prob,
            "second_taxon": second_taxon,
            "second_taxon_prob": second_taxon_prob,
            "taxon_margin": taxon_margin,
            "bucket": bucket,
            "folder_suffix": folder_suffix,
            "bucket_limit": bucket_limit,
        })

    grouped = {}
    for item in prepared_entries:
        grouped.setdefault((item["top1"], item["bucket"]), []).append(item)

    selected = []
    skipped_limit = 0
    for (taxon, bucket), entries in grouped.items():
        rng = random.Random(f"{tar_name}|{taxon}|{bucket}")
        rng.shuffle(entries)
        limit = entries[0]["bucket_limit"] if entries else 0
        selected.extend(entries[:limit])
        skipped_limit += max(0, len(entries) - limit)

    copied = 0
    highgap_copied = 0
    lowgap_copied = 0
    taxa_counts = {}
    validation_rows = []

    for item in selected:
        folder_name = f'{item["top1"]}{item["folder_suffix"]}'
        dest_dir = tar_export_dir / folder_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = unique_flattened_destination(dest_dir, item["src"].name)
        shutil.copy2(item["src"], dest)

        copied += 1
        taxa_counts[item["top1"]] = taxa_counts.get(item["top1"], 0) + 1
        if item["bucket"] == "highgap":
            highgap_copied += 1
        else:
            lowgap_copied += 1

        validation_rows.append({
            "image": dest.name,
            "label": item["top1"],
            "original_label": item["original_top1"],
            "translated_label": item["translated_top1"],
            "user": VALIDATION_USER,
            "subset": item["bucket"],
            "folder": folder_name,
            "top1_prob": item["top1_prob"],
            "top2_prob": item["top2_prob"],
            "margin_top1_top2": item["margin"],
            "top2_label": item["top2"],
            "taxon_prob": item["taxon_prob"],
            "second_taxon": item["second_taxon"],
            "second_taxon_prob": item["second_taxon_prob"],
            "margin_taxon": item["taxon_margin"],
        })

    validation_csv = tar_export_dir / f"{tar_name}{VALIDATION_OUTPUT_SUFFIX}"
    validation_df = pd.DataFrame(
        validation_rows,
        columns=[
            "image",
            "label",
            "original_label",
            "translated_label",
            "user",
            "subset",
            "folder",
            "top1_prob",
            "top2_prob",
            "margin_top1_top2",
            "top2_label",
            # new in V7: taxon-level values, used for the high-gap / low-gap decision
            "taxon_prob",
            "second_taxon",
            "second_taxon_prob",
            "margin_taxon",
        ],
    )
    validation_df.to_csv(validation_csv, index=False)

    print(f"       ✅ Copied {copied} images into {len(taxa_counts)} taxa")
    print(
        f"       ✅ High-gap: {highgap_copied} copied (limit {high_gap_limit}/taxon, "
        f"taxon margin ≥ {high_gap_margin:.3f})"
    )
    print(f"       ✅ Low-gap: {lowgap_copied} copied (limit {low_gap_limit}/taxon)")
    print(f"       ✅ Wrote validation CSV: {validation_csv.name} ({len(validation_df)} rows)")
    if missing:
        print(f"       ⚠️ Missing source files during taxon export: {missing}")
    if skipped_limit:
        print("       ⚠️ Skipped "
              f"{skipped_limit} images due to per-taxon bucket caps "
              f"({high_gap_limit} high-gap / {low_gap_limit} low-gap)")

    return {
        "copied": copied,
        "missing": missing,
        "taxa": len(taxa_counts),
        "highgap_copied": highgap_copied,
        "lowgap_copied": lowgap_copied,
        "skipped_limit": skipped_limit,
        "validation_csv": str(validation_csv),
    }


# =============================================================================
# PER-MINUTE BIO METRICS
# =============================================================================
def _tar_start_time(tar_name):
    """Start time from a TAR name such as 20260702-0950."""
    match = re.match(r"^(\d{8})\D?(\d{4})", str(tar_name))
    if not match:
        return None
    try:
        return pd.Timestamp(datetime.datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M"))
    except ValueError:
        return None


def assign_minutes_by_time(capture_dt, n_minutes, tar_name):
    """Minute index (0 … n_minutes-1) of every image from its capture time.

    The time reference that puts most images inside the minutes of hitsmisses.txt
    is used (at least MINUTE_FIT_MIN of them; with equal fit, in this order):
      1. the start time in the TAR name (clock minutes),
      2. the same, shifted by whole hours (camera clock in another time zone),
      3. the capture time of the first image,
      4. the same, ignoring the earliest 0.5 % of the images (stray timestamps).
    If none fits that well, the best one is still used when at least MINUTE_FIT_LOOSE
    of the images fit (method "<name>_loose"); images outside the range are counted
    in the first / last minute.

    Returns (minute Series aligned with capture_dt, or None when no reference fits;
    info dict for the QC log). Images without a timestamp get no minute.
    """
    info = {
        "method": "none",
        "t0": "",
        "n_images": int(len(capture_dt)),
        "n_no_timestamp": int(capture_dt.isna().sum()),
        "n_outside": 0,
    }
    timed = capture_dt.notna()
    if not timed.any():
        return None, info
    t = capture_dt[timed]

    candidates = []
    t0_name = _tar_start_time(tar_name)
    if t0_name is not None:
        candidates.append(("tar_name", t0_name))
        centre = t0_name + pd.Timedelta(minutes=n_minutes / 2)
        shift_hours = int(round((t.median() - centre).total_seconds() / 3600.0))
        if shift_hours != 0 and abs(shift_hours) <= MAX_TIMEZONE_SHIFT_HOURS:
            candidates.append(
                (f"tar_name{shift_hours:+d}h", t0_name + pd.Timedelta(hours=shift_hours))
            )
    candidates.append(("first_image", t.min()))
    candidates.append(("first_image_robust", t.quantile(0.005, interpolation="lower")))

    def minute_index(t0):
        index = np.floor((t - t0).dt.total_seconds() / 60.0)
        inside = (index >= 0) & (index < n_minutes)
        return index, inside

    # Best-fitting reference; with equal fit the order above decides.
    fits = [(method, t0, float(minute_index(t0)[1].mean())) for method, t0 in candidates]
    best_fit = max(fit for _, _, fit in fits)
    method, t0 = next((m, t0) for m, t0, fit in fits if fit >= best_fit - 1e-12)
    if best_fit >= MINUTE_FIT_MIN:
        chosen = (method, t0)
    elif best_fit >= MINUTE_FIT_LOOSE:
        # e.g. a TAR that runs a little longer than the minutes in hitsmisses.txt:
        # images outside are put in the first / last minute.
        chosen = (f"{method}_loose", t0)
    else:
        return None, info

    method, t0 = chosen
    index, inside = minute_index(t0)
    minute = pd.Series(np.nan, index=capture_dt.index, dtype="float64")
    minute.loc[timed] = index.clip(0, n_minutes - 1)
    info.update({
        "method": method,
        "t0": pd.Timestamp(t0).strftime("%Y-%m-%d %H:%M:%S"),
        "n_outside": int((~inside).sum()),
    })
    return minute, info


def log_per_minute_metrics(tar_name, json_output, hits_file, exif_df, out_dir, num_images):
    # --- 0) Load hits/misses ---
    df_hits = pd.read_csv(hits_file)
    if "hits" not in df_hits.columns or "misses" not in df_hits.columns:
        df_hits = pd.read_csv(hits_file, header=None).iloc[:, :2]
        df_hits.columns = ["hits", "misses"]

    df_hits["tar_source"] = tar_name
    if "minute" not in df_hits.columns:
        df_hits["minute"] = range(len(df_hits))
    df_hits["total_images_in_tar"] = num_images

    minute_values = [int(m) for m in df_hits["minute"]]
    max_minute = max(minute_values)
    n_minutes = max_minute + 1

    # --- 1) Minute of every image, from its capture time ---
    lat_by_minute, lon_by_minute = {}, {}
    name_to_minute = {}
    info = {"method": "no_exif", "n_images": 0}

    if exif_df is not None and not exif_df.empty:
        df_exif = exif_df.copy()
        if "tif_name" not in df_exif.columns and "SourceFile" in df_exif.columns:
            df_exif["tif_name"] = df_exif["SourceFile"].apply(_basename)
        if "tif_name" in df_exif.columns:
            df_exif = df_exif[~df_exif["tif_name"].isin(IGNORED_TIF_NAMES)].copy()

        ts_cols = [
            c for c in ["DateTimeOriginal", "FileModifyDate", "CreateDate", "ModifyDate"]
            if c in df_exif.columns
        ]
        capture = pd.Series(pd.NaT, index=df_exif.index, dtype="datetime64[ns]")
        for col in ts_cols:
            parsed = parse_exif_datetime_series(df_exif[col].astype("object"))
            capture = capture.fillna(parsed)
        df_exif["capture_dt"] = capture
        df_exif = df_exif.sort_values("capture_dt", na_position="last").reset_index(drop=True)

        minute, info = assign_minutes_by_time(df_exif["capture_dt"], n_minutes, tar_name)
        if minute is None:
            # Last resort (no usable timestamps): equal image counts per minute, as before V7.
            n = len(df_exif)
            rows_per_min = max(1, n // n_minutes)
            minute = pd.Series(
                np.clip(np.arange(n) // rows_per_min, 0, max_minute), index=df_exif.index, dtype="float64"
            )
            info["method"] = "equal_count"
            print("       ⚠️ Capture times do not fit the TAR: minutes assigned by equal image "
                  "counts (see minute_assignment log).")
        df_exif["minute"] = minute

        for c in ["GPSLatitude", "GPSLongitude"]:
            if c in df_exif.columns:
                df_exif[c] = pd.to_numeric(df_exif[c], errors="coerce")
        if {"GPSLatitude", "GPSLongitude"} <= set(df_exif.columns):
            # 0,0 = no GPS fix: not used for the position of a minute.
            no_fix = ~valid_position_mask(df_exif["GPSLatitude"], df_exif["GPSLongitude"])
            df_exif.loc[no_fix, ["GPSLatitude", "GPSLongitude"]] = np.nan
            coords_df = (
                df_exif.dropna(subset=["GPSLatitude", "GPSLongitude", "minute"])
                .groupby("minute")[["GPSLatitude", "GPSLongitude"]]
                .median()
            )
            lat_by_minute = {int(m): v for m, v in coords_df["GPSLatitude"].items()}
            lon_by_minute = {int(m): v for m, v in coords_df["GPSLongitude"].items()}

        if "tif_name" in df_exif.columns:
            assigned = df_exif.dropna(subset=["minute"]).drop_duplicates("tif_name")
            name_to_minute = {
                name: int(m) for name, m in zip(assigned["tif_name"], assigned["minute"])
            }

    images_per_minute = Counter(name_to_minute.values())
    images_list = [images_per_minute.get(m, 0) for m in minute_values]
    hits_list = [int(v) if pd.notna(v) else 0 for v in pd.to_numeric(df_hits["hits"], errors="coerce")]
    print(f"       Minutes by '{info.get('method')}': images/min {images_list}; hits/min {hits_list}")
    if info.get("n_no_timestamp") and info.get("method") != "equal_count":
        print(f"       ⚠️ {info['n_no_timestamp']} image(s) without capture time are not counted.")
    if info.get("n_outside"):
        print(f"       ⚠️ {info['n_outside']} image(s) outside the {n_minutes} minutes were put in "
              "the first / last minute.")
    log_minute_assignment(tar_name, info, images_list, hits_list)

    if not name_to_minute:
        raise RuntimeError("No image could be assigned to a minute (no usable EXIF rows)")

    df_hits["GPSLatitude"] = df_hits["minute"].map(lambda m: lat_by_minute.get(int(m), np.nan))
    df_hits["GPSLongitude"] = df_hits["minute"].map(lambda m: lon_by_minute.get(int(m), np.nan))

    # --- 2) Counts for the bio-metrics groups ---
    group_counts = {group: {m: 0 for m in minute_values} for group in BIOMETRIC_GROUPS}
    bubble_counts = {m: 0 for m in minute_values}
    group_by_filename = {}

    with open(json_output, "r") as file:
        prediction_data = json.load(file)

    for entry in prediction_data:
        filename = _basename(entry.get("filepath", ""))
        labels, _ = parse_prediction_lists(entry)
        if not labels:
            continue

        raw_top1 = str(labels[0]).strip()
        translated_top1 = translate_label(raw_top1)
        group = get_biometric_group(translated_top1)
        group_by_filename[filename] = group

        minute = name_to_minute.get(filename)
        if minute is None:
            continue

        if "bubb" in raw_top1.lower() or "bubb" in translated_top1.lower():
            bubble_counts[minute] = bubble_counts.get(minute, 0) + 1

        if group is not None:
            group_counts[group][minute] = group_counts[group].get(minute, 0) + 1

    df_hits["bubbles"] = df_hits["minute"].map(bubble_counts).fillna(0).astype(int)

    # --- 3) Size measurements for every group ---
    group_size_sum = {group: {m: 0.0 for m in minute_values} for group in BIOMETRIC_GROUPS}
    group_size_n = {group: {m: 0 for m in minute_values} for group in BIOMETRIC_GROUPS}

    img_props_path = out_dir / f"{tar_name}_image_properties.csv"
    if img_props_path.exists():
        wanted = {"filepath", "object_additional_diameter_equivalent"}
        df_props = pd.read_csv(img_props_path, usecols=lambda c: c in wanted)
        if wanted.issubset(df_props.columns):
            filenames = df_props["filepath"].astype(str).map(_basename)
            sizes = pd.DataFrame({
                "minute": filenames.map(name_to_minute),
                "group": filenames.map(group_by_filename),
                "diameter": pd.to_numeric(
                    df_props["object_additional_diameter_equivalent"], errors="coerce"
                ),
            }).dropna(subset=["minute", "group", "diameter"])
            for (group, minute), part in sizes.groupby(["group", "minute"])["diameter"]:
                group_size_sum[group][int(minute)] = float(part.sum())
                group_size_n[group][int(minute)] = int(part.count())

    # --- 4) Hits/misses correction and density ---
    hits_numeric = pd.to_numeric(df_hits["hits"], errors="coerce").fillna(0)
    misses_numeric = pd.to_numeric(df_hits["misses"], errors="coerce").fillna(0)

    # Correct observed counts for particles missed by the detector.
    sampling_factor = (
        (hits_numeric + misses_numeric) / hits_numeric.where(hits_numeric > 0)
    ).fillna(0)

    for group in BIOMETRIC_GROUPS:
        count_column = f"{group}_count"
        abundance_column = f"{group}_abundance"
        size_mean_column = f"{group}_size_mean"

        df_hits[count_column] = df_hits["minute"].map(group_counts[group]).fillna(0).astype(int)

        # Corrected total: count × (hits + misses) / hits
        df_hits[abundance_column] = df_hits[count_column] * sampling_factor
        df_hits[f"{group}_density_ind_m3"] = df_hits[abundance_column] / FLOW_VOLUME_M3_PER_MIN

        size_sum_series = df_hits["minute"].map(group_size_sum[group]).fillna(0.0)
        size_n_series = df_hits["minute"].map(group_size_n[group]).fillna(0)

        df_hits[f"{group}_size_sum"] = size_sum_series
        df_hits[size_mean_column] = (
            size_sum_series / size_n_series.where(size_n_series > 0)
        ).fillna(0.0)

        # Extrapolate the measured size sum to the corrected estimated abundance.
        df_hits[f"{group}_size_sum_abundance"] = df_hits[size_mean_column] * df_hits[abundance_column]

    # --- 5) Same CSV column structure as before ---
    df_hits["model_name"] = TIMESTAMP

    output_columns = [
        "tar_source",
        "model_name",
        "minute",
        "hits",
        "misses",
        "bubbles",
        "GPSLatitude",
        "GPSLongitude",
        "total_images_in_tar",
    ]
    for group in BIOMETRIC_GROUPS:
        output_columns.extend([
            f"{group}_count",
            f"{group}_abundance",
            f"{group}_density_ind_m3",
            f"{group}_size_mean",
            f"{group}_size_sum",
            f"{group}_size_sum_abundance",
        ])

    df_hits = df_hits[output_columns].copy()
    for col in output_columns:
        if col not in {"tar_source", "model_name"}:
            df_hits[col] = pd.to_numeric(df_hits[col], errors="coerce")

    # Nothing is written when anything above failed.
    atomic_to_csv(df_hits, out_dir / f"{tar_name}_bio-metrics.csv", index=False, float_format="%.6f")
    print("       ✅ Done")


# =============================================================================
# MAIN PROCESS
# =============================================================================
def _process_tar_steps(tar_file, tar_name, tar_dest, extract_dir, times_dict, status_log, info):
    """All steps for one TAR. Returns "ok", "quarantined" or "failed"."""
    json_output = source_dir / f"{tar_name}_predictions_relative.json"
    csv_output = source_dir / f"{tar_name}_image_properties.csv"
    exif_csv_path = source_dir / f"{tar_name}_gpstag.csv"
    hits_path = source_dir / f"{tar_name}_hitsmisses.txt"
    bg_path = source_dir / f"{tar_name}_Background.tif"

    def quarantine(reason, target_dir):
        moved = quarantine_tar(tar_file, target_dir, reason, tar_name, status_log)
        return "quarantined" if moved else "failed"

    # === Step 1: Copy TAR to work dir (only when that is another filesystem) ===
    start_time = time.time()
    working_tar = tar_file
    if should_copy_tar(tar_file):
        print(f"⚙ Copying {tar_file.name} to the work folder...")
        shutil.copy(tar_file, tar_dest)
        working_tar = tar_dest
        status_log.append("TAR copied to working directory")
    else:
        status_log.append("TAR read in place (work folder is on the same filesystem)")
    times_dict["Copy TAR to working directory"] = time.time() - start_time

    # === Step 2: Untar ===
    start_time = time.time()
    remove_dir(extract_dir, recreate=True)
    extract_tar(working_tar, extract_dir)
    status_log.append("Untarred successfully")
    times_dict["Untar"] = time.time() - start_time

    # One file listing for all following steps.
    all_tifs = sorted(_safe_rglob(extract_dir, "*.tif"))
    image_tifs = [p for p in all_tifs if not _is_ignored_tif(p.name)]

    # === Step 2b: Gray-edge quarantine check ===
    start_time = time.time()
    should_continue, reason, gray_edge_mean = check_gray_edge_quarantine(image_tifs, tar_name)
    status_log.append(
        f"Gray-edge check result: {reason if reason else 'OK'}"
        + (f" (mean={gray_edge_mean:.2f})" if gray_edge_mean is not None else "")
    )
    times_dict["Gray edge quarantine check"] = time.time() - start_time
    if not should_continue:
        return quarantine(reason, QUARANTINE_DIRS["gray_edge"])

    # === Step 3: hitsmisses.txt ===
    start_time = time.time()
    if not hits_path.exists():
        ok, hitsmiss_reason, hitsmiss_quarantine_dir = extract_hitsmisses(extract_dir, hits_path, tar_name)
        if not ok:
            return quarantine(
                hitsmiss_reason or "hits/misses check failed",
                hitsmiss_quarantine_dir or QUARANTINE_DIRS["hitsmisses"],
            )
        status_log.append("hitsmisses.txt checked and saved")
    else:
        status_log.append("hitsmisses.txt already exists (skipped)")
    times_dict["Extract hitsmisses.txt"] = time.time() - start_time

    # === Step 4: Count images ===
    start_time = time.time()
    num_images = len(all_tifs)
    info["num_images"] = num_images
    print(f"⚙ {num_images} .tif files in {tar_file.name} ({len(image_tifs)} images to classify)")
    status_log.append(f"Number of images in TAR: {num_images}")
    times_dict["Count images"] = time.time() - start_time

    # === Step 5: Sample preview subset in memory (not stored) ===
    start_time = time.time()
    preview_sample_tifs = get_preview_sample_tifs(image_tifs)
    times_dict["Create preview images"] = time.time() - start_time

    # === Step 6: Early preview classification ===
    start_time = time.time()
    if json_output.exists():
        print("✅ Skipping preview classification (predictions already exist)")
        should_continue, reason = True, None
    else:
        should_continue, reason = check_preview_class_distribution(
            preview_sample_tifs, threshold=PREVIEW_BUBBLE_THRESHOLD
        )
    status_log.append(f"Preview classification result: {reason if reason else 'OK'}")
    times_dict["Early preview classification"] = time.time() - start_time
    if not should_continue:
        return quarantine(reason, QUARANTINE_DIRS["bubbles"])

    # === Step 7: Copy Background.tif ===
    start_time = time.time()
    if not bg_path.exists():
        copy_background_tif(all_tifs, bg_path)
        status_log.append(
            "Background.tif copied successfully" if bg_path.exists()
            else "❌ Background.tif missing after copy attempt"
        )
    else:
        status_log.append("Background.tif already exists (skipped)")
    times_dict["Copy Background.tif"] = time.time() - start_time

    # === Step 8: EXIF metadata (or load existing) ===
    start_time = time.time()
    exif_df = None
    if not exif_csv_path.exists():
        exif_df = extract_exif_metadata(image_tifs, tar_name)
        if exif_df.empty:
            raise RuntimeError(
                f"EXIF extraction returned 0 rows for {tar_name}; check ExifTool before continuing."
            )
        write_exif_csv(exif_df, tar_name, source_dir)
        status_log.append("EXIF metadata extracted and saved")
    else:
        exif_df = pd.read_csv(exif_csv_path)
        if "tif_name" not in exif_df.columns and "SourceFile" in exif_df.columns:
            exif_df["tif_name"] = exif_df["SourceFile"].apply(_basename)
        if "tif_name" in exif_df.columns:
            exif_df = exif_df[~exif_df["tif_name"].isin(IGNORED_TIF_NAMES)].copy()
        status_log.append("EXIF metadata loaded from CSV")
        print("✅ Skipping EXIF extraction (already exists)")
    times_dict["Extract and save EXIF metadata"] = time.time() - start_time

    # === Step 8b: GPS quarantine checks ===
    n_without_fix = count_positions_without_fix(exif_df)
    if not has_usable_coordinates(exif_df):
        reason = "no usable GPS coordinates"
        if n_without_fix:
            reason += f" (position 0,0 in {n_without_fix} images: no GPS fix)"
        return quarantine(reason, QUARANTINE_DIRS["nogps"])
    if n_without_fix:
        print(f"       ⚠️ {n_without_fix} of {len(exif_df)} images have position 0,0 (no GPS fix); "
              "they are not used for the position per minute.")
        status_log.append(f"{n_without_fix} images without GPS fix (0,0)")
    if should_quarantine_location(exif_df):
        return quarantine(
            f"collected within {QUARANTINE_RADIUS_M:g} m of quarantine point",
            QUARANTINE_DIRS["near_point"],
        )

    # === Step 9: Classification (GPU) and morphology (CPU workers) at the same time ===
    start_time = time.time()
    if not image_tifs:
        raise RuntimeError(f"No valid .tif files in {tar_name}")
    need_prediction = not json_output.exists()
    need_morphology = not csv_output.exists()

    morphology_job = start_morphology(image_tifs, extract_dir) if need_morphology else None
    try:
        if need_prediction:
            run_prediction(image_tifs, extract_dir, json_output)
            status_log.append("Predictions saved")
        else:
            status_log.append("Predictions already exist (skipped)")
        if need_morphology:
            finish_morphology(morphology_job, csv_output)
            status_log.append("Image properties saved")
        else:
            status_log.append("Image properties already exist (skipped)")
    except BaseException:
        cancel_morphology(morphology_job)
        raise
    times_dict["Classification and morphology extraction"] = time.time() - start_time

    # === Step 10: Export images by top-1 taxon (optional: run.export_images_by_taxon) ===
    start_time = time.time()
    if EXPORT_IMAGES_BY_TAXON:
        try:
            export_summary = export_images_by_top1_taxon(
                extract_dir=extract_dir,
                json_path=json_output,
                tar_name=tar_name,
                export_root=taxon_export_root,
            )
            status_log.append(
                f"Images exported by taxon ({export_summary['copied']} copied, {export_summary['taxa']} taxa; "
                f"{export_summary['highgap_copied']} high-gap / {export_summary['lowgap_copied']} low-gap)"
            )
        except Exception as export_err:
            status_log.append(f"⚠️ Taxon export failed: {export_err}")
            report_problem(tar_name, f"Taxon export failed: {export_err}", status_log, traceback.format_exc())
    else:
        status_log.append("Taxon image export switched off in config")
    times_dict["Export images by taxon"] = time.time() - start_time

    # === Step 11: Always regenerate top species CSV from the prediction JSON ===
    start_time = time.time()
    generate_topspecies_csv(json_output)
    status_log.append("Top species CSV regenerated")
    times_dict["Generate top species CSV"] = time.time() - start_time

    # === Step 12: Per-minute bio metrics ===
    start_time = time.time()
    print("⚙ Computing per-minute bio metrics")
    log_per_minute_metrics(tar_name, json_output, hits_path, exif_df, source_dir, num_images)
    status_log.append("Per-minute bio metrics logged")
    times_dict["Per-minute bio metrics"] = time.time() - start_time

    return "ok"


def process_tar(tar_file):
    """Process one TAR. Returns "done", "quarantined" or "failed"."""
    tar_name = tar_file.stem
    print(f"\n🔧🔧🔧 PROCESSING {tar_name.upper()} 🔧🔧🔧")

    if all_required_outputs_exist(tar_name):
        print(f"📦 All outputs exist for {tar_name}, skipping processing.")
        write_done_marker(tar_name, preexisting=True)
        return "done"

    clear_temp_output_dir(paths["output"])
    remove_empty_dirs(paths["untarred"])

    times_dict = {}
    status_log = []
    info = {"num_images": 0}
    tar_dest = paths['tarred'] / tar_file.name
    extract_dir = paths['untarred'] / tar_name

    outcome = "failed"
    try:
        outcome = _process_tar_steps(
            tar_file, tar_name, tar_dest, extract_dir, times_dict, status_log, info
        )
    except Exception as e:
        outcome = "failed"
        report_problem(tar_name, f"{type(e).__name__}: {e}", status_log, traceback.format_exc())
    finally:
        # Cleanup work copy + extracted files (also on Ctrl+C / SIGTERM)
        try:
            if tar_dest.exists():
                os.remove(tar_dest)
            remove_dir(extract_dir)
            clear_temp_output_dir(paths["output"])
            remove_empty_dirs(paths["untarred"])
        except Exception as cleanup_err:
            print(f"⚠️ Cleanup failed for {tar_name}: {cleanup_err}")

        try:
            log_time_to_file(tar_name, times_dict, info["num_images"])
        except Exception as log_err:
            print(f"⚠️ Failed to log times for {tar_name}: {log_err}")

    if outcome == "ok":
        if write_done_marker(tar_name):
            outcome = "done"
        else:
            outcome = "failed"
            report_problem(
                tar_name,
                "Incomplete outputs, not writing .done. Missing: " + ", ".join(missing_outputs(tar_name)),
                status_log,
            )

    print(f"🔧🔧🔧 {outcome.upper()} {tar_name} 🔧🔧🔧")
    return outcome


# =============================================================================
# CONTINUOUS WATCH
# =============================================================================
def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main():
    init_log_file()
    try:
        # A job scheduler stops a job with SIGTERM: clean up and release the lock.
        signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    except Exception:
        pass

    print("\n⚙  SETTINGS")
    print(f"       model {TIMESTAMP} ({MODEL_NAME}), top-{PREDICTION_TOP_K}")
    print(f"       quarantine: misses > {MAX_MISS_HIT_RATIO:g}x hits, "
          f"bubbles > {PREVIEW_BUBBLE_THRESHOLD:.0%}, gray edge < {GRAY_EDGE_MEAN_MIN}")
    print(f"       prediction: "
          + (f"batched, {PREDICTION_IMAGES_PER_BATCH} images x {PREDICTION_CROPS} crops per GPU step, "
             f"{PREDICTION_WORKERS} threads" if BATCHED_PREDICTION_OK
             else f"planktonclass predict(), {PREDICTION_CROPS} crops"))
    print(f"       workers: morphology {MORPHOLOGY_WORKERS}, ExifTool {EXIFTOOL_WORKERS}; "
          f"copy TAR to work folder: {COPY_TAR_MODE}")
    print(f"       stale lock after {STALE_LOCK_SECONDS / 3600:g} h; "
          f"max {MAX_ATTEMPTS_PER_TAR} attempt(s) per TAR")
    if USING_LOCAL_SCRATCH:
        print(f"       work folder: local scratch {work_dir}")
    elif USE_LOCAL_SCRATCH:
        print(f"       work folder: on the share {work_dir} (local scratch was not usable)")
    else:
        print(f"       work folder: on the share {work_dir} (use_local_scratch = false)")
    print(f"       images by taxon (by_taxon folder): {'on' if EXPORT_IMAGES_BY_TAXON else 'off'}")
    print(f"       logs: {log_dir}  (files end in {RUN_TAG})")
    report_queue_at_startup()

    failed_attempts = {}
    print("\n⚙  Watching for new .tar files (press Ctrl+C to stop)...")
    while True:
        new_files = get_new_tar_files(source_dir)
        todo = [t for t in new_files if failed_attempts.get(t.stem, 0) < MAX_ATTEMPTS_PER_TAR]
        parked = sorted(t.stem for t in new_files if failed_attempts.get(t.stem, 0) >= MAX_ATTEMPTS_PER_TAR)

        if not todo:
            print(f"[{time.ctime()}] No new .tar files. Sleeping...")
            if parked:
                preview = ", ".join(parked[:10]) + ("..." if len(parked) > 10 else "")
                print(f"       ⚠️ {len(parked)} TAR(s) keep failing (see {error_log_path.name}): {preview}")
                print("       They get one new attempt after this sleep.")
            time.sleep(SLEEP_WHEN_IDLE_SECONDS)
            for stem in parked:
                failed_attempts[stem] = MAX_ATTEMPTS_PER_TAR - 1  # one retry per hour
            continue

        print(f"[{time.ctime()}] ✅ {len(todo)} .tar file(s) in the processing pipeline.")
        locked = 0
        for tar_file in todo:
            stem = tar_file.stem
            lock = TarLock(source_dir / f"{stem}.lock")
            if not lock.acquire():
                locked += 1
                continue
            if not tar_file.exists():
                # moved in the meantime (e.g. quarantined by another job)
                lock.release()
                continue
            try:
                outcome = process_tar(tar_file)
            except Exception as e:
                outcome = "failed"
                report_problem(stem, f"{type(e).__name__}: {e}", None, traceback.format_exc())
            finally:
                lock.release()

            if outcome == "failed":
                failed_attempts[stem] = failed_attempts.get(stem, 0) + 1
                if failed_attempts[stem] >= MAX_ATTEMPTS_PER_TAR:
                    print(f"⚠️ {stem} failed {failed_attempts[stem]} time(s); parked "
                          "(retried once per hour when the queue is empty).")
            else:
                failed_attempts.pop(stem, None)

        if locked:
            print(f"       {locked} TAR(s) skipped: locked by another job.")
        print(f"🔁 Rechecking in {SLEEP_BETWEEN_PASSES_SECONDS} seconds...")
        time.sleep(SLEEP_BETWEEN_PASSES_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⏹  Stopped.")
