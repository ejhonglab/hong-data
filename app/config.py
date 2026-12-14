"""Runtime configuration (environment variables, all optional)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("OLFDB_DATA_DIR", ROOT / "data")).resolve()
REFERENCE_DIR = Path(os.environ.get("OLFDB_REFERENCE_DIR", ROOT / "reference_data")).resolve()
STATIC_DIR = ROOT / "app" / "static"

DB_PATH = DATA_DIR / "olfdb.sqlite3"
STAGING_DIR = DATA_DIR / "staging"
DATASETS_DIR = DATA_DIR / "datasets"
EXPORTS_DIR = DATA_DIR / "exports"  # downloads being sent (deleted once sent)
ODOR_PREVIEWS_DIR = DATA_DIR / "odor_previews"  # parsed sheets awaiting confirmation, by fingerprint
DELETED_DIR = DATA_DIR / "deleted"  # the files of datasets deleted in the Admin tab, by id
REFERENCE_CACHE_DIR = DATA_DIR / "references"  # reference datasets added in the Admin tab, as imported, by id
METACYC_DIR = DATA_DIR / "metacyc"  # MetaCyc imported in the Admin tab: the files uploaded and the bundle built, by import
LOTUS_DIR = DATA_DIR / "lotus"  # LOTUS imported in the Admin tab: the files uploaded and the bundle built, by import
MODEL_BASELINES_DIR = DATA_DIR / "model_baselines"  # the files of models chosen as baselines in the Admin tab, as imported, by baseline id
MODEL_COLLECTIONS_DIR = DATA_DIR / "model_collections"  # the files of the collections of models (app/model_collections.json), as imported, by key
MODEL_RUNS_DIR = DATA_DIR / "model_runs"  # baseline models run on datasets (model_runs.py): each run's files, by its id; the model worker's word of itself
ROI_TRAINING_DIR = DATA_DIR / "roi_training"  # average images computed for ROI training downloads (roi_training.py), by source file
TMP_DIR = DATA_DIR / "tmp"  # the server's temporary files (uploads being received), so it writes nothing outside DATA_DIR
ADMIN_FILE = DATA_DIR / "admin.json"  # folders the server may read and write (Admin tab, see sandbox.py)
CHEMUTILS_CACHE = DATA_DIR / "chemutils_cache.sqlite"  # chemutils' cache of what it looked up (chemprops.py)
CHEMUTILS_LOG = DATA_DIR / "chemutils.log"  # chemutils' warnings, as it looks things up (chemprops.py)

MAX_UPLOAD_MB = float(os.environ.get("OLFDB_MAX_UPLOAD_MB", "1024"))
STAGE_TTL_HOURS = float(os.environ.get("OLFDB_STAGE_TTL_HOURS", "48"))

# Google sheet with odor metadata (link as copied from the browser), shared as "anyone with the link can view",
# if none is set in the Admin tab
ODOR_SHEET_URL = os.environ.get("OLFDB_ODOR_SHEET_URL", "").strip()
ODOR_SHEET_CHECK_MINUTES = float(os.environ.get("OLFDB_ODOR_SHEET_CHECK_MINUTES", "10"))
ODOR_TEMPLATE = ROOT / "config" / "odor_sheet_template.csv"

# Yang's APL16 KC data (whole-recording z), above a collection's model's Matrices in the Models tab (apl_matrices.py): the
# datasets of the control flies (TNT3c), then of APL output blocked (TNT)
APL16_KC_DATASETS = tuple(int(x) for x in os.environ.get("OLFDB_APL16_KC_DATASETS", "20,19").split(","))
# ... and the same recordings in units of each KC's baseline noise, whose KCs respond above APL16_NOISE_THRESHOLD: the
# KC-remapping queue's response criterion of record (its data-target registry's noise_threshold), for their response rates
APL16_KC_NOISE_DATASETS = tuple(int(x) for x in os.environ.get("OLFDB_APL16_KC_NOISE_DATASETS", "23,22").split(","))
APL16_NOISE_THRESHOLD = 1.968444734024438

# the lab NAS as mounted on the server; users' data folders are given relative to it
TENSOR_ROOT = Path(os.environ.get("OLFDB_TENSOR_ROOT", "/local/tensor"))

# fixed reference atlases a fit may add to its flies' atlas (fits.REFERENCES), a folder each as al_atlas
# (https://github.com/ejhonglab/al_atlas) exports them: in the fit worker's image, as its Dockerfile downloads them
AL_ATLAS_DIR = ROOT / "al_atlas"

# the server's /etc/hostname, as docker-compose.yml mounts it into the container (whose own name is random)
HOST_HOSTNAME_FILE = Path("/etc/host_hostname")

# have the kernel (Landlock) deny the server any folder but those set in the Admin tab (and its own)
LANDLOCK = os.environ.get("OLFDB_LANDLOCK", "1").strip().lower() not in ("0", "false", "no", "off")


def ensure_dirs() -> None:
    for d in (DATA_DIR, STAGING_DIR, DATASETS_DIR, EXPORTS_DIR, ODOR_PREVIEWS_DIR, TMP_DIR):
        d.mkdir(parents=True, exist_ok=True)
