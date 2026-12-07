"""SQLite storage.

Tables
------
datasets        one row per upload (metadata, README, file names, summary numbers)
dataset_panels  normalised panel names per dataset (for "browse by panel")
units           one row per (date, fly_num, roi) column of a dataset (date and fly_num null
                without flies: ROIs alone), with its other column levels (extra_json)
trials          one row per trial (panel, odor, repeat, ...) of a dataset
responses       long table: one row per cell (unit_id, trial_id, value) -- queryable
matrices        the same values as a float32 blob (units x trials) for fast serving
odors           one row per chemical: names, IDs, supplier (synced from the odor sheet)
odor_syncs      log of odor syncs (what was added / changed / deleted, by whom)
users           each user's data folders on tensor (relative to its top), by name
pubchem         what was fetched from PubChem for an odor CID (its InChI), and the properties
                looked up through chemutils (`PROPERTY_COLUMNS`: see chemprops.py)
vcf_properties  properties of VCF's chemicals (vcf.py) looked up through chemutils, apart from the
                odor table's, by CID and property
settings        site-wide settings from the Admin tab (the odor sheet's link), by key
clusterings     clusterings of a dataset's ROIs or odors, as a browser computed them, for any to
                use again (a cache, the most recently used kept: see `save_clustering`)
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np

from .ingest import drop_uninformative, fly_key, is_diagnostic_panel
from .metadata import other_calculation, same_manipulations, same_name, same_unit

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    title TEXT NOT NULL,
    uploader_name TEXT NOT NULL,
    indicator TEXT NOT NULL,
    driver TEXT NOT NULL,
    coding_unit TEXT NOT NULL,
    genotype TEXT,
    age_min_days REAL,
    age_max_days REAL,
    power_mw REAL,
    power_tolerance_mw REAL,
    power_measured_same_day INTEGER,
    wavelength_nm REAL,
    source_code_url TEXT,
    raw_data_path TEXT,
    mocorr_data_path TEXT,
    panel_names TEXT,
    recording_system TEXT,
    manipulations TEXT,
    response_calc TEXT,
    notes TEXT,
    readme_md TEXT NOT NULL,
    readme_edited INTEGER NOT NULL DEFAULT 0,
    data_file TEXT NOT NULL,
    data_format TEXT NOT NULL,
    data_sha256 TEXT NOT NULL,
    data_files TEXT,
    odor_yaml_files TEXT,
    experiment_xml_file TEXT,
    experiment_xml_info TEXT,
    n_flies INTEGER NOT NULL,
    n_units INTEGER NOT NULL,
    n_trials INTEGER NOT NULL,
    n_odors INTEGER NOT NULL,
    repeats_min INTEGER,
    repeats_max INTEGER,
    first_fly_date TEXT,
    last_fly_date TEXT,
    roi_kind TEXT,
    metadata_json TEXT NOT NULL,
    summary_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_panels (
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    panel TEXT NOT NULL,
    source TEXT NOT NULL,          -- 'form' or 'file'
    PRIMARY KEY (dataset_id, panel)
);
CREATE TABLE IF NOT EXISTS units (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    date TEXT,
    fly_num INTEGER,
    roi TEXT NOT NULL,
    roi_kind TEXT NOT NULL,
    bad INTEGER,  -- 1 for a ROI marked not to be used, 0 not; NULL when the file did not say
    extra_json TEXT  -- its other column levels, as JSON (e.g. hemibrain L), NULL if none
);
CREATE INDEX IF NOT EXISTS units_dataset ON units(dataset_id, idx);
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    panel TEXT,
    odor TEXT NOT NULL,
    components_json TEXT NOT NULL,
    repeat INTEGER NOT NULL,
    extra_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS trials_dataset ON trials(dataset_id, idx);
CREATE TABLE IF NOT EXISTS responses (
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    unit_id INTEGER NOT NULL REFERENCES units(id) ON DELETE CASCADE,
    trial_id INTEGER NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
    value REAL,
    PRIMARY KEY (unit_id, trial_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS responses_dataset ON responses(dataset_id);
-- (without it, deleting a dataset scanned all of responses once per trial deleted: hours, for one of thousands of trials)
CREATE INDEX IF NOT EXISTS responses_trial ON responses(trial_id);
CREATE TABLE IF NOT EXISTS matrices (
    dataset_id INTEGER PRIMARY KEY REFERENCES datasets(id) ON DELETE CASCADE,
    n_units INTEGER NOT NULL,
    n_trials INTEGER NOT NULL,
    dtype TEXT NOT NULL,
    values_blob BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS odors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,     -- casefolded name
    abbrev TEXT,
    aliases TEXT NOT NULL DEFAULT '[]', -- JSON list
    cid INTEGER,
    cas TEXT,
    solvent TEXT,
    supplier TEXT,
    catalog_no TEXT,
    catalog_url TEXT,
    metacyc TEXT,
    lotus TEXT,
    inventory TEXT,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS odor_syncs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    applied_at TEXT NOT NULL,
    applied_by TEXT NOT NULL,  -- no longer recorded: '' (names of older syncs not shown)
    source TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    n_added INTEGER NOT NULL,
    n_changed INTEGER NOT NULL,
    n_deleted INTEGER NOT NULL,
    details_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pubchem (
    cid INTEGER PRIMARY KEY,
    inchi TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reference_datasets (  -- added in the Admin tab (see reference.py)
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    path TEXT NOT NULL,                -- the file on the server (never written to)
    title TEXT NOT NULL,
    description TEXT,
    kind TEXT NOT NULL,                -- 'detect' | 'sequential' | 'diverging' | 'binary'
    chemical_axis TEXT NOT NULL,       -- 'detect' | 'rows' | 'cols' | 'none'
    value_label TEXT,
    row_label TEXT,
    col_label TEXT,
    source TEXT,
    read_grant TEXT,                   -- the path added to the folders the server may read for it, if one was
    fields TEXT,                       -- JSON: which of its fields make its rows, columns and values (reference.parse)
    group_name TEXT                    -- the group it is listed under in the Reference data tab, if any
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,     -- casefolded name
    raw_dirs TEXT NOT NULL,            -- JSON lists of folders
    mocorr_dirs TEXT NOT NULL,
    odor_dirs TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clusterings (
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    key TEXT NOT NULL,          -- sha256 of what it is of (see main.dataset_clusterings_save)
    order_blob BLOB NOT NULL,   -- int32 leaf order
    merges_blob BLOB NOT NULL,  -- float64 merges, (a, b, height) each, in scipy's convention
    created_at TEXT NOT NULL,
    used_at TEXT NOT NULL,
    PRIMARY KEY (dataset_id, key)
);
CREATE TABLE IF NOT EXISTS vcf_properties (  -- what was looked up through chemutils of VCF's chemicals (vcf.py)
    cid INTEGER NOT NULL,
    prop TEXT NOT NULL,                -- of chemprops.PROPERTIES
    inchi TEXT NOT NULL,               -- what it was looked up by (VCF's)
    value REAL,                        -- in the units of chemprops.PROPERTIES; null if none was found
    source TEXT,
    measured INTEGER,                  -- 1 if from measurements, 0 if an estimate, null if not known
    details TEXT,                      -- JSON: more of what chemutils said of it (of k_henry_pfo)
    looked_up_at TEXT NOT NULL,
    chemutils TEXT,                    -- the chemutils that looked it up (chemprops.installed)
    PRIMARY KEY (cid, prop)
);
CREATE TABLE IF NOT EXISTS permalinks (  -- names of datasets that stay theirs whatever their numbers (see permalinks.py)
    slug TEXT PRIMARY KEY,
    dataset_id INTEGER UNIQUE REFERENCES datasets(id) ON DELETE SET NULL,  -- null: orphaned (its dataset deleted)
    custom INTEGER NOT NULL DEFAULT 0,  -- 1: not named as its dataset would be by default (permalinks.default_slug)
    keys_json TEXT NOT NULL,            -- what it points (or pointed) to: permalinks.dataset_keys
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    orphaned_at TEXT                    -- when its dataset was deleted (null while it points to one)
);
CREATE TABLE IF NOT EXISTS file_log (  -- files the server has read or written in its own folders (see filelog.py)
    path TEXT PRIMARY KEY,             -- as the server sees it (in Docker, in the container)
    read INTEGER NOT NULL DEFAULT 0,
    wrote INTEGER NOT NULL DEFAULT 0,
    first_at TEXT                      -- null: in the data folder when the record began
);
CREATE TABLE IF NOT EXISTS fits (  -- al-diag-seg models fit in the AL segmentation tab, by the fit worker (see fits.py)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,                -- who asked for it (their first name, from Settings)
    ip TEXT,                           -- from where
    created_at TEXT NOT NULL,          -- when it was asked for
    started_at TEXT,
    finished_at TEXT,
    status TEXT NOT NULL,              -- queued, running, done, failed, cancelled, interrupted (fits.STATUSES)
    cancel INTEGER NOT NULL DEFAULT 0, -- 1: asked to stop
    options_json TEXT NOT NULL,        -- fits.options
    flies_json TEXT,                   -- the flies it is fit to and those held out (with their datasets)
    progress_json TEXT,                -- the stage it is at, how far, and when each stage started
    stages_json TEXT,                  -- each stage's seconds and size, once done (what estimates are made from)
    result_json TEXT,                  -- its scores on the held-out flies
    error TEXT,
    model_bytes INTEGER
);
CREATE TABLE IF NOT EXISTS predictions (  -- glomerulus ROIs a fit's model predicted for a fly, by the fit worker (see predictions.py)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fit_id INTEGER NOT NULL,           -- the fit whose model (kept when the fit is deleted)
    fly_dir TEXT NOT NULL,             -- the fly's motion-corrected data folder, on the server
    raw_dir TEXT,                      -- its raw data folder, on the server
    fly TEXT NOT NULL,                 -- its name, as al-diag-seg's
    name TEXT NOT NULL,                -- who asked for it (last), from Settings
    ip TEXT,
    created_at TEXT NOT NULL,          -- when it was asked for (last)
    started_at TEXT,
    finished_at TEXT,
    status TEXT NOT NULL,              -- queued, running, done, failed, interrupted
    progress_json TEXT,                -- the stage it is at, and on what (GPU or CPU)
    result_json TEXT,                  -- its ROIs, and their scores against the fly's own
    error TEXT,
    options_json TEXT,                 -- how its ROIs are cleaned (predictions.options), where not as the model does
    nmf_status TEXT,                   -- of the look for glomeruli its ROIs miss (nmf_check.py): none (never asked for), queued, running, done, failed, interrupted
    nmf_json TEXT,                     -- who asked for that and when, how far it is, what it found
    refine_status TEXT,                -- of its ROIs' refinement (refinement.py): none (never asked for), queued, running, done, failed, interrupted
    refine_json TEXT,                  -- who asked for that and when, how, how far it is, what it made
    UNIQUE (fit_id, fly_dir)
);
CREATE TABLE IF NOT EXISTS prediction_batches (  -- one model's predictions of many flies, asked for at once (batches.py)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fit_id INTEGER NOT NULL,
    name TEXT NOT NULL,                -- who asked
    ip TEXT,
    created_at TEXT NOT NULL,
    ids_json TEXT NOT NULL,            -- its predictions' ids
    options_json TEXT,                 -- how their ROIs are cleaned (predictions.options)
    extract_json TEXT                  -- the signals of all of them asked for: extractions, who, status, the dataset made
);
CREATE TABLE IF NOT EXISTS worker_calls (  -- quick things the web server asks of the fit worker, which has al-diag-seg, and waits for (nmf_check.call)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    args_json TEXT NOT NULL,
    created REAL NOT NULL,             -- when it was asked (seconds)
    status TEXT NOT NULL,              -- queued, running, done, failed
    result_json TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS extractions (  -- signals of a fly's ROIs extracted from its movies, asked for in the AL segmentation tab, by the fit worker (see extract.py)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fly_dir TEXT NOT NULL,             -- the fly's motion-corrected data folder, on the server
    raw_dir TEXT,                      -- its raw data folder, if known: where the response window is worked out from (extract.window)
    fly TEXT NOT NULL,                 -- its name, as a prediction's
    rois_json TEXT NOT NULL,           -- which ROIs: their kind (own, predicted, edited), and the prediction and fit they are of
    options_json TEXT NOT NULL,        -- extract.options: how one signal is made of an ROI's planes, and the response window
    bytes INTEGER,                     -- of its recordings' movies (what its time is estimated by)
    name TEXT NOT NULL,                -- who asked for it, from Settings
    ip TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    status TEXT NOT NULL,              -- queued, running, done, failed, interrupted (extract.STATUSES)
    progress_json TEXT,                -- how far it is: the recording it reads, and bytes of movies read, of how many
    result_json TEXT,                  -- its recordings, ROIs, and how long it took
    error TEXT
);
CREATE TABLE IF NOT EXISTS model_sources (  -- folders of model outputs added in the Admin tab, for the Models tab (see model_data.py)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,         -- on tensor, from its top (read there, never copied)
    created_at TEXT NOT NULL,
    hidden TEXT NOT NULL,              -- parameters not shown in the table (comma-separated)
    first TEXT NOT NULL,               -- shown first (after when they were generated), in order
    last TEXT NOT NULL,                -- shown last, in order
    skip TEXT NOT NULL DEFAULT ''      -- spike count files of no model known not to be models: patterns of their paths in it (comma-separated)
);
CREATE TABLE IF NOT EXISTS model_baselines (  -- models chosen in the Admin tab, shown first in the Models tab (model_data.add_baseline)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment TEXT NOT NULL,          -- its experiment's folder on tensor, from its top
    name TEXT,                         -- its tag (else variant) in its params.csv
    base TEXT,                         -- its base there (models of two bases may share a name)
    row INTEGER NOT NULL,              -- its row there when chosen, or imported (of models named alike, which)
    created_at TEXT NOT NULL,
    imported_at TEXT,                  -- when its files were copied into the data folder (model_data.import_baseline), NULL if never
    imported_json TEXT,                -- what they were: {"files": {name: {size, mtime_ns, sha256}}}, to tell drift by
    kwargs_json TEXT                   -- the fit_mb_model kwargs its model was made with, found when imported (model_data.model_kwargs)
);
CREATE TABLE IF NOT EXISTS model_collections (  -- the copies of the collections of models of app/model_collections.json, imported in the Admin tab (model_data.import_collection)
    collection TEXT PRIMARY KEY,       -- its key there
    imported_at TEXT NOT NULL,         -- when its files were copied into the data folder
    imported_json TEXT NOT NULL,       -- what they were: {"files": {path in the copy: {size, mtime_ns, sha256}}, "members": {its model: its files}}
    kwargs_json TEXT NOT NULL          -- the fit_mb_model kwargs each of its models was made with, found when imported (model_data.model_kwargs)
);
CREATE TABLE IF NOT EXISTS model_runs (  -- baseline models run on datasets of glomeruli, asked for in the Models tab, by the model worker (see model_runs.py)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,                -- who asked for it (their first name, from Settings)
    ip TEXT,                           -- from where
    created_at TEXT NOT NULL,          -- when it was asked for
    started_at TEXT,
    finished_at TEXT,
    status TEXT NOT NULL,              -- queued, running, done, failed, cancelled, interrupted (model_runs.STATUSES)
    cancel INTEGER NOT NULL DEFAULT 0, -- 1: asked to stop
    options_json TEXT NOT NULL,        -- model_runs.options: its baseline (and how it is run), datasets, panels and tuning
    progress_json TEXT,                -- the stage it is at, and what it last said
    result_json TEXT,                  -- how it was scaled and came out, and its files
    error TEXT
);
"""
# columns added since the first release: (table, column, type)
# what is looked up through chemutils for an odor CID (chemprops.PROPERTIES): property -> the
# column of its value (in the units there), beside which are <property>_source (where it is
# from), <property>_at (when it was looked up, with both null if none was found),
# <property>_chemutils (the chemutils that looked it up: chemprops.installed),
# <property>_measured (1 if from measurements, 0 if an estimate, null if not known) and
# <property>_details (JSON: more of what chemutils said of it, for k_henry_pfo)
PROPERTY_COLUMNS = {"vapor_pressure": "vapor_pressure_kpa", "est_vapor_pressure": "est_vapor_pressure_kpa",
                    "molar_mass": "molar_mass_g_mol", "density": "density_g_ml", "k_henry": "k_henry_mol_m3_pa",
                    "k_henry_pfo": "k_henry_pfo_mol_m3_pa"}
ADDED_COLUMNS = [("datasets", "mocorr_data_path", "TEXT"), ("datasets", "data_files", "TEXT"), ("datasets", "manipulations", "TEXT"), ("datasets", "response_calc", "TEXT"),
                 ("reference_datasets", "fields", "TEXT"), ("reference_datasets", "group_name", "TEXT"), ("units", "bad", "INTEGER"),
                 ("units", "extra_json", "TEXT"), ("model_sources", "skip", "TEXT NOT NULL DEFAULT ''"),
                 ("model_baselines", "imported_at", "TEXT"), ("model_baselines", "imported_json", "TEXT"), ("model_baselines", "kwargs_json", "TEXT"),
                 ("extractions", "raw_dir", "TEXT"), ("predictions", "options_json", "TEXT"),
                 ("predictions", "nmf_status", "TEXT"), ("predictions", "nmf_json", "TEXT"),
                 ("predictions", "refine_status", "TEXT"), ("predictions", "refine_json", "TEXT"),
                 *(c for p, col in PROPERTY_COLUMNS.items()
                   for c in (("pubchem", col, "REAL"), ("pubchem", f"{p}_source", "TEXT"), ("pubchem", f"{p}_at", "TEXT"),
                             ("pubchem", f"{p}_chemutils", "TEXT"), ("pubchem", f"{p}_measured", "INTEGER"),
                             ("pubchem", f"{p}_details", "TEXT")))]
USER_DIR_COLUMNS = ("raw_dirs", "mocorr_dirs", "odor_dirs")
ODOR_COLUMNS = ("name", "abbrev", "aliases", "cid", "cas", "solvent", "supplier", "catalog_no", "catalog_url",
                "metacyc", "lotus", "inventory", "notes")
REFERENCE_COLUMNS = ("id", "created_at", "path", "title", "description", "kind", "chemical_axis", "value_label",
                     "row_label", "col_label", "source", "read_grant", "fields", "group_name")


# tables written only along with their dataset (whose row in `datasets` tells of any change)
DATASET_TABLES = ("dataset_panels", "units", "trials", "responses", "matrices")
# settings rewritten as a matter of course, not what the site holds: the fit worker's heartbeat
# (fits.WORKER_SETTING), every 10 s, which kept every backup from being current
VOLATILE_SETTINGS = ("fit_worker",)


PANEL_RENAMES = "panel_renames"  # the setting of panels shown under other names: JSON {name in the data: name shown}
# the setting of the datasets chosen (in Browse) as the default calculation of their recordings
# (`Database.default_calculations`): JSON [id], in the order chosen
DEFAULT_CALCS = "default_calcs"


def _parsed(d: dict) -> dict:
    """A dataset's row with ``data_files``: [{name, sha256}] of each of its data files (its
    one, ``data_file``, if not several), and ``manipulations`` (`metadata.Metadata`'s: [] for none)."""
    files = json.loads(d["data_files"]) if d.get("data_files") else [{"name": d["data_file"], "sha256": d["data_sha256"]}]
    out = {**d, "data_files": files, "manipulations": json.loads(d["manipulations"]) if d.get("manipulations") else []}
    if "temporary" in d:  # (one made of a batch's signals, batches.py: whose it is)
        out["temporary"] = json.loads(d["temporary"]) if d["temporary"] else None
    return out


def _metadata_columns(metadata: dict) -> dict:
    """A dataset's columns of its metadata as entered (`metadata.Metadata`, dumped)."""
    panels = metadata.get("panel_names") or []
    same_day = metadata.get("power_measured_same_day")
    return {
        **{k: metadata.get(k) for k in ("uploader_name", "indicator", "driver", "coding_unit", "genotype", "age_min_days",
                                        "age_max_days", "power_mw", "power_tolerance_mw")},
        "power_measured_same_day": None if same_day is None else int(same_day),
        **{k: metadata.get(k) for k in ("wavelength_nm", "source_code_url", "raw_data_path", "mocorr_data_path")},
        "panel_names": ", ".join(panels) if panels else None,
        "recording_system": metadata.get("recording_system"),
        "manipulations": json.dumps(metadata["manipulations"]) if metadata.get("manipulations") else None,
        "response_calc": metadata.get("response_calc"),
        "notes": metadata.get("notes"),
        "metadata_json": json.dumps(metadata),
    }


def _panel_rows(ds_id: int, metadata: dict, summary: dict) -> list[tuple]:
    """A dataset's rows of dataset_panels: those entered, then the file's others."""
    form = metadata.get("panel_names") or []
    return [(ds_id, p, "form") for p in form] + [(ds_id, p, "file") for p in summary.get("panel_names") or [] if p not in form]


def _diagnostics(d: dict) -> dict:
    """A dataset (as `list_datasets` or `get_dataset` give it) with each of its panels
    saying whether it is of diagnostic odors (``diagnostic``: `is_diagnostic_panel`, of its
    name as shown, if it is renamed)."""
    d["panels"] = [{**p, "diagnostic": is_diagnostic_panel(p["panel"])} for p in d["panels"]]
    return d


def rename_panel(name: Optional[str], renames: dict[str, str]) -> Optional[str]:
    """A panel's name as shown (`PANEL_RENAMES`): as renamed, if it is."""
    return renames.get(name, name) if name is not None else None


def rename_in_text(text: Optional[str], renames: dict[str, str]) -> Optional[str]:
    """Text naming panels (as a dataset's title, 'glomeruli_diagnostics, megamat: ...') with
    each renamed panel's name (a whole word of it) as shown."""
    if not text or not renames:
        return text
    pattern = "|".join(re.escape(k) for k in sorted(renames, key=len, reverse=True))
    return re.sub(rf"(?<![\w-])(?:{pattern})(?![\w-])", lambda m: renames[m[0]], text)


def table_fingerprints(con: sqlite3.Connection) -> dict[str, dict]:
    """What each table of a database holds (to tell whether a backup is current, and what
    changed since): but the record of files read and written (`file_log`) and the clusterings
    kept (`clusterings`, a cache), each table's number of ``rows`` and a ``fingerprint`` of every
    one of them; of `DATASET_TABLES`, of their number alone; of ``settings``, but
    `VOLATILE_SETTINGS`."""
    out = {}
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                                        "AND name NOT IN ('file_log', 'clusterings') ORDER BY name")]
    for t in tables:
        h, n = hashlib.sha256(), 0
        if t in DATASET_TABLES:
            n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            h.update(str(n).encode())
        else:
            volatile = VOLATILE_SETTINGS if t == "settings" else ()
            where = f" WHERE key NOT IN ({', '.join('?' * len(volatile))})" if volatile else ""
            for row in con.execute(f"SELECT * FROM {t}{where} ORDER BY rowid", volatile):
                h.update(repr(tuple(row)).encode())
                n += 1
        out[t] = {"rows": n, "fingerprint": h.hexdigest()}
    return out


def fingerprint_of(tables: dict[str, dict]) -> str:
    """One fingerprint of `table_fingerprints`' (`content_fingerprint`)."""
    h = hashlib.sha256()
    for t, f in tables.items():
        h.update(f"\0{t}\0{f['fingerprint']}".encode())
    return h.hexdigest()


def content_fingerprint(con: sqlite3.Connection) -> str:
    """A fingerprint of what a database holds: of its `table_fingerprints`."""
    return fingerprint_of(table_fingerprints(con))


def _units_nullable(con: sqlite3.Connection) -> None:
    """The units table of a database from before files without flies, remade with its date
    and fly_num nullable (SQLite cannot drop a NOT NULL: the steps of its documentation for
    other changes to a table, the ids, so the responses of each unit, kept)."""
    create = SCHEMA[SCHEMA.index("CREATE TABLE IF NOT EXISTS units ("):]
    create = create[:create.index(");") + 2].replace("IF NOT EXISTS units (", "units_new (")
    con.commit()
    con.executescript(f"""PRAGMA foreign_keys = OFF;
        BEGIN;
        {create}
        INSERT INTO units_new (id, dataset_id, idx, date, fly_num, roi, roi_kind, bad, extra_json)
            SELECT id, dataset_id, idx, date, fly_num, roi, roi_kind, bad, extra_json FROM units;
        DROP TABLE units;
        ALTER TABLE units_new RENAME TO units;
        CREATE INDEX IF NOT EXISTS units_dataset ON units(dataset_id, idx);
        COMMIT;
        PRAGMA foreign_keys = ON;""")
    bad = con.execute("PRAGMA foreign_key_check").fetchall()
    if bad:
        raise sqlite3.IntegrityError(f"remaking the units table left {len(bad)} rows referring to nothing")


def _properties(row: dict) -> dict:
    """A row with the columns of what was looked up through chemutils (`PROPERTY_COLUMNS`),
    their ``<property>_measured`` as bools and ``<property>_details`` as read from JSON."""
    for p in PROPERTY_COLUMNS:
        row[f"{p}_measured"] = None if row[f"{p}_measured"] is None else bool(row[f"{p}_measured"])
        row[f"{p}_details"] = row[f"{p}_details"] and json.loads(row[f"{p}_details"])
    return row


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript(SCHEMA)
            for table, column, kind in ADDED_COLUMNS:
                if column not in {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}:
                    con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            if any(r["notnull"] for r in con.execute("PRAGMA table_info(units)") if r["name"] in ("date", "fly_num")):
                _units_nullable(con)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=60)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("PRAGMA synchronous = NORMAL")
        con.execute("PRAGMA temp_store = MEMORY")  # no temporary files outside the data folder (see sandbox.py)
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    # ------------------------------------------------------------------ insert
    def insert_dataset(
        self,
        *,
        created_at: str,
        title: str,
        metadata: dict,
        readme_md: str,
        readme_edited: bool,
        data_file: str,
        data_format: str,
        data_sha256: str,
        odor_yaml_files: list[str],
        experiment_xml_file: Optional[str],
        experiment_xml_info: Optional[dict],
        summary: dict,
        units: list[dict],
        trials: list[dict],
        values: np.ndarray,
        data_files: Optional[list[dict]] = None,
    ) -> int:
        """Store a dataset; its id. ``data_file`` and ``data_sha256`` are of its (first) data
        file, and ``data_files`` of each, if several were combined into it: [{name, sha256}]."""
        row = {
            "created_at": created_at, "title": title, **_metadata_columns(metadata), "readme_md": readme_md,
            "readme_edited": int(readme_edited), "data_file": data_file, "data_format": data_format, "data_sha256": data_sha256,
            "data_files": json.dumps(data_files) if data_files else None, "odor_yaml_files": json.dumps(odor_yaml_files),
            "experiment_xml_file": experiment_xml_file,
            "experiment_xml_info": json.dumps(experiment_xml_info) if experiment_xml_info else None,
            "n_flies": summary["n_flies"], "n_units": summary["n_units"], "n_trials": summary["n_trials"],
            "n_odors": summary["n_odors"], "repeats_min": summary.get("repeats_min"), "repeats_max": summary.get("repeats_max"),
            "first_fly_date": summary.get("first_date"), "last_fly_date": summary.get("last_date"),
            "roi_kind": summary.get("roi_kind"), "summary_json": json.dumps(summary),
        }
        with self.connect() as con:
            cur = con.execute(f"INSERT INTO datasets ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))
            ds_id = int(cur.lastrowid)
            con.executemany("INSERT OR IGNORE INTO dataset_panels VALUES (?,?,?)", _panel_rows(ds_id, metadata, summary))

            unit_ids = []
            for i, u in enumerate(units):
                c = con.execute(
                    "INSERT INTO units (dataset_id, idx, date, fly_num, roi, roi_kind, bad, extra_json) VALUES (?,?,?,?,?,?,?,?)",
                    (ds_id, i, u["date"], u["fly_num"], u["roi"], u["roi_kind"], u.get("bad"),
                     json.dumps(u["extra"]) if u.get("extra") else None),
                )
                unit_ids.append(c.lastrowid)
            trial_ids = []
            for j, t in enumerate(trials):
                c = con.execute(
                    "INSERT INTO trials (dataset_id, idx, panel, odor, components_json, repeat, extra_json) VALUES (?,?,?,?,?,?,?)",
                    (ds_id, j, t["panel"], t["odor"], json.dumps(t["components"]), t["repeat"], json.dumps(t.get("extra") or {})),
                )
                trial_ids.append(c.lastrowid)

            vals = np.asarray(values, dtype=np.float32)
            n_units, n_trials = vals.shape
            uid = np.repeat(np.asarray(unit_ids, dtype=np.int64), n_trials)
            tid = np.tile(np.asarray(trial_ids, dtype=np.int64), n_units)
            flat = vals.reshape(-1).astype(np.float64)
            vals_obj = [None if np.isnan(v) else float(v) for v in flat]
            con.executemany(
                "INSERT INTO responses (dataset_id, unit_id, trial_id, value) VALUES (?,?,?,?)",
                zip([ds_id] * len(vals_obj), uid.tolist(), tid.tolist(), vals_obj),
            )
            con.execute(
                "INSERT INTO matrices (dataset_id, n_units, n_trials, dtype, values_blob) VALUES (?,?,?,?,?)",
                (ds_id, n_units, n_trials, "<f4", sqlite3.Binary(np.ascontiguousarray(vals.astype("<f4")).tobytes())),
            )
        return ds_id

    # ------------------------------------------------------------------- query
    def list_datasets(self) -> list[dict]:
        with self.connect() as con:
            rows = con.execute(
                """SELECT id, created_at, title, uploader_name, indicator, driver, coding_unit, panel_names,
                          recording_system, manipulations, response_calc, n_flies, n_units, n_trials, n_odors, repeats_min, repeats_max,
                          first_fly_date, last_fly_date, roi_kind, data_file, data_sha256, data_files,
                          json_extract(metadata_json, '$.temporary') AS temporary
                   FROM datasets ORDER BY last_fly_date DESC, id DESC"""
            ).fetchall()
            panels = con.execute("SELECT dataset_id, panel, source FROM dataset_panels ORDER BY rowid").fetchall()
        renames = self.panel_renames()
        by_ds: dict[int, list[dict]] = {}
        for p in panels:
            by_ds.setdefault(p["dataset_id"], []).append({"panel": p["panel"], "source": p["source"]})
        links = self._permalink_slugs()
        return [_diagnostics(self._renamed({**_parsed(dict(r)), "panels": by_ds.get(r["id"], []), "permalink": links.get(r["id"])},
                                           renames)) for r in rows]

    def panel_renames(self) -> dict[str, str]:
        """Panels shown under other names (the setting `PANEL_RENAMES`): {name in the data: name shown}."""
        s = self.get_setting(PANEL_RENAMES)
        return json.loads(s["value"]) if s else {}

    @staticmethod
    def _renamed(d: dict, renames: dict[str, str]) -> dict:
        """A dataset (as `list_datasets` or `get_dataset` give it) with its panels as shown
        (`rename_panel`): in its panels (one of each name), title, panel names and, if there,
        metadata and summary."""
        if not renames:
            return d
        seen = set()
        panels = []
        for p in d.get("panels") or []:
            name = rename_panel(p["panel"], renames)
            if (name, p["source"]) not in seen:
                seen.add((name, p["source"]))
                panels.append({**p, "panel": name})
        d = {**d, "panels": panels, "title": rename_in_text(d.get("title"), renames),
             "panel_names": rename_in_text(d.get("panel_names"), renames)}
        if "metadata" in d:
            d["metadata"] = {**d["metadata"], "panel_names": list(dict.fromkeys(
                rename_panel(n, renames) for n in d["metadata"].get("panel_names") or []))}
        if "summary" in d:
            sm = d["summary"]
            d["summary"] = {**sm, "panel_names": list(dict.fromkeys(rename_panel(n, renames) for n in sm.get("panel_names") or [])),
                            "panels": [{**p, "panel": rename_panel(p.get("panel"), renames)} for p in sm.get("panels") or []]}
        return d

    def data_panels(self) -> dict[str, set[int]]:
        """Every panel of the datasets' trials, by its name in the data (not renamed): the datasets with it."""
        with self.connect() as con:
            rows = con.execute("SELECT DISTINCT panel, dataset_id FROM trials WHERE panel IS NOT NULL").fetchall()
        out: dict[str, set[int]] = {}
        for r in rows:
            out.setdefault(r["panel"], set()).add(r["dataset_id"])
        return out

    def dataset_flies(self) -> dict[int, set[tuple]]:
        """Each dataset's flies, as `ingest.fly_key` (date, fly_num and their ROIs' other
        levels: e.g. each side of a fly's brain, one) (none for one stored without flies)."""
        with self.connect() as con:
            rows = con.execute("SELECT DISTINCT dataset_id, date, fly_num, extra_json FROM units WHERE date IS NOT NULL").fetchall()
        out: dict[int, set[tuple]] = {}
        for r in rows:
            out.setdefault(r["dataset_id"], set()).add(fly_key(r["date"], r["fly_num"], json.loads(r["extra_json"] or "{}")))
        return out

    def calculations(self, datasets: Optional[list[dict]] = None) -> list[list[int]]:
        """Sets of datasets that are the same recordings calculated otherwise: all and only
        the same flies (`dataset_flies`), of the same uploader, coding unit and manipulations
        (as `main._duplicates` matches them), each with a response calculation of its own
        (`metadata.other_calculation`, as uploads and edits are refused otherwise), each set's
        ids in order of upload (by number), the sets in order of their first. Of `datasets`
        (as `list_datasets` gives them), if given, else of all."""
        flies = self.dataset_flies()
        ds = sorted(datasets if datasets is not None else self.list_datasets(), key=lambda d: d["id"])
        sets: list[list[dict]] = []
        for d in ds:
            if not flies.get(d["id"]) or not (d.get("response_calc") or "").strip():
                continue
            for s in sets:
                e = s[0]
                if (flies[e["id"]] == flies[d["id"]] and same_name(e["uploader_name"], d["uploader_name"])
                        and same_unit(e["coding_unit"], d["coding_unit"]) and same_manipulations(e["manipulations"], d["manipulations"])
                        and all(other_calculation(x.get("response_calc"), d.get("response_calc")) for x in s)):
                    s.append(d)
                    break
            else:
                sets.append([d])
        return [[d["id"] for d in s] for s in sets if len(s) > 1]

    def default_calculations(self, datasets: Optional[list[dict]] = None) -> list[dict]:
        """Each set of the same recordings calculated otherwise (`calculations`, of `datasets`
        if given), with its default calculation: ``{"ids", "default"}``, the default the one
        last chosen as it (`set_default_calculations`), else the first uploaded. The default
        is the one listed in Browse and Compare, and merged (`merge.one_calculation`)."""
        s = self.get_setting(DEFAULT_CALCS)
        chosen = json.loads(s["value"]) if s else []
        return [{"ids": ids, "default": next((i for i in reversed(chosen) if i in ids), ids[0])}
                for ids in self.calculations(datasets)]

    def set_default_calculations(self, ds_ids: list[int], when: str) -> list[Optional[list[int]]]:
        """Choose datasets as the default calculations of their recordings
        (`default_calculations`), each of other recordings. Returns each one's set (its ids),
        in the order given, None for one that is no other calculation's recordings; then, or
        if two are of the same recordings, it chooses none of them."""
        datasets = self.list_datasets()
        sets = self.calculations(datasets)
        found = [next((s for s in sets if i in s), None) for i in ds_ids]
        if None in found or len({s[0] for s in found}) < len(found):
            return found
        s = self.get_setting(DEFAULT_CALCS)
        stored, theirs = {d["id"] for d in datasets}, {i for ids in found for i in ids}
        chosen = [i for i in (json.loads(s["value"]) if s else []) if i in stored and i not in theirs]
        self.set_setting(DEFAULT_CALCS, json.dumps([*chosen, *ds_ids]), when)
        return found

    def roi_names(self, ds_id: int) -> set[str]:
        """The names of a dataset's ROIs, as in its data (those of every fly)."""
        with self.connect() as con:
            return {r[0] for r in con.execute("SELECT DISTINCT roi FROM units WHERE dataset_id = ?", (ds_id,))}

    def get_dataset(self, ds_id: int, as_shown: bool = True) -> Optional[dict]:
        """A dataset's row, parsed; its panels as shown (`panel_renames`) unless not `as_shown`."""
        with self.connect() as con:
            r = con.execute("SELECT * FROM datasets WHERE id = ?", (ds_id,)).fetchone()
            if r is None:
                return None
            panels = con.execute(
                "SELECT panel, source FROM dataset_panels WHERE dataset_id = ? ORDER BY rowid", (ds_id,)
            ).fetchall()
        d = dict(r)
        d["metadata"] = json.loads(d.pop("metadata_json"))
        d["summary"] = json.loads(d.pop("summary_json"))
        d = _parsed(d)
        d["odor_yaml_files"] = json.loads(d.get("odor_yaml_files") or "[]")
        d["experiment_xml_info"] = json.loads(d["experiment_xml_info"]) if d.get("experiment_xml_info") else None
        d["panels"] = [dict(p) for p in panels]
        d["permalink"] = self.permalink_of(ds_id)
        return _diagnostics(self._renamed(d, self.panel_renames()) if as_shown else d)

    def get_matrix_arrays(self, ds_id: int) -> Optional[dict]:
        """Units, trials and the float32 response matrix (n_units, n_trials) of a dataset.

        Trials are without row levels that say nothing (`ingest.uninformative_levels`),
        also for datasets stored before those were dropped on upload, and their panels as
        shown (`panel_renames`).
        """
        renames = self.panel_renames()
        with self.connect() as con:
            m = con.execute("SELECT * FROM matrices WHERE dataset_id = ?", (ds_id,)).fetchone()
            if m is None:
                return None
            units = con.execute(
                "SELECT date, fly_num, roi, roi_kind, bad, extra_json FROM units WHERE dataset_id = ? ORDER BY idx", (ds_id,)
            ).fetchall()
            trials = con.execute(
                "SELECT panel, odor, components_json, repeat, extra_json FROM trials WHERE dataset_id = ? ORDER BY idx",
                (ds_id,),
            ).fetchall()
        values = np.frombuffer(bytes(m["values_blob"]), dtype="<f4").reshape(m["n_units"], m["n_trials"])
        return {
            "units": [{**{k: u[k] for k in ("date", "fly_num", "roi", "roi_kind")}, "bad": None if u["bad"] is None else bool(u["bad"]),
                       "extra": json.loads(u["extra_json"] or "{}")} for u in units],
            "trials": drop_uninformative([
                {
                    "panel": rename_panel(t["panel"], renames),
                    "odor": t["odor"],
                    "components": json.loads(t["components_json"]),
                    "repeat": t["repeat"],
                    "extra": json.loads(t["extra_json"]),
                }
                for t in trials
            ]),
            "values": values,
        }

    def get_trials(self, ds_id: int) -> list[dict]:
        """A dataset's trials (panel, odor, components), in order, as in `get_matrix_arrays`."""
        renames = self.panel_renames()
        with self.connect() as con:
            rows = con.execute(
                "SELECT panel, odor, components_json, extra_json FROM trials WHERE dataset_id = ? ORDER BY idx", (ds_id,)
            ).fetchall()
        trials = drop_uninformative([
            {"panel": r["panel"], "odor": r["odor"], "components": json.loads(r["components_json"]),
             "extra": json.loads(r["extra_json"])}
            for r in rows
        ])
        return [{"panel": rename_panel(t["panel"], renames), "odor": t["odor"], "components": t["components"]} for t in trials]

    def odor_strings(self) -> set[str]:
        """Every odor string (one odor, as in `get_trials`' components) of every dataset."""
        with self.connect() as con:
            rows = con.execute("SELECT DISTINCT components_json FROM trials").fetchall()
        return {c for r in rows for c in json.loads(r["components_json"])}

    def get_matrix(self, ds_id: int) -> Optional[dict]:
        m = self.get_matrix_arrays(ds_id)
        if m is None:
            return None
        values = m.pop("values")
        return {
            **m,
            "shape": list(values.shape),
            "dtype": "float32",
            "values_b64": base64.b64encode(values.tobytes()).decode("ascii"),
        }

    def options(self) -> dict[str, list[str]]:
        def distinct(sql: str) -> list[str]:
            return [r[0] for r in con.execute(sql).fetchall() if r[0]]

        with self.connect() as con:
            return {
                "indicators": distinct("SELECT DISTINCT indicator FROM datasets ORDER BY indicator"),
                "drivers": distinct("SELECT DISTINCT driver FROM datasets ORDER BY driver"),
                "coding_units": distinct("SELECT DISTINCT coding_unit FROM datasets ORDER BY coding_unit"),
                "panels": distinct("SELECT DISTINCT panel FROM dataset_panels ORDER BY panel"),
                "recording_systems": distinct("SELECT DISTINCT recording_system FROM datasets ORDER BY recording_system"),
                "uploaders": distinct("SELECT DISTINCT uploader_name FROM datasets ORDER BY uploader_name"),
                "genotypes": distinct("SELECT DISTINCT genotype FROM datasets ORDER BY genotype"),
                "response_calcs": distinct("SELECT response_calc FROM datasets GROUP BY response_calc ORDER BY count(*) DESC, response_calc"),
                **self._manipulation_options(con),
            }

    @staticmethod
    def _manipulation_options(con: sqlite3.Connection) -> dict[str, list[str]]:
        """The names (keys) of the datasets' manipulations, and their values, each as first
        written (whatever its case), sorted."""
        keys: dict[str, str] = {}
        values: dict[str, str] = {}
        for r in con.execute("SELECT manipulations FROM datasets WHERE manipulations IS NOT NULL ORDER BY id"):
            for m in json.loads(r[0]):
                keys.setdefault(m["key"].casefold(), m["key"])
                if m.get("value") is not None:
                    values.setdefault(m["value"].casefold(), m["value"])
        return {"manipulation_keys": sorted(keys.values(), key=str.casefold),
                "manipulation_values": sorted(values.values(), key=str.casefold)}

    def update_data_paths(self, ds_id: int, paths: dict[str, Optional[str]]) -> dict:
        """Set some of a dataset's data paths (raw_data_path, mocorr_data_path), in their
        columns and its metadata; returns the metadata."""
        assert paths and set(paths) <= {"raw_data_path", "mocorr_data_path"}
        with self.connect() as con:
            r = con.execute("SELECT metadata_json FROM datasets WHERE id = ?", (ds_id,)).fetchone()
            metadata = {**json.loads(r["metadata_json"]), **paths}
            con.execute(f"UPDATE datasets SET {', '.join(f'{k} = ?' for k in paths)}, metadata_json = ? WHERE id = ?",
                        (*paths.values(), json.dumps(metadata), ds_id))
        return metadata

    def update_metadata(self, ds_id: int, metadata: dict, title: str, readme_md: Optional[str] = None) -> None:
        """Replace a dataset's metadata as entered (`metadata.Metadata`, dumped): its columns,
        title and panels; and its README, if given (one generated from it, so not edited)."""
        with self.connect() as con:
            summary = json.loads(con.execute("SELECT summary_json FROM datasets WHERE id = ?", (ds_id,)).fetchone()["summary_json"])
            row = {"title": title, **_metadata_columns(metadata), **({"readme_md": readme_md} if readme_md is not None else {})}
            con.execute(f"UPDATE datasets SET {', '.join(f'{k} = ?' for k in row)} WHERE id = ?", (*row.values(), ds_id))
            con.execute("DELETE FROM dataset_panels WHERE dataset_id = ?", (ds_id,))
            con.executemany("INSERT OR IGNORE INTO dataset_panels VALUES (?,?,?)", _panel_rows(ds_id, metadata, summary))

    def update_readme(self, ds_id: int, readme_md: str) -> None:
        """Replace a dataset's README (marking it as edited)."""
        with self.connect() as con:
            con.execute("UPDATE datasets SET readme_md = ?, readme_edited = 1 WHERE id = ?", (readme_md, ds_id))

    def delete_dataset(self, ds_id: int, before_commit: Optional[Callable[[], None]] = None,
                       permalink_keys: Optional[dict] = None, when: Optional[str] = None,
                       progress: Optional[Callable[[int, int], None]] = None) -> bool:
        """Delete a dataset and all its rows, its permalink (if any) orphaned; False if there
        is no such dataset.

        Args:
            before_commit: called once the rows are deleted but before that is committed;
                nothing is deleted if it raises.
            permalink_keys: what its permalink keeps of it (`permalinks.dataset_keys`), as it
                is deleted; `when`: then.
            progress: called with (ROIs whose responses are deleted, of how many) as they are
                (a few hundred at a time: millions of responses take half a minute or so).
        """
        when = when or dt.datetime.now().isoformat(timespec="seconds")
        with self.connect() as con:
            con.execute("PRAGMA cache_size = -262144")  # (256 MB: a big one's millions of responses deleted in half the time)
            units = [r[0] for r in con.execute("SELECT id FROM units WHERE dataset_id = ? ORDER BY id", (ds_id,))]
            for i in range(0, len(units), 200):  # (its responses before it, as the cascade would, but saying how far it is)
                if progress:
                    progress(i, len(units))
                chunk = units[i:i + 200]
                con.execute(f"DELETE FROM responses WHERE unit_id IN ({','.join('?' * len(chunk))})", chunk)
            if progress:
                progress(len(units), len(units))
            if permalink_keys is not None:
                con.execute("UPDATE permalinks SET keys_json = ? WHERE dataset_id = ?", (json.dumps(permalink_keys), ds_id))
            con.execute("UPDATE permalinks SET dataset_id = NULL, orphaned_at = ?, updated_at = ? WHERE dataset_id = ?",
                        (when, when, ds_id))
            cur = con.execute("DELETE FROM datasets WHERE id = ?", (ds_id,))
            if cur.rowcount and before_commit:
                before_commit()
            return cur.rowcount > 0

    # -------------------------------------------------------------- permalinks
    @staticmethod
    def _permalink(r: sqlite3.Row) -> dict:
        return {"slug": r["slug"], "dataset_id": r["dataset_id"], "custom": bool(r["custom"]), "keys": json.loads(r["keys_json"]),
                "created_at": r["created_at"], "updated_at": r["updated_at"], "orphaned_at": r["orphaned_at"]}

    def _permalink_slugs(self) -> dict[int, str]:
        with self.connect() as con:
            return {r[0]: r[1] for r in con.execute("SELECT dataset_id, slug FROM permalinks WHERE dataset_id IS NOT NULL")}

    def list_permalinks(self) -> list[dict]:
        """Every permalink (see permalinks.py), the orphaned last, each newest first."""
        with self.connect() as con:
            rows = con.execute("SELECT * FROM permalinks ORDER BY dataset_id IS NULL, coalesce(orphaned_at, created_at) DESC, slug").fetchall()
        return [self._permalink(r) for r in rows]

    def get_permalink(self, slug: str) -> Optional[dict]:
        with self.connect() as con:
            r = con.execute("SELECT * FROM permalinks WHERE slug = ?", (slug,)).fetchone()
        return self._permalink(r) if r else None

    def permalink_of(self, ds_id: int) -> Optional[dict]:
        """A dataset's permalink, if it has one."""
        with self.connect() as con:
            r = con.execute("SELECT * FROM permalinks WHERE dataset_id = ?", (ds_id,)).fetchone()
        return self._permalink(r) if r else None

    def set_permalink(self, slug: str, ds_id: int, keys: dict, custom: bool, when: str, old: Optional[str] = None) -> None:
        """Name a dataset's permalink `slug`: a new one, or its permalink `old` renamed (to
        itself, or an orphaned one taken over: then pointed to it), keeping `keys`
        (`permalinks.dataset_keys`).

        Raises:
            sqlite3.IntegrityError: if `slug` is another permalink's, or the dataset has another.
        """
        with self.connect() as con:
            if old is None:
                con.execute("INSERT INTO permalinks (slug, dataset_id, custom, keys_json, created_at, updated_at) VALUES (?,?,?,?,?,?)",
                            (slug, ds_id, int(custom), json.dumps(keys), when, when))
            else:
                cur = con.execute("UPDATE permalinks SET slug = ?, dataset_id = ?, custom = ?, keys_json = ?, updated_at = ?, "
                                  "orphaned_at = NULL WHERE slug = ?", (slug, ds_id, int(custom), json.dumps(keys), when, old))
                if not cur.rowcount:
                    raise sqlite3.IntegrityError(f"no permalink {old!r}")

    def update_permalink_keys(self, ds_id: int, keys: dict, when: str) -> None:
        """What a dataset's permalink (if any) keeps of it, as it is now (its details edited)."""
        with self.connect() as con:
            con.execute("UPDATE permalinks SET keys_json = ?, updated_at = ? WHERE dataset_id = ?", (json.dumps(keys), when, ds_id))

    def delete_permalink(self, slug: str) -> Optional[bool]:
        """Delete an orphaned permalink: True; False if it points to a dataset (not deleted);
        None if there is none of that name."""
        with self.connect() as con:
            r = con.execute("SELECT dataset_id FROM permalinks WHERE slug = ?", (slug,)).fetchone()
            if r is None:
                return None
            if r["dataset_id"] is not None:
                return False
            con.execute("DELETE FROM permalinks WHERE slug = ?", (slug,))
            return True

    # -------------------------------------------------------------- clusterings
    def get_clusterings(self, ds_id: int, keys: list[str], when: str) -> dict[str, tuple[bytes, bytes]]:
        """Those of `keys` kept for a dataset: key -> (order, merges) blobs; each found used `when`."""
        out = {}
        with self.connect() as con:
            for k in dict.fromkeys(keys):
                r = con.execute("SELECT order_blob, merges_blob FROM clusterings WHERE dataset_id = ? AND key = ?", (ds_id, k)).fetchone()
                if r is not None:
                    out[k] = (bytes(r["order_blob"]), bytes(r["merges_blob"]))
                    con.execute("UPDATE clusterings SET used_at = ? WHERE dataset_id = ? AND key = ?", (when, ds_id, k))
        return out

    def save_clustering(self, ds_id: int, key: str, order: bytes, merges: bytes, when: str, keep: int = 24) -> bool:
        """Keep a clustering of a dataset (replacing one of the same key), and only its `keep`
        most recently used; False if there is no such dataset."""
        with self.connect() as con:
            if con.execute("SELECT 1 FROM datasets WHERE id = ?", (ds_id,)).fetchone() is None:
                return False
            con.execute("INSERT INTO clusterings (dataset_id, key, order_blob, merges_blob, created_at, used_at) VALUES (?,?,?,?,?,?) "
                        "ON CONFLICT (dataset_id, key) DO UPDATE SET order_blob = excluded.order_blob, "
                        "merges_blob = excluded.merges_blob, used_at = excluded.used_at", (ds_id, key, order, merges, when, when))
            con.execute("DELETE FROM clusterings WHERE dataset_id = ? AND key NOT IN (SELECT key FROM clusterings "
                        "WHERE dataset_id = ? ORDER BY used_at DESC, rowid DESC LIMIT ?)", (ds_id, ds_id, keep))
        return True

    # ------------------------------------------------------------------- odors
    def list_odors(self) -> list[dict]:
        """Every odor, with the InChI of its CID (None until fetched from PubChem), and what
        was looked up for it through chemutils (the columns of `PROPERTY_COLUMNS`: see
        `save_property`)."""
        cols = ", ".join(f"pubchem.{c}" for p, col in PROPERTY_COLUMNS.items()
                         for c in (col, f"{p}_source", f"{p}_at", f"{p}_measured", f"{p}_details"))
        with self.connect() as con:
            rows = con.execute(
                f"SELECT odors.*, pubchem.inchi, {cols} FROM odors LEFT JOIN pubchem USING (cid) ORDER BY name_key"
            ).fetchall()
        out = []
        for r in rows:
            d = _properties(dict(r))
            del d["name_key"]
            d["aliases"] = json.loads(d["aliases"])
            out.append(d)
        return out

    def apply_odor_sync(self, *, added: list[dict], changed: list[tuple[int, dict]], deleted: list[int],
                        source: str, fingerprint: str, details: dict, when: str) -> int:
        """Insert, update and delete odors (dicts with `ODOR_COLUMNS`), and log it, in one transaction.

        Returns:
            id of the odor_syncs row.
        """
        def values(r: dict) -> list:
            return [json.dumps(r[c]) if c == "aliases" else r[c] for c in ODOR_COLUMNS]

        cols = ", ".join(ODOR_COLUMNS)
        with self.connect() as con:
            for r in added:
                con.execute(
                    f"INSERT INTO odors ({cols}, name_key, created_at, updated_at) VALUES ({', '.join('?' * len(ODOR_COLUMNS))}, ?, ?, ?)",
                    (*values(r), r["name"].casefold(), when, when),
                )
            for odor_id, r in changed:
                con.execute(
                    f"UPDATE odors SET {', '.join(f'{c} = ?' for c in ODOR_COLUMNS)}, name_key = ?, updated_at = ? WHERE id = ?",
                    (*values(r), r["name"].casefold(), when, odor_id),
                )
            con.executemany("DELETE FROM odors WHERE id = ?", [(i,) for i in deleted])
            cur = con.execute(
                """INSERT INTO odor_syncs (applied_at, applied_by, source, fingerprint, n_added, n_changed, n_deleted,
                   details_json) VALUES (?,'',?,?,?,?,?,?)""",
                (when, source, fingerprint, len(added), len(changed), len(deleted), json.dumps(details)),
            )
            return int(cur.lastrowid)

    def inchis(self) -> dict[int, str]:
        """CID -> InChI, for every CID one was fetched for."""
        with self.connect() as con:
            return {r["cid"]: r["inchi"] for r in con.execute("SELECT cid, inchi FROM pubchem")}

    def save_inchis(self, inchis: dict[int, str], when: str) -> None:
        with self.connect() as con:
            con.executemany(
                "INSERT INTO pubchem (cid, inchi, fetched_at) VALUES (?,?,?) "
                "ON CONFLICT (cid) DO UPDATE SET inchi = excluded.inchi, fetched_at = excluded.fetched_at",
                [(cid, inchi, when) for cid, inchi in inchis.items()],
            )

    def save_property(self, cid: int, prop: str, found: Optional[dict], when: str, chemutils: Optional[str] = None) -> None:
        """Save a property looked up for a CID with an InChI (`chemprops.look_up`).

        Args:
            prop: of `PROPERTY_COLUMNS`.
            found: ``{"value", "source"}``, and optionally ``"measured"`` and ``"details"``
                (see `chemprops.look_up`), or None if there is none (kept, with when it was
                looked up, so that it is not looked up again).
            chemutils: the chemutils that looked it up (`chemprops.installed`).
        """
        found = found or {}
        measured, details = found.get("measured"), found.get("details")
        with self.connect() as con:
            con.execute(f"UPDATE pubchem SET {PROPERTY_COLUMNS[prop]} = ?, {prop}_source = ?, {prop}_at = ?, "
                        f"{prop}_chemutils = ?, {prop}_measured = ?, {prop}_details = ? WHERE cid = ?",
                        (found.get("value"), found.get("source"), when, chemutils, None if measured is None else int(measured),
                         json.dumps(details) if details else None, cid))

    def property_lookups(self) -> dict[str, list[dict]]:
        """For each property looked up through chemutils (`PROPERTY_COLUMNS`), of the odor
        table's CIDs: how many were looked up (``n``) and found (``found``) with each
        chemutils (``chemutils``, None for those looked up before it was kept)."""
        with self.connect() as con:
            return {prop: [dict(r) for r in con.execute(
                f"SELECT {prop}_chemutils AS chemutils, count(*) AS n, count({col}) AS found FROM pubchem "
                f"WHERE {prop}_at IS NOT NULL AND cid IN (SELECT cid FROM odors) GROUP BY 1 ORDER BY 1")]
                for prop, col in PROPERTY_COLUMNS.items()}

    def save_vcf_property(self, cid: int, inchi: str, prop: str, found: Optional[dict], when: str,
                          chemutils: Optional[str] = None) -> None:
        """Save a property of a chemical of VCF's (vcf.py) looked up through chemutils, by its
        CID and the InChI it was looked up by: as `save_property` takes them (`prop` of
        `chemprops.PROPERTIES`), kept apart from the odor table's."""
        found = found or {}
        measured, details = found.get("measured"), found.get("details")
        with self.connect() as con:
            con.execute("INSERT OR REPLACE INTO vcf_properties (cid, prop, inchi, value, source, measured, details, looked_up_at, "
                        "chemutils) VALUES (?,?,?,?,?,?,?,?,?)",
                        (cid, prop, inchi, found.get("value"), found.get("source"), None if measured is None else int(measured),
                         json.dumps(details) if details else None, when, chemutils))

    def vcf_properties(self, cids: Iterable[int]) -> dict[int, dict[str, dict]]:
        """CID -> property -> what was looked up of it for VCF (`save_vcf_property`): ``value``
        (None if none was found), ``source``, ``measured`` (a bool, or None), ``details``,
        ``at`` (when) and ``chemutils``; of those of `cids` with any."""
        cids = sorted(set(cids))
        out: dict[int, dict[str, dict]] = {}
        with self.connect() as con:
            for i in range(0, len(cids), 500):
                chunk = cids[i:i + 500]
                for r in con.execute(f"SELECT * FROM vcf_properties WHERE cid IN ({', '.join('?' * len(chunk))})", chunk):
                    out.setdefault(r["cid"], {})[r["prop"]] = {
                        "value": r["value"], "source": r["source"], "measured": None if r["measured"] is None else bool(r["measured"]),
                        "details": r["details"] and json.loads(r["details"]), "at": r["looked_up_at"], "chemutils": r["chemutils"]}
        return out

    def odor_syncs(self, limit: int = 50, source: Optional[str] = None) -> list[dict]:
        """Most recent odor syncs first (optionally only those from `source`)."""
        with self.connect() as con:
            rows = con.execute(
                "SELECT * FROM odor_syncs WHERE ? IS NULL OR source = ? ORDER BY id DESC LIMIT ?", (source, source, limit)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            del d["applied_by"]
            d["details"] = json.loads(d.pop("details_json"))
            out.append(d)
        return out

    # ---------------------------------------------------------------- settings
    def get_setting(self, key: str) -> Optional[dict]:
        """A site-wide setting (``{'value', 'updated_at'}``), or None if it is not set."""
        with self.connect() as con:
            r = con.execute("SELECT value, updated_at FROM settings WHERE key = ?", (key,)).fetchone()
        return dict(r) if r else None

    def set_setting(self, key: str, value: Optional[str], when: str) -> None:
        """Set a site-wide setting, or clear it (`value` None)."""
        with self.connect() as con:
            if value is None:
                con.execute("DELETE FROM settings WHERE key = ?", (key,))
            else:
                con.execute("INSERT INTO settings (key, value, updated_at) VALUES (?,?,?) ON CONFLICT (key) DO UPDATE "
                            "SET value = excluded.value, updated_at = excluded.updated_at", (key, value, when))

    # ---------------------------------------------------------- reference data
    def list_references(self) -> list[dict]:
        """The reference datasets added in the Admin tab, in the order they were added."""
        with self.connect() as con:
            return [dict(r) for r in con.execute("SELECT * FROM reference_datasets ORDER BY created_at, id")]

    def add_reference(self, ref: dict) -> None:
        """Add a reference dataset (a dict with `REFERENCE_COLUMNS`)."""
        with self.connect() as con:
            con.execute(f"INSERT INTO reference_datasets ({', '.join(REFERENCE_COLUMNS)}) VALUES ({', '.join('?' * len(REFERENCE_COLUMNS))})",
                        [ref.get(c) for c in REFERENCE_COLUMNS])

    def update_reference(self, ref: dict) -> None:
        """Change a reference dataset's settings (a dict with `REFERENCE_COLUMNS`, by its id)."""
        cols = [c for c in REFERENCE_COLUMNS if c != "id"]
        with self.connect() as con:
            con.execute(f"UPDATE reference_datasets SET {', '.join(f'{c} = ?' for c in cols)} WHERE id = ?",
                        [ref.get(c) for c in cols] + [ref["id"]])

    def delete_reference(self, ref_id: str) -> bool:
        with self.connect() as con:
            return con.execute("DELETE FROM reference_datasets WHERE id = ?", (ref_id,)).rowcount > 0

    # ------------------------------------------------------------------- users
    @staticmethod
    def _user(r: sqlite3.Row) -> dict:
        return {"name": r["name"], "updated_at": r["updated_at"], **{k: json.loads(r[k]) for k in USER_DIR_COLUMNS}}

    def get_user(self, name: str) -> Optional[dict]:
        """A user's folders (lists of paths relative to tensor, by `USER_DIR_COLUMNS`), by name in any case."""
        with self.connect() as con:
            r = con.execute("SELECT * FROM users WHERE name_key = ?", (name.casefold(),)).fetchone()
        return self._user(r) if r else None

    def save_user(self, name: str, dirs: dict[str, list[str]], when: str) -> dict:
        """Create or replace a user's folders; returns them as `get_user` does."""
        values = [json.dumps(dirs.get(k) or []) for k in USER_DIR_COLUMNS]
        with self.connect() as con:
            con.execute(
                f"""INSERT INTO users (name, name_key, {', '.join(USER_DIR_COLUMNS)}, updated_at) VALUES (?,?,?,?,?,?)
                    ON CONFLICT (name_key) DO UPDATE SET name = excluded.name,
                    {', '.join(f'{k} = excluded.{k}' for k in USER_DIR_COLUMNS)}, updated_at = excluded.updated_at""",
                (name, name.casefold(), *values, when),
            )
            r = con.execute("SELECT * FROM users WHERE name_key = ?", (name.casefold(),)).fetchone()
        return self._user(r)

    def fingerprint(self) -> str:
        """See `content_fingerprint`."""
        with self.connect() as con:
            return content_fingerprint(con)

    def table_fingerprints(self) -> dict[str, dict]:
        """See `table_fingerprints`."""
        with self.connect() as con:
            return table_fingerprints(con)

    # ---------------------------------------------------------------- file log
    def file_log(self) -> list[dict]:
        """The files the server has read or written in its own folders (see filelog.py)."""
        with self.connect() as con:
            return [dict(r) for r in con.execute("SELECT path, read, wrote, first_at FROM file_log ORDER BY path")]

    def record_files(self, files: dict[str, int], when: Optional[str]) -> None:
        """Note files read (bit 1) and written (bit 2), each first `when` unless noted before."""
        with self.connect() as con:
            con.executemany(
                "INSERT INTO file_log (path, read, wrote, first_at) VALUES (?,?,?,?) ON CONFLICT (path) DO UPDATE "
                "SET read = max(read, excluded.read), wrote = max(wrote, excluded.wrote)",
                [(p, bits & 1, bits >> 1 & 1, when) for p, bits in files.items()])
