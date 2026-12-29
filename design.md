# Design

How the app is put together, and why: the decisions that shape the code, how the Compare
tab's statistics are tested, where each part lives, how data is stored, and the HTTP API
between the frontend and the server. Using the app is described in
[README.md](README.md), hosting it in [DEPLOY.md](DEPLOY.md).

## Main decisions

- **One small server, the heavy work in the browser.** A single Starlette app, served by
  uvicorn with one worker (one process avoids SQLite write contention), keeps everything
  in SQLite plus files under `data/`, in one container. The server parses, validates,
  stores and serves matrices; displaying, clustering and figure export all happen in the
  browser. The frontend is plain JavaScript modules, with no build step and no
  dependencies (the figure export writes its PDFs itself for that reason), but MathJax,
  for labels' math (below), and three.js, for the AL atlas tab's 3D view, each vendored as
  its one self-contained file (three.js 0.170.0's `three.module.min.js`, MIT, loaded only
  when that tab is first shown).
- **Intranet only, no login.** The network is trusted and nothing secret is entered, so
  users are just names: a user's tensor folders are saved on the server under their
  name, upload form defaults in the browser (localStorage). It is plain HTTP unless a
  reverse proxy adds TLS (DEPLOY.md, section 6), hence the browser warnings in the
  README, and web workers cannot share memory (that needs HTTPS and cross-origin
  isolation), which shapes the clustering below. The question the Admin tab asks first
  (are you Tom, Jon or Betty, or did one of them ask you) is a reminder, not a lock; a
  reverse proxy can put a password on `/api/admin`, which is also where datasets are
  deleted. A deleted dataset's folder is moved to `data/deleted/<id>/` in the same
  transaction that deletes its rows, rather than erased, as no one has to log in to do it.
- **Uploads are staged.** A dropped file is parsed and validated into
  `data/staging/<id>/` and shown before anything is stored. Several dropped together are
  one dataset (`ingest.combine`): each validated on its own, then their ROIs side by side
  over the union of their trials (NaN where a file lacks one; odor levels and `is_pair`
  a file dropped as saying nothing taken as solvent and False), each file kept; a ROI in
  two of them, or other column or row levels, are refused, as a fly of one person's in two
  datasets would be. Odor YAMLs, the
  `Experiment.xml`, tensor lookups and README generation all act on the staged upload,
  and only the final commit writes to the database and `data/datasets/<id>/`. Stages
  never saved are deleted after `OLFDB_STAGE_TTL_HOURS`. Validation collects every
  problem it can find, so a file can be fixed in one go.
- **Original files are kept verbatim** (data file, odor YAMLs, `Experiment.xml`), and
  every form value is stored on its own (database and `metadata.json`), apart from the
  README, which can be edited freely, at upload and later from the dataset's page (its
  file and database copy both overwritten, once the user confirms, unless it changed
  since the edit began). The form values can be edited later too (all but the files),
  checked as an upload's and saved likewise; what follows from them (title, panels, and
  a README not edited by hand) is made again, and `metadata.json` keeps each edit, with
  each field before and after. Anything parsed from them can be redone.
- **Each matrix is stored twice**: as a long `responses` table (one row per cell) for
  SQL queries, and as a float32 blob (`matrices`) for fast serving to the viewer.
- **Row levels that say nothing are dropped on upload** (`ingest.uninformative_levels`),
  and from the trials of datasets stored before that whenever they are read
  (`ingest.drop_uninformative`), so old and new datasets are shown and downloaded alike.
- **Odor strings follow `hong2p.olf`**, whose conventions, abbreviations and mixture
  formatting `app/odors.py` uses, so matrices written by hong2p-based analysis can be
  uploaded as they are. hong2p is installed without its `all` extra (none of its heavy
  dependencies). Uploaded odor strings are parsed more strictly than hong2p parses them,
  to tell users what is wrong with one.
- **Tensor is read by the server**, mounted read-only, with users' folders given
  relative to its top, so the same paths work from any computer and the browser never
  has to reach the NAS. Flies are looked for in hong2p's layout
  (`<folder>/<date>/<fly>/<recording>/Experiment.xml`, with dates and fly folders in
  several spellings). The `Experiment.xml` of the most recent functional recording is
  attached. Odor YAMLs are found panel by panel, following how olf (the olfactometer's
  program) makes them: from a panel's config (`<panel>.yaml`) it generates one YAML per
  recording (`<time>_stimuli/<time>_stimuli_<i>.yaml`), whose path goes into that
  recording's ThorImage notes, and recordings are named `<panel>_<n>` for its YAML
  `_stimuli_<n-1>`, or `<panel>` alone if it fits in one (with `_redo` or `_001` for one
  replacing another). So each panel's odors are described by the YAMLs named in the notes
  of one fly's recordings of it (the last fly's that describe them all; one whose notes
  name none taken to be of its number, from its others' run), which are what was run
  then; else the fewest of those of any fly, the panel's
  config (as it is now, which may have changed since), YAMLs named in the notes of
  recordings of no panel, and YAMLs with a fly's date in their path, in that order. The
  panels' YAMLs need not be in one folder, nor of one date.
- **The folders the server may use are limited in two layers.** The deployment decides
  what it can reach at all (the container's mounts, a read-only image, no capabilities;
  or the systemd unit's sandboxing), which the app cannot change. Within that, the Admin
  tab sets folders it may read and folders it may also write (`app/sandbox.py`, saved in
  `data/admin.json`), fixed when the server starts: the app checks the paths it reads on
  tensor against them (to explain refusals), and has the kernel hold it to them through
  Landlock, its code, Python and system folders readable too, and its data folder the
  only other one writable. A process cannot lift Landlock, so changes wait for a
  restart, which the Admin tab asks for by stopping the server (SIGTERM, as `docker
  stop` does) for Docker's restart policy or systemd to start it again: a server that
  could widen its own limits while running would not be limited. So that it writes
  nothing outside its data folder, temporary files go to `data/tmp/`, and SQLite keeps
  its temporary tables in memory.
- **A full restart is asked of systemd on the server through a file, not done by the
  site.** Rebuilding the images and making the containers again (`restart-olfdb`) needs
  root, or Docker's socket, which is as much; given to the container, either would undo
  every limit above. Instead the web server puts `data/restart-requested` in its data
  folder, and a systemd path unit on the server (`deploy/olfdb-restart.path`) runs
  `restart-olfdb` as root when it appears: the site can ask for that one thing, which
  takes nothing from the request, and no other. The script installs the units itself
  where they changed, so the site's own restart keeps them current too. It builds before
  it stops anything, so a build that fails leaves the site up, to say so from
  `data/restart.log`; the server takes back a request not taken within 5 s, so one
  never lies there to restart the site later. A restart stops the jobs under way (the
  worker's fits and predictions, and the web server's backups, imports and re-lookups),
  so it is refused, listing them with when they should end, until asked again to stop
  them; `restart-olfdb` asks too, getting them from the web server (`/api/admin/jobs`), or
  from the worker's container (`predictions.worker_jobs`) when the web server is down, as
  the worker may still be running a fit.
- **The files the server reads and writes in its own folder are recorded as it runs**
  (`app/filelog.py`), for the Admin tab's tree of them, rather than listed from what is
  there: a listing would miss the files deleted since (uploads being received, expired
  staging folders, downloads sent) and could not tell its files from others put there.
  A Python audit hook sees each file the server's Python code opens, moves or opens as
  a database (returning at once on other events); a file only a C library opens
  (pyarrow reading parquet) is not seen, but each such file in its folders is one it
  wrote first. They are kept in memory and saved to the database every 30 s and as it
  stops. In Docker, Compose gives the container the folder it was run from
  (`OLFDB_HOST_DIR`), checked against the data folder's mount in `/proc/self/mountinfo`,
  so that paths in the container are shown as on the server.
- **Backups are made by the server itself**, from the Admin tab, into a folder it may
  write (`app/backup.py`), so that they need nothing set up on the server but that folder.
  Each is whole on its own (a folder laid out like `data/`, restored by copying it back),
  while files unchanged since the one before are hard links to it (as `rsync
  --link-dest` does), so keeping many costs the space of what changed. The database is
  copied with SQLite's backup API, from one moment. Whether the last is current is told by
  its `backup.json`: the size and time of each file, and a fingerprint of each of the
  database's tables, of their rows (but `file_log`, which changes as the server merely
  reads; the tables written only with a dataset by their row counts, as its row in
  `datasets` tells of any change; and the fit worker's heartbeat, a setting it rewrites
  every 10 s, which from 2026-11-05 kept every backup from being current), so the Admin tab
  says which tables changed since. Of a backup from before they were kept there, they are
  read from its copy of the database, once.
  AL segmentation fits are backed up (a trained model takes a GPU for over an hour), but
  not their `work/`, nor predictions (minutes each, from a fit's model), but for a
  prediction's ROIs as edited by hand in the viewer, which nothing makes again; nor
  signals extracted (seconds each, from the movies).
- **The Compare tab computes similarities in the browser**, as the viewer does the rest:
  the server only averages each dataset (`app/compare.py`: trials, then flies per
  glomerulus) and gives the ECFP fingerprints of the odor table's chemicals, which need
  RDKit (Morgan fingerprints with ECFP's atom invariants, radius = diameter / 2, 2048
  bits, from the InChI PubChem gives for their CID), kept per diameter while the odors
  stay the same. Every space (a dataset, a reference dataset, chemical structure) is
  keyed by the odor table's ids, so they line up whatever each calls its odors; a
  dataset's odor counts only alone (not in a mixture) and once, at the concentration
  chosen. Similarities of similarities are correlated over one side of the matrices
  (without the diagonal), pairs missing in either left out; their p-values, how they are
  tested and why, are under [Statistical testing](#statistical-testing). Spaces can be
  compared on glomeruli instead of odors (one or the other for the whole tab, never
  both): then each space is keyed by glomerulus names (a dataset of glomeruli's, by their
  responses to its odors; a reference dataset's whose labels on one axis are mostly
  glomerulus names, `reference.glomeruli`, by its values along the other), and all the
  rest (similarities, their correlations and p-values, those side by side) is the
  same, of glomeruli; no odor–odor similarity is shown then. Or on KCs: model runs alone of
  what is ticked on the left, each keyed by its KCs' IDs (its spike counts' first index level), by
  their spike counts to its odors (`_modelKcSpace`), and reference datasets of KCs (`reference.kcs`:
  items with a `kc_id` field, e.g. the connectome's claws, those of a KC summed), by their values
  along the other axis; similarities of vectors with nothing missing are computed as dot products
  of unit vectors (`similarityMatrix`), for thousands of KCs. Or on a panel's odors, for
  datasets with a panel in common (whose odors need not be in the odor table, nor be
  alone): then only datasets are spaces, each keyed by the panel's odors as presented
  (an odor of the odor table alone by its id and concentration, anything else by its
  string from the data, but for case; `_datasetPanelSpace`), so that mixtures and every
  concentration count, which keying by the odor table's ids cannot. That other axis, when it is
  not chemicals, is taken to be KCs (`kcAxisOf`, in the browser: no reference dataset
  yet is of glomeruli by anything else), which the viewer can sum over (only to show:
  similarities are always of the KCs). Two spaces side
  by side are two viewers of the same odors in the same order, linked (`linked` in
  `MatrixViewer`) rather than one matrix of both, so each keeps its own colors and units:
  an edit of either's rows is copied to the other (rows keyed by their place in that
  shared order), as are cell sizes, transposing, chemical labels and scrolling, and their
  headers and toolbars are made as high as each other's so the rows stay level.
- **Data without flies is stored with none, not made one up.** A file of ROIs alone (no
  `date` or `fly_num`) has units with both null (`units` remade once, in a database from
  before, to allow it: `db._units_nullable`), so it counts no flies, is grouped in the
  viewer as "fly not given", has nothing looked for on tensor, and downloads as it came
  (one header line). Such files were accepted for a while; flies and trials are required
  again (`ingest.FLIES_NEEDED`, `TRIALS_NEEDED`), but those stored then are still shown,
  so storage, the viewer and downloads keep handling them, and files of ROIs alone are
  still read far enough to say what they lack.
- **A permalink names a dataset by what it is, not its number** (`app/permalinks.py`,
  table `permalinks`). Datasets are replaced by deleting and uploading again, which gives
  them new numbers, so a permalink keeps what its dataset is (`dataset_keys`): its
  identity (`IDENTITY`: uploader, indicator, driver, coding unit, manipulations, response
  calculation and the panels that name it, `export.main_panels`, as in its downloads'
  names; keys kept before the response calculation was one have none), its flies
  (date, fly_num) and its trials (panel, odor, repeat). Panels are part of the identity
  because one person's datasets of a coding unit are told apart by them (Tom's megamat,
  validation2 and kiwi glomeruli datasets). While a permalink points to a dataset, an
  upload of its identity is refused, whatever its flies and trials (one dataset of
  each); once its dataset is deleted (the permalink then kept as it was, `orphaned_at`),
  an upload of that identity with some panels or flies in common (`compare`: related)
  takes it over: at once if all is the same, else once Proceed is pressed under what
  differs (`differences`), which saving checks again (`permalink_proceed`). Another
  calculation of the same recordings is another identity: it is not refused while the
  first's permalink points to it, nor takes that over once orphaned (an upload must press
  Proceed for any related orphan, which would hand one calculation's name to another). Its name
  follows its dataset's default (`default_slug`: its download's stem, ASCII, lowercase,
  '-' for the rest) until renamed by hand (`custom`); an edit changing the default asks
  before renaming it (409 `permalink_change` until `permalink_proceed` names the new one).
  `/d/<name>` leads to `#browse/<name>`, which Browse looks up (an orphaned one says what
  it was of); a name needs a letter, so `#browse/<number>` stays a dataset's number.
- **Duplicates are the same data, or the same flies of one person, coding unit, manipulations and
  response calculation.** A
  file is refused if it is any of a stored dataset's files byte for byte (`data_files`), or its data
  is (the same flies, ROIs, trials and values: `main._same_data`), whoever uploaded it,
  as soon as it is read. Its flies, (date, fly_num), are only compared with datasets of
  the same uploader and coding unit (names and units matched in any case; every way of
  writing KCs one), once those are entered (at the README step, and again on saving):
  all and only the same flies are refused, some of them warned of, naming the dataset
  that may need deleting, as a fuller upload may replace an earlier one. Another
  person's fly numbers of a day are their own, one fly may be recorded in two places
  (coding units), and a dataset of the same flies otherwise treated (the upload form's
  manipulations, `datasets.manipulations`: e.g. after a drug, matched in any case and
  order) is another; so is one of the same recordings calculated otherwise
  (`datasets.response_calc`, matched but for spacing: e.g. Yang's APL16 KCs as her
  whole-recording z, in units of each KC's baseline noise, and unnormalized), as many ways
  as there are, so long as each says how (`metadata.other_calculation`): one without a
  response calculation beside another of its flies is refused, the error saying which of
  the two needs one (`main._same_flies_error`), as edits are (`main._same_flies_problems`).
  The same data is refused whatever its manipulations or calculation. A
  manipulation is of a whole dataset, not of its flies: a fly is still its (date,
  fly_num) in it. A fly here is its ROIs' other column levels too
  (`ingest.fly_key`): each side of a fly's brain uploaded apart is not the other's
  duplicate.
- **The same recordings calculated otherwise are datasets of their own, told apart
  wherever datasets are named or pooled** (`Database.calculations`: the same flies,
  uploader, coding unit and manipulations, each with its own response calculation). The
  calculation is in their titles (`metadata.dataset_title`, as written, math too:
  `APL16: MB247dbLexA > GCaMP6s (KCs) [TNT], baseline-noise units`), the names of their
  downloads and permalinks (`export.dataset_stem`, in ASCII: `$\Delta F/F$` as `Delta-FF`)
  and a permalink's identity; Browse shows a dataset's calculation right of its title,
  as a menu of the others when there are (`calculations`, with `GET
  /api/datasets/{id}`), and a merged download takes one calculation of each
  (`merge.one_calculation`). Each set has a default (`Database.default_calculations`):
  the one last chosen with *Set Default Response Calc.*, in Browse or Compare (the setting
  `default_calcs`, the ids chosen, so that a set is matched anew each time, as datasets
  are edited or deleted), else the first uploaded. Sets calculated the same ways (their
  calculations alike, as `metadata.same_response_calc` matches them: `sameCalcSets` in
  app.js) are usually one experimenter's recordings each analysed alike, so choosing one
  set's default offers to choose the same calculation as the others', in one request
  (`Database.set_default_calculations`, all or none), listing the others by what each
  defaults to now. They are matched by name only when asked, not tied together: each
  set's default stays its own. The lists of Browse and Compare list
  only it (`listedDatasets` in app.js), the others named at the end of its item in
  Browse and a menu under it in Compare (Browse's controls, `calcControls`, and
  `saveDefaultCalc`, which tells both tabs), so that one recording is one item; listed by
  upload, it is as of the first uploaded, whichever is the default, as that is when the
  recordings came. Compare needs nothing more: each dataset is a space of its own there,
  labelled by its title. *Compare All Response Calcs.* shows them side by side in place of
  everything else (`o.calcs`, `_renderCalcs`), unit by unit, of glomeruli too (a ROI of a
  fly being the unit each calculation is of, not a glomerulus averaged over flies:
  `?units=1`), over the ROIs and odors all of them have, so that their rows and columns
  are linked (`MatrixViewer.linked`: each viewer's others, any number of them); it is its
  own view, not the side by side of spaces (`o.pair`, which are compared on odors of the
  odor table), as those would drop odors not in it and average glomeruli over flies. Being given every time
  it is entered, rather than only once another calculation is uploaded, a calculation
  names a dataset the same way whatever else is stored, so no title, file or permalink
  name changes when another calculation of its recordings comes or goes.
- **Panels are renamed when read, not stored so.** The Admin tab's renames (the setting
  `panel_renames`) are applied wherever a stored dataset's panels are read (`Database`:
  its trials, panels, title, metadata and summary), so every display and download has
  them, and removing one undoes it. Uploads are stored as their files say: their odor
  YAMLs and recordings on tensor are found by the panels in the file, and the upload
  form shows those; an upload is compared with stored data (for duplicates) with the
  renames applied to both. Two panels of one dataset may not become one name (their
  trials of an odor and repeat would then be the same).
- **Other column levels are part of a ROI's identity.** Besides date, fly_num and roi
  (and bad), a file's column levels (e.g. `hemibrain`) are kept with each unit
  (`units.extra_json`, as `extra` in the arrays served), and a unit is its fly, those
  and its name (`ingest.unit_key`): the left and right cells 0 of a fly are two units,
  as their recordings are two parts of the fly (for KC ids, numbered each on its own
  when their ids repeat across them; for Sum over KCs, summed apart). A fly's count of
  ROIs is still over all its parts. In Compare, a glomerulus column is the mean over the
  flies and sides that have it, as a reference dataset's glomerulus is one; ROI columns
  are grouped by fly and labelled as Browse's rows are (`flyKey`, `roiLabel`: 'L 0' under
  'YYYY-MM-DD fly 2'), in Browse's first order (`ROI_ORDER`): the server gives each ROI's
  fields, not its label, so that the two cannot drift apart. Downloads have a level for each (empty for datasets
  without it), so that a download reads back as it was uploaded.
- **Dates are read value by value.** As YYYYMMDD (text or a number) first, then any way
  pandas reads one: a number pandas would take for nanoseconds since 1970 is not a date,
  and one file may mix ways of writing them.
- **ROIs marked bad are kept, and left out where used.** KC datasets must have every KC
  of each fly (ids from 0 or 1 to the highest, `ingest.kc_id_problems`), so that a
  dataset says which KCs were segmented and not used rather than leaving gaps: those
  are marked in a `bad` column level, stored with each unit (`units.bad`, NULL where a
  file did not say). Viewers of KCs hide them by default (as rows or columns removed,
  but not among the user's own removals); Compare's computations and Merge's scale
  factors leave them out; downloads keep them, with the level. Pandas cannot read back
  a parquet file with a column level of True and False (it writes them as text), so
  `ingest._read_parquet` reads such a level as its text.
- **Odor names are lowercased only where shown or downloaded, never where stored.**
  Lowercase odor names are a choice of each viewer (Settings, kept in the browser,
  sent to the server as `lower=1` with downloads), so datasets, the odor table and the
  original files keep their names as written, and odors are matched as before. Each
  name is lowercased unless another name shown or downloaded with it (in one dataset,
  the odor table, or every dataset of a download) differs from it only in case: those
  stay as written (`odors.lowercase_map`, and `lowercaseMap` in the browser), so that
  lowercasing never makes two odors one, nor puts the trials of two odors on one row of
  a download. The Admin tab can refuse new names with capitals (in uploads and in the
  odor sheet) while allowing any already in the database, so that the names in use
  can stay as they are while new ones are kept lowercase.
- **Light or dark from color tokens.** Every color of the page is a variable on `:root`
  in `app.css`, given again under `:root[data-theme="dark"]`. `data-theme` is set by a
  script in `index.html`'s head, before the page is drawn (so that it never flashes the
  other theme), from Settings (kept in the browser), else the system's or browser's
  `prefers-color-scheme`. `app.js` keeps it up to date as either changes, and says so
  (`olfdb-theme` on `window`) so that canvases, whose colors are read from the tokens
  when drawn (heatmaps, colorbars), are drawn again. Exported figures keep their own
  light colors (`figure.js`), and chemical structures (black on white) are inverted.
- **One set of experiment detail fields, the upload form's.** The Browse tab's Edit panel and
  the Settings tab's upload form defaults are made at page load of copies of the upload
  form's fields in `index.html` (`fieldsFrom` in `app.js`: each `[data-field]` goes to the
  forms its `data-in` names), and every form is read, filled in and checked by the same
  functions (`fieldValue`, `setFieldValue`, `wireFields`, `metadataProblems`), so a field
  added to or changed in the upload form is the same in all three: its dropdown and
  Other…, hints, and checks. The defaults leave out what is of one dataset only (its
  uploader, manipulations, data paths and files), and require nothing; the server checks
  all of them as an upload's (`Metadata`).
- **The AL segmentation download is tensor as it is, with a manifest.** Its files are where
  al_analysis leaves them (paths from the top of tensor), not renamed into a layout of the
  training code's: al-diag-seg reads this one (its `alseg/olfdb.py`), through
  `roi_training.json`, which says what each file is and names every recording's odors as
  in the odor table, so flies of different people line up by odor. Only what is not on
  tensor is made here: a fly's average image where al_analysis did not write its
  `mocorr_concat_avg.tif` (the mean of `mocorr_concat.tif`, ~3 s a fly, kept in
  `data/roi_training/` by the movie's path, size and time). The zip is stored, not
  compressed (TIFFs hardly compress), and written as it is sent, never to disk: it is a
  few GB. Files are read eight at a time ahead of being sent, as each file on tensor
  takes a while to start reading (an anatomical stack's ~1000 files: 45 s one after
  another, 3 s eight at a time).
- **The AL segmentation tab counts glomeruli as al-diag-seg trains on them** (`roi_training.roi_glomeruli`:
  the same rules as its `alseg/olfdb.py`, through `movies.roi_kind`), from each fly's
  `RoiSet.zip` (read eight at a time, as the download's files are), so what it shows is what
  a model is trained on. A fly's panels are those it has a response in, in the datasets it
  is exported through, not those its datasets have. Which glomeruli are infrequent, and
  everything said of them, is worked out in the browser from each fly's glomeruli, so a new
  cutoff needs no request.
- **Fits run in a worker container of their own** (`fit_worker.py`, docker-compose.yml's
  `worker`), not the web server: it alone is given the GPU, and has PyTorch, Cellpose and
  al-diag-seg (an image of about 9 GB, from the Dockerfile's `worker` target; the site's
  stays 1.2 GB). A fit takes hours and the CPU too (ANTs), while the web server is one
  process whose restart (Admin tab) would end one. The two share only the database and the
  data folder: a fit is a row of `fits` (asked for, and stopped, by the site; claimed and
  run, one at a time, by the worker) and a folder, `data/fits/<id>/` (~1.2 GB, nearly all
  the trained Cellpose-SAM's ~300 million weights, as float32;
  Cellpose's own copy, written into `work/` as it trains, is removed once the fit is over,
  and by the worker as it starts, as nothing reads it then); the worker says it is
  there, and with which GPU, every 10 s (a setting the tab reads). It is held to the
  folders the server may use as the web server is (Landlock), but may also write to the
  GPU's device files, and to its own threads' entries in /proc, which CUDA does as it starts
  (without, it says the GPU is not there). al-diag-seg reads the flies where they are on tensor, through a
  manifest like the download's with every path absolute, so nothing is copied.
- **al-diag-seg is installed in the worker's image apart from what it needs**: its
  dependencies (PyTorch with CUDA, Cellpose, ANTsPy: several GB) pinned in one layer,
  Cellpose's weights in the next, al-diag-seg itself (`--no-deps`, then `pip check`) last,
  so that a new al-diag-seg, which this young code needs often, rebuilds only its own layer
  rather than downloading PyTorch again while the site is down (a deploy stops the stack
  before it builds). Cellpose-SAM's training batches are as large as fit in the GPU's
  memory (al-diag-seg halves them from 8 until one does: 4 on the 24 GiB RTX 3090), and the
  worker's tests include one epoch of real training where there is a GPU, as the stand-in
  segmenter of its other tests skips what Cellpose writes and needs.
- **A fit's ROIs are Cellpose's own, named** (al-diag-seg's `Options.final`, since 97aba30):
  on fit 2's held-out flies, its odor-tuning and atlas refinements shrank Cellpose's ROIs and
  broke them into pieces (plane by plane, 46% of the manual ROIs found at IoU ≥ 0.5 before,
  29% after), as voxel-wise tuning is too noisy to judge borders by. Cellpose trains on every
  outline of one glomerulus, named or not (numbered and `?` ROIs were half of those drawn,
  and were taught as background); naming, the atlas and scores use the named ones.
- **How a fit's ROIs are made is one of its options, al-diag-seg's defaults by default**
  (`fits.ROI_DEFAULTS`, which a worker test checks against al-diag-seg's `Options`): Cellpose's
  cell probability threshold −2 and flow threshold 0.8, masks not grown, and the planes' masks
  joined into 3D objects one to one (al-diag-seg's `join_planes`) where they overlap by ≥ 0.2 of
  the smaller one and their mean odor tunings correlate ≥ 0.7. Cellpose's own stitching joins
  each mask to its best IoU in the plane before, so also neighbouring glomeruli that overlap
  between planes. These won together on 12 of fit 6's flies (its 4 held-out and 8 of its
  training flies), scored as partly drawn (below): picked on 11 and scored on the 12th, the same
  every time. Picked on the training flies, on the held-out ones they found 60% of the manual
  ROIs plane by plane and made 85% right, and 50% and 71% as 3D objects; the settings before
  them (−1 and 0.4, grown back by the 1 px training ROIs are eroded by, joined at 0.3 and 0.5:
  the best when scored strictly) 51%, 94%, 46% and 66%. So more glomeruli are found, but more
  ROIs are wrong where that can be checked, and more lie where nothing is drawn, where it can't.
  The fit form has them under "How its ROIs are made and named", and they are saved with the model.
  So is the most a name may cost (`max_cost`, 0.6: al-diag-seg's default, not tuned on the
  database's flies), an option of a fit rather than of a prediction, so that every prediction
  of a model names by the same rule as its held-out scores.
- **The atlas on a fly's planes is moved to where the fly's ROIs say its glomeruli are, by
  an affine map, and a prediction keeps the moved atlas** (al-diag-seg's `alseg.align` and
  `Model.align`; a fit's `align` option). Registration leaves the atlas off: on fit 9's 75
  flies of Sam's with ROIs of their own (none trained on), a manual ROI's middle is a median
  13 µm from where the atlas expects its glomerulus, 8 µm of that along z.
  - *What it gains.* Measured on those flies (2,319 glomeruli drawn), scored as *Each
    glomerulus, over a model's predictions* scores (below), with the map fit to different
    ROIs:

    | Atlas moved by | Glomeruli named right | ROIs named as another drawn glomerulus | ROIs named |
    |---|---|---|---|
    | nothing | 755 | 121 | 1,530 |
    | a shift, of the ROIs named with the atlas | 809 | 116 | 1,590 |
    | an affine map, of the ROIs named with the atlas | 841 | 128 | 1,716 |
    | … after a shift | 851 | 128 | 1,737 |
    | an affine map, of the ROIs that odor tuning alone names (what is done) | 897 | 127 | 1,763 |
    | an affine map, of the fly's own ROIs (not something a prediction has) | 970 | 110 | 1,821 |

    At a most-a-name-may-cost of 0.55, what is done names 796 right and 71 as another
    glomerulus: 5% more right than the unmoved atlas at 0.6, with 41% fewer wrong.
  - *Why the ROIs tuning names.* The ROIs named with the atlas as registered are those
    near where it expects them, so a map fit to them falls short, and finds nothing where
    registration failed: in three flies it had left the atlas turned some 55° in the
    plane (0, 1 and 6 glomeruli named right; moved, 13, 17 and 17). Tuning alone names
    ROIs wherever they are. It needs most of the odors, though: with the same flies named
    by 16 of their 22 or 23 odors or fewer, the ROIs named with the atlas give the better
    map, with 18 or more, the ROIs tuning names (al-diag-seg's README has the numbers).
    So a fly with fewer than 18 of the model's odors is moved as in the table's fourth row.
  - *Why not more than affine.* A fit to all but one of a fly's own ROIs puts the one left
    out a median 13.2 µm off with the atlas as registered, 9.6 µm after a shift, 6.8 µm
    after an affine map, and 6.6 µm with a smooth warp on top (through the ROIs' residuals,
    over 30 µm). The warp names no more glomeruli right than the affine map alone, even
    fit to the fly's own ROIs. And a warp follows each ROI it is fit to, the wrong ones
    too.
  - *Why the kept atlas is the moved one.* Everything that uses a prediction's atlas later
    then agrees with its names without knowing of the move: ROIs split by a refinement
    and those NMF adds are named with it, the viewer and the naming explorer show it, and
    the explorer's costs (worked out again from it) stay al-diag-seg's exactly. The move
    is in the file (`alignment`, in `<fly>_atlas_prior.npz` and the identity terms), the
    prediction's log and its provenance. Moving it inside naming instead, each time ROIs
    are named, would move it differently for each set of ROIs, and the explorer could
    not give al-diag-seg's costs under another threshold without fitting it again.
  - *Which predictions.* The option is saved with a model, and a model saved before it
    was one takes the default (as with how Cellpose's masks are made): so every prediction
    made from now on has it, and those already made keep their names until predicted
    again (fit 9's 111 took 3.3 h in all). A fit's own held-out scores are of when it
    was fit.
- **Keeping neighboring glomeruli out of ROIs is an option of a prediction, not of a fit.** The
  model's ROIs sit closer than manual ones (on fit 7's 4 held-out flies: 0.5 µm apart in the
  median, 48% touching; manual 1.9 µm, none), and the edge of one that faces a neighbor carries
  about twice as much of the neighbor's tuning (0.30 of it, as a sum of its own core's and the
  neighbor's; manual 0.15), though over the whole ROI it comes to the same (0.04 and 0.03), and
  matched ROIs respond to no more odors than the manual ones (18.0% and 18.3% of ROI-odor pairs
  over 0.3 dF/F). al-diag-seg's steps (its README has their scores: `trim`, by per-trial tuning,
  to 0.07 at 89% of the area; `margin`, by distance, 0.13 at 93%; `core`, by Cellpose's
  probability, 0.10 at 68%; and splitting outlines over two glomeruli, which finds 4 of 11)
  only remove pixels from ROIs already made and named, so they can be tried on any model
  without a new fit: a prediction is asked for with them (`predictions.options`), its ROIs
  are then the cleaned ones, and each step alone is scored beside them
  (`scores.kinds`). The scores (`fit_worker.PURITY`) are also in a fit's table. Signals can
  instead be unmixed when they are extracted (*Extract signals*), which changes no ROI.
  Models saved before they were options take al-diag-seg's defaults, so predictions with fits 2
  and 6 use them, though those fits' scores on the tab are as their fits made them; a
  prediction's provenance.json has the options its model ran with (`alseg_options`).
- **A fit trains Cellpose for 15 epochs by default** (`fits.DEFAULTS`; an epoch is each
  training plane and a flipped or turned copy of it once: 1584 for fit 6's 82 flies, ~5
  minutes on the 3090). In fits 2 and 6 the held-out flies' loss had stopped improving by
  epoch 10, where Cellpose's learning rate ends its warm-up (fit 6: 0.268 at epoch 5, 0.255 at 10, 0.258 at 20; fit 2: 0.229 at 10, 0.231 at
  20, 0.227 at 30, then up to 0.31 by 200, while its training loss kept falling). A fit trains
  on every fly with ROIs, so later ones take more steps per epoch, not fewer. That is the
  loss, not the scores: no fit has been run at 15 epochs to compare with 30.
- **Scores are shown plane by plane and as 3D objects** (al-diag-seg's `*_2d` columns,
  `metrics.match_report_2d`): ROIs are drawn and used per plane, and planes 10 µm apart make
  Cellpose's per-plane masks, stitched into objects, reach other planes than the manual ones,
  which the 3D match counts against them (46% found per plane, 30% as objects, for fit 2).
- **Scores count against ROIs only what the manual ROIs can say is wrong** (al-diag-seg's
  `partly_drawn` scoring): glomeruli are often drawn on their clearest planes only, so an ROI's
  parts on planes where its glomerulus has no outline count against it only inside another
  glomerulus' outline, and "right" is of the ROIs matched or lying mostly in drawn glomeruli
  (plane by plane too). "Found" is as before. A fit's and a prediction's result say how they
  were scored (`scoring`; earlier ones have none, and were scored strictly), and the tab marks
  the strict ones, whose numbers are lower than they would be now.
- **A fit's held-out flies are taken from each dataset in turn**, spread through its flies,
  so that each uploader's are scored; their names are al-diag-seg's (top folder on tensor,
  date, number). A fit records who asked for it (the first name set in Settings: the box
  sends people there, its name field selected) and from which IP address; anyone may
  delete any fit, as anyone may start one.
- **A fit adds the Grabe et al. 2016 atlas to its flies' atlas by default** (al-diag-seg's
  `refs`, `fits.REFERENCES`; fit 2, from before it was an option, had none), only with that
  atlas, which it is aligned to (by the glomeruli both have). It is downloaded into the worker's image as al_atlas exported it, at a pinned
  commit and checked against checksums (the Dockerfile), rather than kept in this
  repository, a second copy, or read from a home folder the worker cannot see. Its
  glomeruli are saved in the model's atlas, so the model runs without it. al_atlas'
  hemibrain export is not offered: some of its glomeruli are fragments of them.
- **A fit's time left is estimated stage by stage** (loading, training, atlas, scoring),
  from how long each took per unit of work in the last ten fits that finished (per fly
  loaded, per epoch and training fly, per fly or reference atlas in the atlas, per held-out fly), and for the
  stage it is in, from how far it has got; a fit waiting starts when those before it end.
  Before any fit has finished, the estimate is a guess, and says so. The tab also says how
  long a fit asked for now would take, with the form's options (the same sizes and rates,
  worked out in the browser, for as many flies as the last fit had).
- **A prediction's time is estimated from the last ten done like it** (`predictions.estimate`):
  on its device (the GPU or the CPU), and, once its fly is loaded, with an anatomical stack
  to register or not and ROIs of its own to score against or not, which the first three
  predictions differed twelvefold by (297 s with both, 51 s scored without a stack, 24 s
  with neither, all on the GPU); those not like it are used only when none is. A prediction keeps how long it took, and each of its stages (loading the fly,
  predicting), in its result, and what it is like, so one running has left what its stage
  and the next take, less its time in it; those from before stages were kept count by when
  they started and finished. One waiting starts when those before it end (one runs at a
  time), on the device it would get now. With none done on a device, a guess, said to be.
- **A batch of predictions is many predictions, followed together, and its signals one
  temporary dataset** (`batches.py`). Predict all asks for the model's prediction of each
  fly of the menu it was not trained on, as one would be asked for (one done before by the
  same model is kept; one that failed is made again), and a row of `prediction_batches`
  keeps their ids, so the tab shows how many are over from the predictions themselves. The
  odors each fly lacks are found before (`predictions.fly_missing`: as al-diag-seg's
  `load_fly` will, from the fly's recordings' trial files alone, without reading a movie)
  and kept after (`missing_odors.csv` in the prediction's folder). Its signals are as many
  extractions, asked for at once; the fit worker, after each extraction, joins those of a
  batch once all are over (`batches.finish`): their `responses_glomeruli.csv`, which the
  Upload tab takes, side by side (rows of the same panel, odors and repeat as one, a fly's
  odors padded with solvent to the most any has), stored as an upload would be but with
  `temporary` in its metadata (who asked, the batch, the fit, the extractions), its
  indicator and driver those of the datasets the model was fit to where they agree. Such a
  dataset is never one whose flies the tab lists; whoever asked for it may delete it
  (`DELETE /api/datasets/{id}/temporary`, by the name set in Settings, as no one logs in),
  as may the Admin tab, by its usual deletion.
- **A model can take in an odor that some flies lack, at no cost to those flies** (`fits.with_odors`,
  al-diag-seg's `Options.image_odors`, `identity.template_for`). A model's odors were those every
  fly of the tab shared (21 of the 86 flies', once geosmin was one odor), and a fly had to have
  them all; but panels change (acetophenone @ -4 is in 79 flies, every one since 2023-05-10;
  valeric acid @ -3 in the 38 since 2024-07-16), and an odor is only worth adding if the flies
  recorded before it are not predicted worse for it. Three things make that so, each exact:
  - *A fit is to the flies with the odors asked of it* (the form's boxes: each odor some flies
    have and some lack, with who has it and since when; those two ticked to begin with, so 38
    flies and 23 odors), and its model has what those flies share.
  - *A fly is joined and named by the odors it has*, with a template made for those odors as a
    fit to them alone would make it: the model keeps each training fly's tuning of each
    glomerulus, not only their mean (each is z-scored over the odors before the mean is taken,
    so the mean over 23 odors, cut to 21, is not the mean over 21).
  - *Cellpose's images are of the odors every listed fly shares* (by default; "all" can be asked
    for), whichever more the model knows. Its weights are of the images it was trained on, so
    this is the one part that could not be made exact afterwards: with images of all 23 odors, a
    fly with 21 would get images Cellpose never saw (what that costs is al-diag-seg's
    missing_diagnostics.md: with 10 of 20, 49% of ROIs found for 57%). The odors beyond the
    shared ones are then in joining and names only.
  So a model fit with 23 odors gives a fly with 21 the ROIs and names of a model fit, to the
  same flies, with those 21: checked on the database's flies without training (Cellpose's
  weights fit 7's for both; `notes/missing_diagnostics/same_as_fewer.py`): 4 held-out flies
  shown only the 21, and 6 flies without one or both odors against models made with the 21 or
  22 they have, the same voxel for voxel and name for name. What only a fit can say is whether
  38 flies make as good a model as 86. A fly that lacks some of the image odors is still
  predicted (it needs 3 of the model's odors), from makeshift images, and its prediction says
  which odors it lacks, and whether any are of the images.
- **Predictions of a fly's ROIs run in the fit worker, beside fits** (`predictions.py`,
  `fit_worker.run_prediction`): only its image has al-diag-seg and PyTorch. A thread of
  their own takes them one at a time, on the GPU when no fit holds it (a lock: a fit
  claimed waits for a prediction on it to end, minutes at most), else on the CPU, so a
  prediction never waits hours for a fit, nor takes GPU memory a fit's training needs (it
  would halve its batches, or start again). A child process would separate them better,
  but it inherits the worker's Landlock rules, which let CUDA write only the worker's own
  /proc entries, so it would not find the GPU; the two threads' printing goes each to its
  own log instead (`_Streams`: sys.stdout and sys.stderr dispatched by thread).
- **The worker gives the GPU's memory back after each fit** (and each prediction on it:
  `_free_gpu`, PyTorch's `empty_cache`), which PyTorch otherwise keeps for reuse: idle after
  fit 2 it held 19 GB of the 24 GB RTX 3090 (what training at batches of 4 peaked at), which
  other programs on the server could not use. CUDA's context (a few hundred MB) stays.
  Idle after fit 2 it also held 6.8 GB of RAM, 5.5 GB of it its heap (loading the 86 flies
  alone leaves nothing: 4.9 GB, back to 0.7 GB once let go), so it also asks glibc to give
  back what was freed (`_free_ram`, `malloc_trim`), saying in its own log how much it held
  before and after. If that does not bring it down, the memory is still referenced: a process
  per fit would give back all of it, but needs the Landlock rule for CUDA's /proc entries
  widened (see above), so it was not done yet.
- **The worker is given the GPU through CDI, and restarts if it loses it anyway.** With
  `--gpus` (the toolkit's hook adding device rules Docker does not know of), systemd dropped
  them from the running worker when it reloaded, under Docker's systemd cgroup driver: the
  GPU's device files could no longer be opened, Cellpose fell back to the CPU, and fit 5
  failed after an hour (its first step of training). CDI lists the device files in the
  container's spec, so they stay (a container update, the same mechanism, kept them). As
  well, before a fit or a prediction on the GPU, and as a fit's training starts, the worker
  opens the GPU's device files (`gpu_lost`); if it cannot, it puts the fit or prediction back
  in the queue and exits (code 1), for Docker to start it again: a container started anew has
  the GPU (checked with `docker update` on a throwaway container). Not after any CUDA error:
  one a fit causes itself would make it restart, and run the fit again, endlessly.
- **A prediction is one per fit and fly**, the fly known by its motion-corrected data
  folder (its real path, however it was entered), so asking again replaces it (the tab
  asks first). Its folder keeps what al-diag-seg's `alseg-predict` would write, the fly's
  average image (for the viewer: al_analysis' `mocorr_concat_avg.tif` is saved as frames,
  not planes), and `provenance.json`; a prediction outlives its fit's deletion (its
  provenance has the model's details), but cannot be made again then. The movie player
  shows a prediction's files as it shows tensor's: `_server_file` also allows the
  predictions folder (only it, of the data folder). Odors are matched to the model's as
  for a fit's flies, through the odor table, so a fly's odors named otherwise than the
  training flies' still count.
- **What a name cost is shown as al-diag-seg computed it, never computed again**
  (`identity.js`, `predictions.identity_terms`). al-diag-seg writes, with a prediction, each
  term's value for every ROI's 5 best glomeruli (`<fly>_identity_terms*.json`), and the
  viewer's table is that file's row for the ROI, found by its name (a glomerulus names one
  ROI; one not named is its own label). The terms are of an ROI as a 3D object, and need
  the fly's responses and the atlas registered to it (minutes of ANTs), which only the
  worker reads: so an edited copy shows them only while every outline of its name is the
  predicted one, point for point, and otherwise says why not, rather than show values of
  outlines that are no longer there.
- **The naming explorer matches ROIs to glomeruli again in the browser, as al-diag-seg does**
  (`naming.py`, `static/naming.js`, `static/naming_solve.js`). It is for seeing when an ROI
  gets a name: the atlas on the fly's planes under the ROIs, each name's cost against the
  most a name may cost, and which ROIs another threshold or other weights would name.
  - *What the web server has.* The fly's average image, the labels of the ROIs that were
    named (cleaned ROIs keep the names of those they were cleaned from: those are shown) and
    each glomerulus' probability on the fly's planes are what a prediction kept. They go to
    the page as one block of bytes (`naming.volumes`: 20 MB for 55 glomeruli on 10 planes of
    192 × 192, under 1 MB gzipped), the probabilities as 0–255.
  - *What only the worker can make.* The kept terms are of each ROI's 5 best glomeruli; a
    name under another threshold may be any glomerulus'. So the fit worker names the ROIs
    again the first time a prediction is opened there (`naming.make_costs`, asked through
    `nmf_check.call`: a few seconds, mostly reading the fly's responses on tensor), with
    al-diag-seg's own `Model.name` and every candidate kept, and writes every pair's terms
    to the prediction's folder (`<fly>_naming_costs.json`, 0.3 MB).
  - *Why the matching is in the page.* Asking the worker for each position of a slider
    takes seconds; in the page it takes milliseconds, so the names follow the slider. Only
    the layout term depends on the other names, so the file also has what it is made of
    (where each ROI is and each glomerulus is expected, the position SDs, the neighbors).
  - *Why it can be trusted.* The worker checks that these, the terms and the weights give
    al-diag-seg's own costs again (`exact`; if not, *What if* is off, and says why). Many
    costs are equal (an ROI far from every glomerulus of the reference atlas alone costs the
    same for each), and which of them is matched is the algorithm's to say: so the page's
    matching is SciPy's `linear_sum_assignment` step for step, not another Hungarian. On
    prediction 199 (77 ROIs, 55 glomeruli) it gave al-diag-seg's names under all 23
    weights and thresholds tried; a first version with another algorithm differed on 2.
    The page also names the ROIs once at the model's own values, and turns *What if* off if
    that is not what the prediction has.
  - *What it does not do.* Nothing of the prediction changes: a model with another
    `max_cost` is another fit. The terms themselves are not recomputed for other ROIs
    (edited ones, or those NMF found).
- **A model's predictions are summed by glomerulus from matches the fit worker makes once**
  (`by_glomerulus.py`, `static/by_glomerulus.js`). It is for seeing which glomeruli a model
  finds and names, over all the flies of one experimenter that it predicted and that have
  ROIs of their own.
  - *Whose a fly is.* The top folder of its data on tensor, which its name starts with:
    every prediction has it, of a dataset's fly or not (an uploader, only the former).
  - *Why the worker matches.* A prediction keeps how its model's own ROIs matched each
    glomerulus (`glomeruli.csv`), but not its refined ones, nor what a glomerulus was
    named instead. Matching needs al-diag-seg's reading of a RoiSet (which ROIs are
    glomeruli, tentative ones) and its IoU for glomeruli drawn on some of their planes
    only; done again in the web server, the sums could drift from the scores shown beside
    them. So the fit worker matches each kind of a prediction's ROIs with al-diag-seg's own
    functions (`make_one`, asked through `nmf_check.call`, as many predictions at a time as
    it gets to in 20 s: 77 took 11 s) and keeps the pairs, not counts: per ROI of the fly's
    own, the predicted one overlapping it most, its name and their IoU; and the same per
    predicted ROI (`<fly>_by_glomerulus.json`). On the 77 live predictions scored, they
    give al-diag-seg's own `glomeruli.csv` and named counts again.
  - *Against the fly's ROIs as they are now.* A file is of its labels' and the RoiSet's
    sizes and times: once the prediction is refined, or the experimenter draws the ROIs
    again, it is made again the next time the box is shown. So the sums follow the
    experimenter's ROIs, and may differ from a prediction's own scores (of when it was
    made): the box says how many flies' ROIs changed.
  - *What is counted.* From a drawn glomerulus: the predicted ROI overlapping it most, on
    it at al-diag-seg's IoU for names (over 0.3), found at its IoU for detection (0.5).
    From a name the model gave: the fly's own ROI its ROI overlaps most. An ROI named as a
    glomerulus the fly has drawn, but not on it, is told apart by whether it lies over it
    on planes where it is not drawn (half of it or more, seen from above): planes are far
    apart, and a glomerulus on two of them is often two ROIs, of which one gets the name.
  - *The sums are made at each request* (0.2 s for 75 flies: the files are kept parsed
    while unchanged), so they need no invalidating when predictions come and go.
- **A prediction's ROIs are edited as one copy of them, saved whole at each change**
  (`roi_edit.js`, `player.js`, `predictions.save_edited`). What a model predicted is a
  result, to compare an edit or another model with, so it is never changed: the viewer
  only draws those ROIs, and the fly's own. Editing is of a copy, one per prediction (not
  per image: every image of the fly shows the same ROIs), kept in the prediction's folder
  as `<fly>_pred-edited_RoiSet.zip`, as ImageJ would save it, so it is in the download and
  al_analysis reads it. The predicted outlines are marching-squares contours, a point per
  pixel edge (118 a ROI on average in prediction 2), too many to drag, so the copy is
  usually made simplified: Ramer–Douglas–Peucker on the closed outline, between its
  leftmost point and the one farthest from it each way round, its tolerance the distance in
  pixels a point left out may be from the outline kept. It was chosen over smoothing or
  area-based thinning because its one number means something in the image, and the points
  kept are the outline's own, so nothing moves but corners cut. At 1 px, the default, 13
  points a ROI were left of 118, covering the same pixels as before but for 3% of them
  (median IoU 0.97, least 0.91); at 2 px 8, and 7% (0.93, 0.78). Simplifying is always of
  the ROIs as predicted, never of the copy, so its result does not depend on what was
  tried before. Points are edited as ImageJ's polygon selections are (drag; Shift-click:
  the point becomes two, a third of the way to each neighbour; Alt-click: deleted, down to
  three), with Ctrl-click also deleting, as GNOME keeps Alt-click for moving windows. The
  history to undo through is the browser's, of whole states (the copy is a few thousand
  points), and every state reached, by an edit or by undoing one, is sent whole and
  written in place of the last (a new zip, then renamed), so the server needs no notion of
  an edit. Each save says which revision it was made from, and one made from an older
  revision is refused (409) rather than written over someone else's; deleting the copy
  keeps the `.json` beside it, so that revisions never repeat. No login, so who saved is
  the name set in Settings, if any, and the IP address, as for fits.
- **Fitted models of the KC-remapping experiment queue are run from rebuild archives, not
  rebuilt from their parameters** (`model_runs.archive_plan`, `model_worker.REBUILD_SCRIPT`,
  pyolfsysm.rebuild). Their mechanisms (a glomerulus gain, breadth-weighted APL weights, an
  APL→PN cap) are Python glue in the queue's E10_joint_fit.py that builds the weight arrays
  `fit_mb_model` takes, from data in the queue's shared folder; so the queue saves each fit's
  arrays and parameters as an archive beside its params.csv, checked to reproduce its spike
  counts exactly, and olfdb imports that with the baseline and runs it with pyolfsysm.rebuild
  (`simulate_at`; tuned: `tune_threshold`, the threshold alone). olfdb then knows nothing of
  the mechanisms, and any fit the queue can archive can be run.
- **The AL atlas tab's meshes are made once, offline, and served as static files**
  (`static/atlas/grabe2016.json` and `.bin`, 2.8 MB, made by `make_grabe2016.py` beside them from
  al_atlas' `labels.tif` at the commit the Dockerfile pins, its checksum checked). The web image has
  no scikit-image, and the meshes never change, so nothing is computed on the server: each
  glomerulus' label is binned in-plane to about 1 µm, smoothed (0.7 µm) and surfaced by marching
  cubes, about 3,000 triangles each, vertices as int16 hundredths of a µm. Colours are by
  glomerulus name (both lobes alike): DSatur graph colouring of the glomeruli within 1.5 µm of
  each other, over 10 colours, which no two neighbours then share, each taking the colour whose
  nearest glomerulus of it is farthest. The atlas' axes (its stack is tilted about 45° between
  dorsal and anterior) are found from the glomeruli's names: D against V, the second letters A
  against P and M against L, made perpendicular (anterior was 1–10° off, medial 20°, as names
  are coarse), so the arrows need nothing said of the stack's orientation.
- **A prediction's ROIs are refined from what it kept, with it or after** (`refinement.py`,
  `fit_worker.run_refinement`, al-diag-seg's `Model.refine`). The steps that keep neighbours out
  of the model's ROIs (split, then trim, margin, core) need nothing of Cellpose but its cell
  probabilities (core), so a prediction keeps those (`<fly>_cellprob.tif`), the atlas on the
  fly's grid (to name split ROIs again) and its own ROIs' names, and refining is the same job
  whether asked for with the prediction or later from the list: always from the model's own
  ROIs, which stay beside the refined ones to compare with. Split cuts the joined ROIs' in-plane
  masks and joins the planes again as the model does (nearly what splitting before joining did:
  the masks are those Cellpose made, but for objects under 15 voxels and holes, which joining
  drops and fills). The prediction's stored result stays the model's own; while a refinement is
  done, the result read (`predictions._row`) is of the refined ROIs, so a failed, interrupted or
  newly asked refinement leaves the model's own, its `RoiSet.zip` copied back at once (`undo`).
  A look for missed glomeruli made of other ROIs than those now used is deleted; edited ROIs, a
  copy someone made, are kept.
- **Glomeruli a prediction's ROIs miss are looked for in the fly's movies, and only ever
  proposed** (`nmf_check.py`, `fit_worker.run_nmf`, al-diag-seg's `alseg.nmf`; the viewer's
  *Look for missed glomeruli*). Cellpose outlines what the average image and the odors'
  mean responses show; on fit 7's 4 held-out flies its ROIs match 183 of the 325 manual
  in-plane outlines (IoU ≥ 0.5) and leave 57 nearly bare (IoU < 0.2). The look goes by the
  movies instead (every recording's `mocorr.tif`: each trial's time points less its
  baseline, 840 to 2,460 a fly), plane by plane: a non-negative factorization with a
  footprint per ROI (started at its mask, kept within 2 µm of it) and free footprints for
  what those leave unexplained, started inside the hull of the ROIs and off them. On the
  GPU when no fit has it (14 to 22 s a fly once its movies are read; the worker's
  prediction thread runs it, after the predictions waiting), else on the CPU (2 to 6
  minutes on 8 threads: the one step here the GPU is worth having for).
  - *The tests are what make a candidate, not the factorization.* A free footprint is
    mostly the light round the lobe and between ROIs: of 901 free footprints' places on
    those flies, 30 lie on a manual outline the ROIs did not match. A place is proposed
    only if it is at least 20 µm² and holds a circle of 2.5 µm, lies in the ROIs' hull,
    answers odors reliably (the odors explain at least half the variance of its trial
    responses) and not as a mixture of its neighbours (their tunings, mixed as best fits,
    leave at least half of its own unexplained). That leaves 25: 8 on a manual outline the
    ROIs did not match (5 at IoU ≥ 0.5) and 17 where none is drawn, which says little
    against them, as outlines are drawn on a glomerulus' clearest planes only. 16 of the 25
    join an ROI on the plane next to theirs (overlapping it, with a time course
    correlated at least 0.7: more of that ROI, on a plane it had no outline on); where
    both lie on manual outlines (5), those are of the same glomerulus. The numbers depend
    little on most of the factorization's settings (19 to 31 candidates, 8 to 10 of them
    on such outlines, with fewer or more free footprints, other blurs, time courses of
    either sign, twice the passes, or only the time points with odor), more on how far a
    free footprint may reach, how far from the ROIs it starts and the threshold of its
    place (17 to 40, and 5 to 9), and most on taking each pixel over its noise: without
    that, 16 and 4 (`notes/nmf_missed/`: the try-out's scripts, and the check of
    al-diag-seg's own).
    Each test alone leaves 426 to 817 of 911 places; left out of the five, the hull
    leaves 63 for 25, the circle 43, the area 25, and reliability and novelty 122 and 104,
    with 15 and 17 on such outlines for 8: those two do the most, and trade candidates for
    outlines found. All five, the number of places tried, and whether masks are cut, are
    settings of the look in the viewer (`nmf_check.SETTINGS`).
  - *The tests need no factorization to say something of the ROIs there are.* The look
    also puts each predicted ROI's own outline on a plane to them (`alseg.nmf.find`'s
    ``rois``), and the viewer marks those under the look's thresholds of reliability and
    novelty, with the numbers of each on hover; asked for with nothing factorized
    (``n_free`` 0), that is all it does.
  - *Masks over two glomeruli are not found so.* A rank 2 factorization of each mask's own
    pixels proposed parts for 5 of the 11 masks holding at least 40% of two manual
    outlines (2 with each part on its own), and for 159 others, with no measure (the
    parts' correlation, the fit gained, their reliability) telling them apart, as the
    movies' unmixing found before. So the look cuts the masks al-diag-seg's `--split`
    would, by the per-trial dF/F maps: 4 of the 11, and 23 others. These are listed with
    the rest but not ticked to begin with.
  - *Candidates are cleaned as the prediction's ROIs were, and named as the model names*:
    by the steps of the prediction's options that need nothing of Cellpose (`trim`,
    `margin`; of the ROIs with the candidates in, only the candidates' own pixels are
    taken, so the ROIs stay as they are), and by `identity.assign_identities` with the
    atlas on the fly's planes, which a prediction now keeps (`<fly>_atlas_prior.npz`; one
    made before is registered again, 8 s without an anatomical stack, minutes with). Two
    namings are kept: the predicted ROIs' names fixed, the candidates named among the
    glomeruli left (what the viewer shows them as), and all ROIs named again together.
  - *Merging is the viewer's, into the edited ROIs, and one change to agree to.* What a
    model predicted stays a result; candidates ticked become part of the edited copy
    (`nmf_merge.js`), a state like any other: saved whole, undone whole. Before it is
    made, a box lists it: each ROI added, marked NMF, and each ROI whose name changes,
    marked predicted or NMF. Names are by default all given again together, since a
    candidate may be the better fit for a name a predicted ROI holds (in the check above,
    merging six gave a numbered predicted ROI the name of the manual outline it lies on);
    or the predicted ROIs keep theirs. An edited ROI is known by its name, which says its
    label (a glomerulus names one ROI; one not named is its label's number), so renaming
    needs nothing kept per ROI, and outlines edited by hand stay as edited; the edited
    ROIs' `.json` says which candidates were merged and every ROI's name then, so that
    simplifying again makes the same merge from the predicted ROIs and the look, at the
    new detail. In the list and on the image, ROIs from NMF stay marked.
  - *Naming some of the candidates is asked of the fit worker* (`nmf_check.call`, the
    `worker_calls` table: the web server has no al-diag-seg, and waits up to 90 s for a
    thread of the worker that does nothing else). All of them together, and any of them
    with the predicted names kept, are as the look left them, and need no worker.
- **Model data is read where it is, never imported** (`model_data.py`): the Admin tab keeps
  only a folder's path on tensor, its lists of parameters and its patterns of spike count
  files that are not models (`model_sources`), and the
  Models tab scans it each time it is opened (its `params.csv`, `provenance.json` and spike
  count files, by name, size and time: a few tenths of a second for 2,000 files; parsed
  again only when they changed), so experiments archived into it since are listed without
  adding it again, and nothing of it is backed up or kept stale. A run is read from its
  parquet file when opened. Its id is its file's path on tensor, so links to it, and
  Compare's list of runs (in the browser), outlive the folder's being deleted and added
  again.
- **A model is a `params.csv` row; its experiment's `provenance.json` adds parameters** to
  each of its rows (flattened: a nested key by its path, `base->n_spikes_for_response`; a
  list as its JSON), the row's own column winning where both have one, even when empty
  (the archive leaves a cell empty where its experiment's value does not apply, e.g.
  `claw_thr` of a model with no per-claw threshold). A parameter is "the same for every
  model" when the models that have it agree: with blanks counted as values, every one of
  the KC-remapping archive's parameters would differ, as most are of one experiment.
- **A nested `provenance.json` key under a model's tag, variant or base is of that model
  alone** (`model_data.own_params`), named with `*` for the name (`runs->*->seconds`), and
  not shown for the others: E37's `runs`, keyed by tag, alone made 828 of the archive's
  1,679 columns, each set for one of its 15 models and blank for the other 907 (808 are
  left). Only keys equal to a name of a model of the experiment count, in a dict most of
  whose keys are such names (`model_data.keyed_by_model`: `variants` in E11, E14, E15, E17
  and E38; `bases` in E1, E2, E3, E16 and E43; `runs` in E37; E6's `meta`, as the archive's
  writers said), and not at the top level (E3's `bouton`, its base's settings): elsewhere
  such a dict is of the whole experiment (E54's `runs`, one record of the run; E9's
  `scales`, keyed kc, bouton and both, though bouton is the base of some of its models).
  That is shown once, for an experiment clicked, rather than as columns on every model.
- **A `provenance_<tag>.json` beside a `params.csv` is its model of that tag's own**
  (`model_data.FIT_PROVENANCE`; exact tags): the joint fits' (bounds, loss weights and
  targets, the fit they started from, commits), 116 in the archive, 105 of one model each.
  It is shown when one of that model's runs is opened and put in its files' download, not
  made columns; those of no tag (E51's `provenance_comparison.json`) are listed with their
  experiment.
- **The Models tab shows `params.csv`'s columns by default** (96 of the 808), and the
  `provenance.json` keys of those names (an experiment's value for all its models): the
  rest are what made the models (scripts, commits, hosts, notes, plans) and each model's
  settings, which a box shows. Its table draws only the rows and columns in view (and some
  either side, again once the view nears their edge), its columns' widths fixed from their
  longest values (`table-layout: fixed`): drawn whole, 908 models by 1,679 parameters were
  1.5 million cells, which took Chrome 40 s and crashed a browser; drawn so, ~3,000, in
  about a second (mostly the server reading the folders). The browser's find sees only
  those drawn, so the tab has its own, over every value shown.
- **Baseline models are chosen in the Admin tab and shown first** (`model_baselines`,
  `model_data.baseline_listing`), in a table of their own with the `params.csv` parameters
  they have, from a request that reads only their experiments' folders (~20 ms, against
  ~0.5–1.5 s for every model's), so they are shown while the rest load. A baseline is kept
  by its experiment's folder on tensor, its tag (or variant), base (E14's models of two
  bases share tags) and row (E35 has two rows of one tag), not by the folder's id or the
  row alone, so it survives the folder being deleted and added again, and rows added
  before it. Each is listed with a few sentences in plain words of how its model was made
  (`model_data.baseline_summary`, shown by its *Summary* button), kept in the repository
  (`app/baseline_summaries.json`, by its experiment's folder and name) rather than in the
  database or on tensor: they are written with the models, and a folder of model data
  carries none of them.
- **Reference models are made by a script of the repository, with pyolfsysm's definitions**
  (`scripts/make_baseline_models.py`, run where olfsysm is, e.g. the KC-remapping queue's
  venv: not by the site): the queue's bouton base again and its controls
  (`pyolfsysm.baselines`), each tuned with APL on and run with APL output off, written to a
  folder laid out as the queue's archive (a `params.csv` row per model whose
  `base_kwargs_json` and columns are its every setting, so the model worker runs it as
  made), and chosen as baselines through the Admin API (`--register`).
  How they were made is said at length, with their tuned values, in `app/baseline_details.md`, served
  with the baselines as HTML (`model_data.baseline_details`) and shown folded under their table
  (*Model details*).
- **Baseline models are run on datasets by a worker of their own, one at a time**
  (`model_runs.py`, `model_worker.py`, `orn_input.py`): a `model_runs` row per run, claimed
  only while none is running (`model_runs.claim`), by a third container (the Dockerfile's
  `model` stage) that has olfsysm. The web server has no olfsysm, so the worker says what it
  is (`data/model_runs/worker.json`, every 20 s: the arguments `fit_mb_model` takes, its
  olfsysm build and checkout), and from that the web server works out which baselines can be
  run (`model_runs.plan`): a baseline's `params.csv` row is taken as a call of
  `fit_and_plot_mb_model` (its `base_kwargs_json`, its other columns that are arguments of
  it, its threshold and APL weights as pyolfsysm's `optimizable_model_params`, its
  `target_rate`), and any other column that is not off (0, false, or 1 for a gain) is a
  mechanism of the experiment that made it, which nothing here can run: the reference
  model (E44: a gain on eight glomeruli, a breadth exponent) is so, and says so. How a
  baseline is run is kept with the run when it is asked for, so it runs as asked even if
  the baseline changes. olfsysm is in an environment of its own in that image
  (`OLFDB_MODEL_PYTHON`): hong2p's extras need pydantic 1 and the app pydantic 2. The model
  is run by the script written into the run's folder (`run.py`, in a process of its own:
  stopped by killing it, its output its log), the same one that runs it again elsewhere,
  so what is offered for reproducing a run is what ran it. Progress is by the clock
  (against the median of the last runs tuned alike: `fit_and_plot_mb_model` says nothing
  of how far it is), with its log's last line. Its spike counts are copied into a
  folder laid out as an experiment of one model (`view/`: a `params.csv` row, a
  `provenance.json`), so the Models tab opens, filters, compares and downloads them as
  any model's (`model_data.JOB_RUN`, ids `olfdb:runs/<id>/<file>`).
- **ORN responses are scaled into spike rates by one factor, from Hallem & Carlson's**
  (`orn_input.scale`): the least-squares factor through zero (no offset: 0 response is 0
  change, as pyolfsysm's own dF/F fit has it) over every odor and glomerulus the datasets
  share with the built-in reference dataset of all Hallem & Carlson tabulate
  (`reference_data/hallem_carlson_2006.csv`, made by `make_hallem.py` from olfsysm's
  tables; each chemical's CID and InChI looked up once, there, and kept in the file), odors
  matched through the odor table (theirs by those identifiers, as the Reference data tab
  matches any file's; else by name), their dilution one log₁₀
  unit above ours (`HALLEM_SHIFT`: their 10⁻² our 10⁻³, pyolfsysm's convention), else the
  nearest within the Merge tab's tolerance. Unlike pyolfsysm's own pipeline, flies are
  not each scaled first (the datasets are means over flies already, as merges take
  them), so its megamat factor (about 170 per unit dF/F) is not pyolfsysm's 127. With
  fewer than `MIN_ODORS` odors or `MIN_POINTS` pairs in common, a factor from them alone
  is too noisy (four odors gave 466), so the datasets are pinned to the combination of
  all datasets of their coding unit first (`_combination`: merged as the Merge tab
  merges groups, each dataset a group scaled to the average of the responses more than
  one has), and that to Hallem's. The factor is from every panel's odors, whichever
  panels the model is run on (diagnostic panels, left out of the model by default, have
  most of what is in common with Hallem's). Glomeruli not measured for every odor are
  left out rather than filled in: left out, a glomerulus has no input for any odor,
  where a 0 for some odors would make those odors differ by it.
- **A baseline's files are imported when it is chosen, and it is shown as imported**
  (`model_data.import_baseline`, into `data/model_baselines/<id>/`, laid out as its
  experiment's folder: its runs, `params.csv`, `provenance.json` and its fit's
  `provenance_<tag>.json`), unlike other model data, which is only read on tensor: so
  backups have the models others are measured against, and a baseline stays what it was
  when chosen, also if its files on tensor are changed, rewritten or lost. Its runs'
  ids are of the copy (`olfdb:baselines/<id>/<file>`), so opening, comparing and
  downloading it read the copy; the table of every model still reads tensor. Each time
  it is listed or a run of it opened, its files on tensor are compared with the copy
  (`model_data.drift`): its own row of `params.csv` (not the file, whose other rows
  change as rows are added), the keys of `provenance.json`, and its other files by
  SHA-256 (hashed again only when their size or time changes, so this costs a stat per
  file), and runs or a fit's provenance added on tensor since. A difference is said, not
  taken: *Import again…* in the Admin tab takes tensor's files in place of the copy (the
  backups made before keep the old one). Files rather than BLOBs in the database, as for
  datasets: the code reading runs takes them as they are, by path.
- **Collections of models are named groups kept in the repository, apart from the baselines**
  (`app/model_collections.json`, `model_data.collection_listing`, shown in the Models tab after
  the baselines and their run tool, before every model): a group is a key, a title, a
  description of what it tested and found, an experiment's folder on tensor and its models (by
  tag or variant and base, with a summary each). In the repository rather than the database
  with an Admin control, because the texts are written with the models (as
  `baseline_summaries.json`), a group of a dozen models with a paragraph each is edited more
  easily as a file than as a form, and every site gets them by deploying. Apart from the
  baselines because a baseline is one model others are measured against, run on datasets
  by the model worker, where a group is an experiment's models shown together; mixing them
  would put 16 more models in the baselines' table and run picker. The machinery is the
  baselines': a group's table is drawn by the same code (`models.js` `_pinnedTable`), its
  models' fit_mb_model kwargs found when imported (`model_data.model_kwargs`), its files
  imported as a baseline's are (`_model_files`, `_copy_in`: all of the group or nothing,
  into `data/model_collections/<key>/<experiment folder>/`, recorded in `model_collections`),
  and their drift from tensor told as a baseline's (`_drift`). Its runs' ids
  (`olfdb:collections/<key>/<experiment folder>/<file>`) are read from the copy once imported
  and on tensor before, so they stay the same, and need no folder of model data added: they
  are shown even when the listing of every model cannot be read.
- **A collection's model has the queue's Summary's matrices** (Tom, 2026-12-14: its *Matrices*
  button, `apl_matrices.py`, `apl_matrices.js`): Yang's APL16 KC data (control flies, APL output
  blocked (TNT), their difference) above the model's (APL on, acute APL off, their difference),
  each 1 − the cosine similarity of two odors' responses across KCs, on the Summary's scales
  (viridis from 0 to 1; one diverging scale for both rows' differences) and with its statistics.
  The KC data's response rates are by the queue's criterion of record (a trial mean above 1.97
  baseline-noise SDs, from datasets 23 and 22: its 0.068 and 0.156 over the 16 odors), or not
  given at all where those datasets are missing, rather than by another criterion.
  The KC data's is the queue's own matrix (per recording, of trial means, the mean over
  recordings: reproduced from datasets 20 and 19 to 1e-9), the model's its raw readout of spike
  counts, as the Summary's buttons read them, not the calibrated one; on E14's base model the
  loss, mean, ρ and response rates are the queue's `by_variant.csv` to 6 decimals. Computed on
  the server, from the runs' files and the datasets' per-unit values (the KC data's distances
  once per process and dataset: about a second; a model's then ~0.1 s), drawn in the browser
  with the site's own colormaps, rather than the Summary's PNGs, which exist only for the models
  its pages name. A model's odors are the KC data's by chemical, at its concentration or within
  1 log10 unit (the queue's rule: the model's paa, euc and -aPine inputs are ORN data at -4,
  -1.75 and -1.5 for the flies' -3, -2 and -2), marked; others are left out and named, so a run
  on the megamat panel is shown on the 12 odors it shares with APL16 (with the same model on the
  APL16 panel named, where its collection has it), rather than not at all.
- **A spike count file is matched to a model by name**, as the archive names them
  (`[<base>_sp<rate>_]<tag>_<condition>_spike_counts.parquet`, with no separator between
  the parts but `_`, which tags have too): the model whose tag (or variant) is in it as
  whole `_`-separated parts, the longest such; of models with one tag (E14's, of two bases),
  the one whose base begins the name. What follows is its condition. Its runs are listed
  those in the experiment's folder first and APL on first (`read/on` before
  `read/acute_off` too), and their buttons say a folder only where the model's runs are in
  more than one (`models.js` `runLabels`): E171's are all in `read/`, and `read/on` on each
  of 45 rows only took the table's width. A file of a folder
  with a `provenance.json` of its own and no `params.csv` (E5's `hal_probe/`, models named
  otherwise) is of no model of its parent's, rather than matched to one by a shared tag.
  A link (inside tensor) is read as the file it leads to, under its own name.
- **Spike count files known not to be models are named by patterns set per folder**, in
  the Admin tab, not by rules about one archive's names in the code: the KC-remapping
  archive keeps intermediate fits (`…_base_acute_off`, the untuned base's APL-off run, which
  only weights APL by each KC's breadth) and copies (`partB/`, made by its trial-noise
  pipeline) beside its models. Those of no model that a pattern matches are only counted,
  so the Models tab's list of files of no model points at what is missing from a
  `params.csv` (as E49_low_conc_kc's was, 2026-11-09). The patterns never take a run from a
  model: `*_base_acute_off_spike_counts.parquet` also matches E13's `bouton_base` model's
  `acute_off` run (and 64 others), which stays its run.
- **A model run is compared as a dataset is, on odors only**: in the Compare tab its odors
  (matched to the odor table as a dataset's are: as `<abbreviation> @ <log10 conc>`) by its
  KCs (those the Models tab kept: spiking to any odor, by default), so its odor–odor
  similarities, their correlations with others' and side by side are those of datasets.
  An odor a run names with no concentration (`2h`, not `2h @ -3`) is still matched to the
  odor table, but to no dataset's odor (theirs have one).
  It is not compared on glomeruli (it has none) nor on a panel's odors (it has no panel).
  Its spike counts are shown on a log scale of 1 + each count (they are counts, most of
  them 0), here and in the Models tab, white to red: the red half of the responses'
  blue–white–red (`oklab-red`, its lightness linear too), so a model's counts read in the
  same hue as the responses they are compared with, counts having no negative side.
- **Matrices other than neural data are clustered only where they say what their rows and
  columns are** (`cluster` of what `setGenericData` is given: so far a model run's, KCs
  and odors), by `clusterMatrix`, as `clusterNeural` clusters a dataset's: its rows all
  together (then ungrouped), its columns within each group, over what is not removed. Not
  reference data, whose axes are often not alike enough to be (a chemical's pathways), nor
  Compare's linked matrices, whose rows must stay level with each other's. Whether to is
  kept by kind of viewer (`clustered` in the browser), apart from datasets', so that
  clustering a model's 1,700 KCs does not start a 25,000-ROI clustering in Browse.
- **The laser wavelength is never read from `Experiment.xml`**: ThorImage's
  `MultiPhotonLaser` value does not follow changes made to the wavelength at the laser,
  so the wavelength is only ever entered in the form.
- **The odor table is the app's own copy** of a Google sheet, synced one way. The sheet
  is read through its CSV export (shared by link: no credentials, nothing written back),
  its link set in the Admin tab and kept in the database (`settings`), so that it is
  used at once and backed up with everything else (`OLFDB_ODOR_SHEET_URL` is the
  fallback). More aliases can be listed one per row in a second tab named `aliases`
  (`odormeta.ALIASES_TAB`: easier to paste into than cells of `;`-separated ones), read
  from the spreadsheet's export as xlsx, as a tab alone can be exported only by its
  number, which its name does not tell (and the export that takes a name gives the first
  tab for a name there is none of). They are merged into the rows' own before anything
  else sees them (`parse_sheet`), so the fingerprint, the diff and the table have them as
  any alias; unlike a shared abbreviation in the rows, which only warns, an alias there
  that is given twice or is another odor's name, abbreviation or alias is an error
  (`add_aliases`): the tab is for lists pasted in, which is where such slips come from.
  A sync is two steps: a preview validates the sheet and diffs it against the database,
  then an apply adds the new odors plus only the changes and deletions a user confirmed,
  logged in `odor_syncs` (tied to no one, whether from the sheet or a CSV import from the
  Admin tab). The rest of the app uses the database copy, so it keeps
  working without the sheet. A dataset's odors are matched to the table through its odor
  YAML when it has one, otherwise by abbreviation, and a dataset is saved only once each
  is one odor there, so that every dataset's odors are known; the upload form can sync
  the new odors from the sheet itself (the apply above, with no changes or deletions), as
  only a person can add one there. An upload waiting on that is kept: in the browser
  (`localStorage`), and on the server for `OLFDB_STAGE_TTL_HOURS` after it was last used
  (each request to it touches its folder). Odor structures are drawn on the server by
  RDKit, as SVG (`odormeta.structure_svg`, kept in memory), from the InChI of each CID:
  fetched from PubChem once (a hundred CIDs per request, the first time a structure is
  wanted without one) and kept in the `pubchem` table. PubChem is asked again about a CID
  it had no InChI for only after an hour. Vapor pressures and molar masses come from
  PubChem too, through chemutils (`chemutils.inchi2vapor_pressure`, `cid2molar_mass`),
  looked up in a thread after each sync and when the server starts (once the InChIs
  missing are fetched), one odor with an InChI at a time, each saved in the `pubchem`
  table as it comes (none found is saved as looked up, and not looked up again; one that
  could not be is tried again after an hour), and then those added meanwhile. What else
  the Headspace calculator needs is looked up and kept the same way, when it is first
  needed (see [Headspace calculator](#headspace-calculator)).
  chemutils runs in a process of its own (`chemprops.py`), as importing it changes the
  logging of the process that imports it (a handler printing stack traces with
  warnings, and a log file in the home folder, or in older versions on the root logger,
  beside its code), with its cache and its log of warnings (`CHEMUTILS_LOG`, read on
  import) in the data folder, its warnings not printed, and a ChemSpider API key set, so
  that it reads and writes nothing in the home folder, which Landlock denies the server. chemutils keeps what it looked up in that cache; it
  does not keep failures, so the server remembers those itself (in memory) to not ask
  again at once, and tries again, after a few seconds, a lookup a server was too busy
  for (PubChem answers 429 to more than 5 requests a second, as the first lookup of
  every odor's molar mass made).
  As both the database and chemutils' cache keep what was looked up, a newer chemutils
  (pinned to a commit in `requirements.txt`) changes nothing by itself. So each value
  keeps the commit that looked it up (`pubchem.<property>_chemutils`), and
  `chemprops.CHANGES` lists the commits that changed what a lookup gives (95a66c6:
  vapor pressures only from PubChem's values near 25 °C; 9196a0c: densities relative to
  water read; fda8e3b: PubChem's estimated vapor pressures used only without measured
  ones, and each said to be measured or not, and Henry's law constants of rows given as
  inequalities left out), which the Admin tab compares them with, to look those up again with
  chemutils' `ignore_cache` (which also replaces what its cache keeps). Values from
  before commits were kept count as older than every change. A chemutils commit that
  changes a lookup needs adding there, and each one pinned to `chemprops.COMMITS`
  (DEPLOY.md, "Updating chemutils").
- **The heatmap is a virtualised canvas**: only the visible cells are drawn, so 10k+
  rows scroll smoothly. The default colormap is built in Oklab so that lightness is
  linear in |value|, with white at 0 and blue and red poles of equal lightness: "twice
  as dark" means "twice as large" on either side, which the ColorBrewer and Moreland
  maps only approximate. Distances (a reference dataset's `pairwise: "distance"`, or its
  values in Compare) start in plasma reversed, not viridis like other values of one sign:
  the nearest, those that matter, brightest, in a map that can't be taken for viridis
  (and whose ends are neither black nor white, against either theme's background); the
  sequential colormap chosen is remembered apart for them (`_genericColormap`).
- **Log color scale** (`makeNorm('log')`): for sequential colors, of the positive values
  (0 and below the lowest color), chosen automatically when none are negative and the
  positive ones span 3 or more orders of magnitude (`LOG_DECADES`), as VCF's
  quantities do (1e-6 to 2e6 mg/kg); its colorbar is labelled at its ends and every power
  of ten between them, or every 2nd, 3rd... evenly, where their labels would overlap
  (`spacedTicks`, as for every colorbar, on screen and in figures, each tick marked). With
  only its ends and one or two between, a log scale read as linear: LOTUS's 2, nearly
  halfway from 0 to the 10 labelled, looked too bright for a 2. A reference dataset can ask for it whatever its values
  span (its meta's `scale`: `lotus.scale`, of counts of organisms or papers, where most
  cells are a few and some hundreds). Counts (none negative nor fractional, some 0) are
  instead on a log scale of 1 + each (`makeNorm('log1p')`), as 0 would otherwise share
  the lowest color with 1: a chemical not reported in a family, with one reported in a
  single organism of it. The scale chosen is kept for the matrix it was chosen for (by
  its file stem), not for all: log chosen for LOTUS made MetaCyc's 0, 0.5 and 1 its 0.5
  to 1, 0 the color of 0.5.
- **The version in the footer** (`app/version.py`): the commit the code is of, whether
  the code built (`app`, `config`, `manage.py`, `requirements.txt`, `Dockerfile`) differs
  from it, and when it was built. The image is built from the working tree, which is
  often ahead of its last commit, so "with changes not committed" (and the build time)
  says when the commit alone does not name the code. Only the Dockerfile's first stage
  sees `.git` (with git), writing `VERSION.json` for the image; run from a checkout, git
  is asked as the server starts. A page shows the version it loaded, and on being looked
  at again (at most every 30 s) asks `/api/health` again: a tab left open across a
  deploy runs the old scripts, which once passed for a fix that did not work.
- **Colors as the colormap has them**, to be read off the colorbar: its bar is drawn in
  whole pixels of the screen (`drawColorbar`), as columns a CSS pixel wide left seams at
  125% or 150% display scaling, through which the page darkened every color (a quarter,
  on the dark theme); and the hovered cell is left out of the crosshair shading its row
  and column, which lightened it twice.
- **Sorting a matrix** (`sortedByValues`): of reference data, each row (or column) by the
  mean or largest of its values over the columns (or rows) shown, within its group; an
  axis shared with a linked viewer (side by side in Compare) keeps that viewer's order.
- **Clustering runs in web workers.** Distances use only the entries both vectors have
  (like pandas' `DataFrame.corr`), so missing values are fine. They are computed in
  blocks of rows spread over the workers, and average linkage (UPGMA, merges in scipy's
  convention) then runs in one worker directly on those blocks, never copied into one
  buffer; blocks are transferred between workers, as they cannot share memory. Memory
  limits it to 30,000 rows (a KC dataset's): their distances, as float32, take 1.8 GB,
  all in the linkage's worker; about 45 s of distances (spread over the workers) and
  25 s of linkage, measured in SpiderMonkey. So a stored dataset's clusterings are kept
  on the server once a browser has made them (`clusterings`, deleted with the dataset,
  the 24 most recently used of each, left out of backups' fingerprint as a cache): each of
  ROIs, or of a panel's odors, under what it is of (`CLUSTER_VERSION`, metric, the ROIs and
  odors left out, axis, panel and number of items), looked for before clustering (so
  clustering odors too does not cluster the ROIs again). The server checks that one is a
  clustering of that many items (a permutation, merges of clusters there are), not that
  it is right: anyone on the network can keep one, as anyone can upload.
- **Rows and columns moved or removed in the viewer are edits of the data's axes**, not
  of the screen: keys (units, odors) removed and the order they were dragged into,
  applied to the order chosen in the toolbar, so they hold when the matrix is transposed
  or shown by trial. Clustering always starts from one fixed order of what is left, as
  average linkage keeps the input order on ties and in which branch is drawn first.
- **Movies are read on the server, a few planes at a time.** The browser asks for planes
  (`/api/movie/planes`) and gets plain little-endian numbers, which it colours itself:
  it never parses a TIFF or reads a whole movie, and Z max projections are computed
  where the data are. A TIFF is memory-mapped when its data are in one piece (as
  tifffile writes ImageJ hyperstacks), in the file's byte order (hong2p writes them
  big-endian; tifffile gives the type in the machine's), and read page by page
  otherwise; a ThorImage `.raw` is memory-mapped by its `Experiment.xml` (time, then Z
  with flyback frames, then channel, as hong2p reads it). Open movies are kept (the last
  few), so a TIFF's header is not read again for every plane. ImageJ ROIs are read with
  roifile, and each is drawn on its Z plane: the hyperstack Z of the ROI, or its stack
  position on a volume (as hong2p reads them, ROIs being drawn on per-plane average
  images). Contrast is set in the browser from the plane shown, as ImageJ's B&C window
  sets it (its Auto, Reset and slider arithmetic, over a 256-bin histogram). A movie opens
  at Reset's levels of its strongest plane (each plane's first time point read alone, at
  most 32 MB of them, evenly spaced), not Auto's of the first: one level for every plane,
  which a first plane dimmer or brighter than the rest no longer skews.
- **An ROI's responses are computed only from what they need** (`roi_responses.py`, the
  player's `P`). Of each of the fly's recordings, it reads the ROI's plane, the rows its mask
  spans, and each trial's time points up to the end of its response window. The numbers are
  an extraction's, to the last bit. With the movies in memory, this is 0.1 to 0.4 s for a fly
  of six recordings, against 2 to 15 s reading them whole.
  Read from tensor the first time, it is about as slow either way (4 to 6 s): tensor reads
  whole records of its disks, whatever part is asked for.
- **So a player's movies are held in the web server's memory** (`movie_memory.py`). A player
  open on a movie with the fly's own ROIs has the movies its plots read loaded in the
  background (1.3 GB in about 15 s from tensor), after which an ROI takes 0.2 to 0.3 s on
  any plane. The page cache alone was not enough: what it keeps cannot be counted or freed.
  Memory is bounded by slots, one per player, two by default (Admin tab). Opening a movie
  takes a slot only if one is free, but a plot evicts the least recently used one, a closed
  player's first. A closed player keeps its slot 30 s, in case it is opened again.
  Odor order follows al_analysis' `sort_odors` (hong2p's `panel2name_order`, copied here, as
  the pinned hong2p predates it). A panel without such an order uses its stimulus YAMLs'
  `pins2odors`, else the order presented.
- **Motion-corrected movies are found as al_analysis lays out a fly's folder**, not by
  listing every TIFF in it, which also has its dF/F volumes, averages and the suite2p
  run (twice, through its link): the fly's recordings registered together
  (`mocorr_concat.tif`, linked to the suite2p run's folder, whose `<recording>.tif` are
  the recordings in it), and one movie per recording folder not in it (`mocorr.tif`,
  else `flipped.tif` or `raw.tif`). A movie of several recordings is in each of them
  when the raw and motion-corrected data are compared. Only a fly's folder with neither
  (or a folder with no fly's folder in it) has every TIFF listed. Nothing caps how many
  are found: comparisons are of every recording. A movie's trials (odors by frame) are
  al_analysis' `trial_frames_and_odors.json` next to it; a raw movie has its recording's
  from the motion-corrected data, the frames being the same.
- **A fly's dF/F images are put together from its recordings', not read from al_analysis'
  `*_dff_concat.tif`** (`trial_dff.compute_fly`): those are in the order recorded, and only of the
  recordings registered together, while ROIs are looked at beside `P`'s plot, which has all of them,
  diagnostics first. Both use `extract.recordings` and `roi_responses.order`, so the plot's columns
  and the images are one order. Whoever made each recording's `trial_dff.tif`, its numbers are kept
  as they are; but if any recording has none as new as its movie, and the fly no `*_dff_concat.tif` as
  new as its own, all are computed here, so that two ways of computing
  dF/F are never side by side in one movie. Those computed here average the volumes the odor pulse can
  reach (`extract.window`, `P`'s), not al_analysis' 2: a 5 s pulse of 1.7 s volumes reaches 4. al_analysis' files are looked for next to the movie as
  listed: its movies are links into `suite2p/`, and following them first hid every one of those files
  until 2026-12-29.
- **The movie player's ROIs are told apart on the server** (`movies.roi_kind`), by the
  rules an upload names glomeruli by (`config/glomeruli.txt`, several joined by `/`, a
  `_t<n>` suffix removed: Sam's mark of a name not certain, kept apart as tentative),
  and by the dataset's own ROIs' names, so the player's *glomeruli only* hides just what
  an upload would not take as a glomerulus. Zooming out stops where the movie fits the
  window, and dragging where its edges meet the window's: nothing but the movie is
  ever shown around it, but across (or down) the fitted movie, where it is narrower.
- **A recording redone supersedes the one it is named for**: a fly's `<recording>_redo`
  folder (in its raw or motion-corrected data) means `<recording>` was done again, and
  `<recording>`'s movies are left out of both (`movies.drop_redone`), rather than shown as
  a recording never motion corrected (hong2p's `paired_thor_dirs` skips it the same way,
  so al_analysis does not register it). Its folder may still be in the motion-corrected
  data (6 of the 20 on tensor, in 2026-11, as `raw.tif` and analysis outputs, none in a
  dataset). Checked then against the raw data, by their pixels: each of those holds that
  recording's own data, every `_redo`'s motion-corrected movies its redo's, and no
  `mocorr_concat.tif` has a recording redone in it, so names were never swapped or the
  suffix dropped.
- **Figure export** embeds the cells as an image drawn without smoothing, so they stay
  crisp at any zoom, while text and lines stay vector in SVG and PDF.
- **Labels with LaTeX math** (a dataset's response calculation, its colorbar's label:
  `static/latex.js`) are written as matplotlib's are (`$\Delta F/F$`), as the lab's
  analysis code writes them. Their math is typeset by MathJax 3.2.2
  (`static/vendor/mathjax/tex-svg-full.js`, Apache 2.0: every TeX extension and the SVG
  font in one file, so nothing more is fetched; 2 MB, loaded only once a label has
  math), as SVG, which is read into paths, rectangles, clips (MathJax's nested `<svg>`,
  which crop stretched glyphs) and the odd character its fonts lack: the page's SVG of a
  label is made again from those (a label is entered by anyone, and MathJax's own output
  may carry links, classes and styles), and so is a figure's, in SVG, PDF (quadratic
  curves as cubic ones, the clips by `W n`) or PNG (`Path2D`). Its `require`, `autoload`,
  `html` and `action` extensions are left out, and errors are thrown rather than drawn,
  to be shown under the field, which cannot be saved with one. The server keeps the label
  as written: only the browser can typeset it.
- **Downloads** are built in `data/exports/` and deleted once sent. Across datasets,
  trials are matched on panel, odor components and repeat.
- **Merged downloads scale whole groups, by one factor each** (`app/merge.py`): fitted
  through zero by least squares on mean responses (over repeats; per glomerulus when
  every ROI is one, so the same glomeruli are compared, else over ROIs) to the stimuli a
  group shares with the target. One factor per group keeps each group's relative
  responses as they were, and a fit through zero keeps zero (no response) where it is.
  Concentrations of an odor stand for each other less than a tolerance apart (so that, by
  default, a panel's 10-fold steps stay apart), a dataset's exact one first, only for the
  fit: the matrices keep their own odors. The average target is the mean over groups of
  each response more than one of them has. By power, groups are made greedily in order
  of power, a dataset joining the first group it is close enough to every member of, so
  that no two in a group are further apart than allowed.
- **A merged download takes one calculation of the same recordings** (`merge.one_calculation`):
  of datasets that are the same recordings calculated otherwise (`Database.calculations`),
  the one of the calculation chosen (`plan`'s `calc`, the tab's menu of those of the
  coding unit), else their default (`Database.default_calculations`, as Browse lists
  them: the first uploaded unless another was chosen there, so that by default a merge
  is what it was before another calculation was uploaded). The others are left out, and said to be (in the tab
  and the download's README), as no recording should be in a merge twice, nor a group's
  factor be fitted to the same responses in two units. Groups can be made by response
  calculation too (`GROUP_BY`'s `calc`, matched as `same_response_calc`), so that
  datasets of other recordings in other units are not scaled by one factor either.
- **Reference datasets** are built in (`reference_data/`, read when asked for; those
  marked as examples only while there is no other, built in or added) or added in
  the Admin tab: a file anywhere on the server that the app only reads, into a copy in
  `data/references/<id>/` (its labels and identifiers as JSON, its numbers as float32,
  or of a matrix most of whose cells are 0, its other cells: `sparse.Sparse`, as
  `values.npz`), made again whenever the file's size or time changes; a failed read is kept too, so a
  broken file is not read on every listing. The fields its form starts from
  (`reference.describe_fields`) take a table for one value per line when its rows'
  labels repeat (at most `LONG_LABELS` of its lines distinct), not by how few fields have
  numbers (VCF's has five: quantity, max_ppm, mid_ppm and its chemicals' properties); and
  VCF's CSV, recognized as the Headspace calculator recognizes it (`_vcf_suggested`), starts
  from its own fields, as they cannot be guessed and wrong ones give plausible numbers:
  each product as one paper gives it a column (else papers are averaged), `mid_ppm` (else
  42% of quantities, ranges and 'trace', are missing), its chemicals of one odor summed. A file outside the folders the server may
  read is added to them as itself (Landlock takes a rule on a single file), not its
  folder, and read after the next restart, like any other change to them; deleting the
  dataset takes it off again unless another one needs it. Its chemicals are matched to
  the odor table when it is served, not when it is read, so that the names shown follow
  the Odors tab: by CID, else InChI, else InChI but for stereochemistry
  (`odormeta.stereo_compatible`: the same without stereo layers, and of the stereocenters
  and double bonds both specify, none different, compared by atom number, with `/m` and
  relative or racemic `/s` taken into account; of two such odors, neither), else CAS,
  MetaCyc or LOTUS ID, name or abbreviation, never otherwise against a CID or InChI given
  (a name alone can name another isomer). The stereo step is for chemicals named by a
  source that may not tell stereoisomers apart, or an Odors table entry that does not
  (VCF's dl-menthone and isomenthone, of a bottle sold as menthone of mixed isomers); it
  is warned of (`reference.stereo_warning`, with how much of the data it brings in,
  from each item's count of cells not 0 or missing kept in its import, ``nonzero``,
  record version 3), and the Compare tab makes the items of one odor one by the
  dataset's ``merge`` field (mean by default; VCF's amounts summed). Summing counts twice
  where a source gives a total of every stereoisomer beside its parts (VCF's linalool
  beside (R)- and (S)-linalool in a few papers). An axis whose labels are odors as datasets write them (`reference.odor_axis`:
  `<abbreviation> @ <log10 conc>`, at least 3 and over half of its labels, e.g. ORN
  responses by glomeruli) is its chemicals unless the file gives identifiers or the Admin
  says otherwise (before the guess from labels, which would be no chemicals at all for
  such labels), matched as a dataset's odors are (`OdorIndex.match`: the abbreviation,
  then the name), as they are the same odors, written by the same people; each keeps its
  concentration to label it by. They are then checked as an upload's are
  (`main._odor_matches`, each label a trial of no panel: `odor_check` beside the
  dataset, and beside the Admin tab's check of a file), so the odor sheet's missing rows
  and its sync are offered by the same code in the browser (`odorSheetHelp`). A MetaCyc
  view's are matched as `metacyc.match_odors` matched them when it was made (its
  record's `matched`), each identified by its frame ID: matched again by
  label or CID, a second compound of one odor (its other stereoisomer, or the acid of
  the anion MetaCyc keeps) would be it too.
- **Downloads of a reference dataset or a model run** (`matrix_download.py`) are written by
  the server, as a dataset's are (a matrix may be MetaCyc's 43 million cells), but of what
  the browser shows: it sends the rows and columns drawn, as their indices in the matrix as
  read, in the order drawn (`MatrixViewer.shownKeys`, read off the model drawn, so whatever
  ordered it, dragging, sorting or clustering, needs no copy on the server), and whether it
  is transposed. Each item of a table of one value per line or a DataArray keeps its value
  of each field (`fields`, imports of record version 2), so that each is a level of its own
  (VCF's product and reference): its label alone joins them into one text.
- **MetaCyc** (`metacyc_build.py`, `metacyc.py`, `static/metacyc.js`) is a reference
  dataset of a kind of its own: a bundle (one SQLite file, read only and immutable, so no
  locks on NFS) built by a script from MetaCyc's SmartTables, not a matrix. Two views,
  each its own reference dataset (added once for each), made when it is imported (in
  about a second) and imported again whenever the odor table changes, as which compounds
  are its chemicals does (its fingerprint is kept with the import, as the file's size and
  time are):
  - *Compounds by pathways*: every compound in a pathway, the odor table's chemicals
    first (of MetaCyc 27.1, classes as fallback: 12,121 by 3,514, 43 million cells, of
    which 87 thousand, 0.2%, are not 0). It is kept and sent as its cells other than 0
    (`sparse.Sparse`; `values.npz`, 1 MB, not 170 MB; `values_sparse` in the payload),
    and made whole only in the browser (170 MB, in 60 ms; the viewer shows it as given,
    not copied, while nothing is removed or moved). The Reference data tab can show only
    the odor table's chemicals, and the pathways they are in (`refSubset`), as the view
    was made before; the Compare tab compares its odors only along those pathways, as
    pathways none of them is in would add agreement of 0s to every correlation.
  - *Pathway LCA distance*: pairwise (`pairwise: "distance"`: its columns its rows,
    served `square`) between the odor table's chemicals alone (as its notes say): of every
    compound in the network (12,566 of 27.1) it would be 158 million cells (630 MB), nearly
    none missing (each reaches about 23 thousand of its 34 thousand nodes), from a
    breadth-first search of the whole network for each compound and, for each pair, a sum
    over every node. Made again, as the pathways view, whenever the odor table changes
    (`odors_fingerprint`). Compared by
    its own values negated (the nearer, the more alike), as a distance between two odors
    is not a vector to correlate.
  - *Looked into*: what is drawn and listed below the matrix is asked of the bundle when
    needed (`/api/reference/{id}/metacyc/...`).
  - *Its tables*: `BioCyc/raw` holds SmartTables of MetaCyc 27.1 (January–February 2024,
    as the thesis used, though it says 27.0), each exported twice, by frame IDs and by names, in the same row
    order: IDs come from the first and the names of what each cell lists from the second,
    by position. Reaction directions come from their equations' arrows (`->` and `<-`
    both run from the reactants to the products as listed by ID; `<-->` reversible).
    Not in them: the pathway class tree beyond each pathway's own classes (only part of
    it, folded, in `pathway_ontology.txt`), which compounds of a reaction are its main
    ones in a pathway, and in which direction a reversible one runs there. These are in
    MetaCyc's flat files (parsed, of 28.0, in `BioCyc/processed/flatfiles-28.0`), which a
    later bundle could be built from instead.
  - *The pathway LCA distance* (`metacyc.Network`): the smallest sum, over common
    ancestors other than the two, of the fewest edges down to each (breadth-first up from
    each chemical over its parents, then the minimum over nodes of the sums: n × nodes
    distances, n² sums). The thesis's Methods describe a network of compounds and pathways
    (and leaving out compounds in over 240 pathways), but the matrices of February 2024
    in `BioCyc/processed/networks/reaction_network/` (no code with them) are of compounds
    and reactions: through reactions, without the same 15 currency metabolites (by frame
    ID), and a compound with nothing above it taken as the class it is of (as 1-penten-3-one
    as "a long-chain ketone" there), this reproduces all 380 off-diagonal values of
    `lca_with_ontology` for its 20 odors. That is the default; through pathways (each
    pathway a parent of every compound of its reactions, a compound in a pathway only
    through a class one edge further) is an option, as is the cutoff.
  - *Odors to compounds*: MetaCyc keeps compounds as at pH 7.3 (acetate, not acetic
    acid) and often one stereoisomer, so after the MetaCyc ID the odor table gives (as
    the thesis matched them by hand), InChI, InChIKey and CID, the first block of the
    InChIKey (the skeleton) matches, choosing the compound in the most pathways, then a
    neutral one.
  - *A pathway drawn* (`layoutPathway`): its main compounds (all but common cofactors and
    compounds in more than 100 pathways, which are shown on hover) in layers, top to
    bottom, each reaction an arrow from each main reactant to each main product.
    Reversible reactions run away from where the pathway starts (its primary reactants,
    else what it consumes and does not make), as MetaCyc writes some backwards (MEP ⇄ DXP);
    cycles are broken by a depth-first search from there, layers are the longest path to
    each compound, ordered by the mean position of their neighbours (sweeps down and up),
    and wrap when wider than 1,100 px. No graph library: none is used elsewhere, and
    pathways are small (a superpathway's tens of reactions).
- **LOTUS** (`lotus_build.py`, `lotus.py`, `static/lotus.js`) is a bundle too, read as
  MetaCyc's is (`reference.bundle_kind`: by the kind its `about` says, as both are
  `.sqlite`), for the same reason: 220,823 structures by 36,800 organisms, of which only
  the odor table's chemicals can be compared with datasets. Its one view is made over
  them, then (as MetaCyc's compounds by pathways is over all its compounds, a box
  showing only the odor table's) its other chemicals of at most 250 Da by default
  (`others`: 200, 250, 300 or none): all 165k, merged but for R/S, are 1.2 GB by
  families as the grid the viewer makes of a matrix (5.7 by genera, 21.5 by species),
  though 99.9% of their cells are 0; odorants are small, and those of at most 250 Da are
  22k (104 MB by the 1,178 families they are in), as many cells as MetaCyc's. The view is
  kept sparse (`Sparse`), as MetaCyc's is. It is made by the settings in its `fields`;
  unlike MetaCyc's views, these are changed in place
  (`PATCH /api/admin/references/{id}`, `reference.update`, which a file's reference
  dataset uses too: its *Change settings…*, its fields chosen again, e.g. its value field), the import made again as for any change to `fields`.
  The settings and what the bundle was made from are said above the matrix
  (`lotus.describe`: each with whether the Admin tab changes it), as they were chosen
  for, not read off, the data.
  - *Which release*: `LOTUS/raw` holds two. The 2021 one (`NPOC2021`, the MongoDB dump of
    lotus.naturalproducts.net, from which `LOTUS/processed` was made) has 668k
    structure–organism pairs, LOTUS IDs, and every organism's lineage in each of 9
    taxonomy sources, but no CIDs; the frozen export of Wikidata of 2023-01-06
    (`230106_frozen`, 533k pairs with their papers) with the metadata of 2022-09-16 (Zenodo
    7534077: every structure's CID, names, and lineages in 13 sources, order included)
    has all 64 odors of the thesis template with a CID, where the 2021 one has 58. It is
    not a superset (247k pairs are only in 2021's), but is the one LOTUS curates; the
    bundle is made of it, with LOTUS IDs joined from the 2021 SDF by InChIKey (90% of
    structures), as the odor table links odors to lotus.naturalproducts.net by them.
  - *Stereochemistry*: LOTUS gives each record a structure as its source drew it, often
    an enantiomer the paper did not determine, or none: (−)-α-pinene is in 116 organisms
    as its exact structure, 1,152 as any α-pinene. By default an odor is every structure
    of its InChI without tetrahedral stereo (`/t`, `/m`, `/s` layers): enantiomers,
    diastereomers and unspecified stereocenters merged (so menthol with neomenthol), but
    not cis/trans isomers (`/b`), which are other odors (geraniol, nerol). Exact and
    skeleton (InChIKey's first block) are options, kept as keys of each structure.
  - *Taxonomy*: LOTUS gives an organism's lineage in each source that has it, and they
    differ (kingdoms by other names: Viridiplantae, Chloroplastida; families of two names;
    homonyms across kingdoms, 35 genera in GBIF alone, e.g. *Crambe*, a plant and a moth).
    One source is used first (GBIF's backbone, of 32,798 of the 36,800 organisms), then
    the others in turn where those before give the organism nothing at the level; kingdoms
    are kept as GBIF names them (`kingdom_of`), as are the eight families conserved under
    two names (`FAMILY_NAMES`: EUNIS has Compositae), and taxa are told apart by name and
    kingdom. Columns are ordered by lineage, kingdoms with the most organisms first.
  - *A cell* (`lotus.cell`, `/api/reference/{id}/lotus/cell`): the organisms of its taxon
    that its row's structures are reported in, each with its papers (titles as plain
    text: Crossref's markup, in 17k of them, dropped with the spaces it ran over kept).
- **Bundles imported in the Admin tab** (`bundle_import.py`, with `metacyc_import.py`
  and `lotus_import.py` for each kind; `static/imports.js`): MetaCyc's and LOTUS's are
  made on the server from what their scripts read, the raw folder (or an archive of it).
  Its files are found as the script finds them and checked as it checks them
  (`metacyc_build.problems`, `lotus_build.problems`: each required file there, with the
  columns it needs; then, building, MetaCyc's frame IDs where they should be and its
  compounds' pathways among its pathways), each problem saying what was expected. The
  browser lists them from the folder chosen and uploads only those, so a folder of
  anything else is refused before it is sent. Or the folder (or archive) is a path on
  tensor (`Importer.tensor_source`, `tensor.locate`: checked as data folders are, with
  their messages): the server lists the folder's files, picks those the script reads as
  it picks an upload's, and the tab shows them as it shows a folder chosen; importing,
  it copies them (gzipping as kept) or takes them out of the archive, in the background
  (a stage of the job, "copying": LOTUS's 1.1 GB SDF takes a while to gzip), then checks
  them as an upload's, and keeps the path in the import's record. They are kept, laid
  out as the script reads them (it can be run on them again), with the bundle, in
  `data/<kind>/<when>/` (backed up), and only what was built and added from: an upload
  refused or failing keeps nothing. The build is the script itself
  (`python -m app.<kind>_build`), in a process of its own, one import of each kind at
  a time, polled by the tab: LOTUS's takes 1.7 GB for a minute, which the server's
  process would keep after, and holds Python's GIL for most of it. That process is held
  to the server's folders as the server is (Landlock is inherited), so its temporary
  files (SQLite's, sorting to index) go in `data/tmp/`. The datasets are added as the
  Admin tab adds any (`reference.add`). The folder goes to `data/deleted/` with the last
  dataset of its bundle, as a deleted dataset's files do, so nothing uploaded is left
  unused and unlisted.
  - *MetaCyc's* files are found by name (the paths it reads them from are fixed): 89 MB
    of `BioCyc/raw`'s 283. Its version is told from them (`metacyc_build.identify`), as
    SmartTables do not say it and one typed by hand is easily wrong (the thesis says
    27.0 of tables that are 27.1's): MetaCyc's release notes say how many pathways (not
    counting super-pathways) and compounds each release has, and exports match them (27.0's
    of July 2023 exactly; 28.0's of May 2024 within 1 and 4), so the release is the one
    they match, else the last they have more than and fewer than the next (as metacyc.org
    had it between releases: January 2024's has 5 pathways more than 27.1's notes say).
    When the files were last changed (kept from the browser's, or the archive's) is said
    beside it, as a check, not a basis: a copy changes it. A version given that is another
    release's is refused; one that isn't a release's (or of tables whose release cannot be
    told) is taken as given. `RELEASES` needs each new release's counts added.
  - *LOTUS's* are found by their paths (sent as the files' names), with the script's
    globs (`lotus_build.FILES`, each gzipped or not), and kept at the part of the path a
    glob matched: the release's dates are in the folders' names (`metadata_2022-09-16/`),
    and the notes beside the files (`notes.txt`, where they came from) are kept with them,
    as the script reads them. They are kept gzipped, as the script reads them too: of a
    file there both as is and gzipped, the gzipped one is uploaded, and the browser gzips
    the others first (`CompressionStream`: the 1.1 GB SDF to 97 MB in 7 s), as the server
    does those it was sent as they are or takes out of archives. Of `LOTUS/raw`'s 7.3 GB,
    330 MB is sent. Each gzipped copy is a Blob made of its chunks, held in memory until
    the upload: one built from the stream (`Response.blob()`) Chrome keeps in files of its
    profile past a few MB (165 MB of a 170 MB one, tried), and on a computer short of disk
    room that fails part-way, saying only "Failed to fetch" (as an import from a laptop
    did, at 120 MB of the 1.1 GB SDF). A file chosen is a snapshot: once it changes (even
    its time alone) or its drive will not give it, Chrome refuses to read it, and one cut
    short while it is read is read only so far, with no error. So each file is checked
    before anything is sent (the first byte of those sent as they are, which would
    otherwise fail the upload as a server that cannot be reached; all of those gzipped
    first), and one that fails is named, with how much of it was read (`Unreadable`, in
    `static/imports.js`).

## Statistical testing

The Compare tab gives each correlation between two spaces' odor–odor similarities (the r
of "Between similarities") a p-value against no correlation, adjusted for testing every
two spaces shown at once. All of it is computed in the browser: the tests in
`app/static/pvalue-worker.js` (a worker, so the page stays responsive), the pairs two
spaces share and the adjustment in `similarity.js` (`sharedSimilarities`, `holm`).

### What each test does

Two spaces A and B (datasets, reference datasets, chemical structure) share n odors. For
each pair of them, i < j, x is A's similarity of i and j and y is B's; pairs either lacks
are left out. r is the Pearson or Spearman correlation of the xs and ys, over the
n(n − 1)/2 pairs (or fewer). Its p-value is two-sided, from 5000 resamplings or
permutations by default (set in the options). Each test's random numbers are seeded by
its two spaces (an FNV-1a hash of their keys, for mulberry32), so it gives the same p
whatever else is shown. A resample whose r cannot be computed (under 3 pairs, or a side
constant) is left out of the counts, and the CSV's `resamplings` says how many were used.

- **Permutation of the odors (a Mantel test; the default).** B's odor labels are
  shuffled (its rows and columns together, by a Fisher–Yates shuffle), so that
  x = A(i, j) is paired with y = B(π(i), π(j)), and r is recomputed. p = (the number of
  shuffles with |r_π| ≥ |r|, + 1) / (the number of shuffles + 1): the share of shuffles
  that look at least as related as the data do, at least 1 / (permutations + 1). The + 1
  counts the data's own arrangement, which keeps the test valid when the shuffles are
  random rather than all of them ([Phipson & Smyth 2010](https://doi.org/10.2202/1544-6115.1585)).
  This is [Mantel's test](https://en.wikipedia.org/wiki/Mantel_test), and the
  stimulus-label randomization test of
  [Nili et al. 2014](https://doi.org/10.1371/journal.pcbi.1003553).
- **Bootstrap of the pairs of odors.** The (x, y) pairs are resampled with replacement,
  as many as there are, and r recomputed (r*). p = 2 × (the fewer of r* ≤ 0 and r* ≥ 0,
  + 1) / (resamplings + 1), at most 1: the smallest α at which the (1 − α) percentile
  bootstrap interval of r leaves out 0, at least 2 / (resamplings + 1). It treats the
  pairs as independent of each other.
- **Bootstrap of the odors.** n odors are drawn with replacement and the pairs of those
  drawn taken (an odor drawn twice is not paired with itself, which would be the
  matrices' diagonal, but its pairs with others come twice), with r* and p as above. It
  resamples what was sampled, the odors (as Nili et al. 2014 resample stimuli), so pairs
  sharing an odor stay together.

### How each holds up

Each test was run on pairs of unrelated spaces, so every p < α is a false positive: a
valid test gives p < 0.05 for 5% of them and p < 0.2 for 20%. The tables below are the
output of `tests/simulate_pvalues.mjs` (`gjs -m tests/simulate_pvalues.mjs`, about ten
minutes; seeded, so it gives them again). Each space had n odors (15 or 30), each a
vector of 30 values (as across 30 glomeruli), standard normal values (Box–Muller, from
a seeded sfc32 generator); its similarities were the Pearson correlations of those; r
was the Spearman correlation of two spaces' similarities; each test had 1000
resamplings or permutations; each row is 500 pairs of spaces, so a share is within about
1% of the truth at 5%, 1.8% at 20% (one standard error). The odors of a space were:

- *alike*: every value independent;
- *saturated*: g·u + e, u a pattern of the space's (30 values), g each odor's gain,
  2 × standard normal, and e noise: most similarities near ±1;
- *broad responders*: as saturated, but g = exp(0.7 × standard normal), positive: some
  odors respond much more strongly than others to the same glomeruli, as broadly
  activating odors (or higher concentrations) do.

Unrelated spaces with p < 0.05, for 15 / 30 odors (5% is right):

| Odors            | bootstrap of odor pairs | bootstrap of odors | permutation (Mantel) |
|------------------|-------------------------|--------------------|----------------------|
| alike            | 5.4% / 5.4%             | 0.4% / 0.2%        | 5.4% / 5.8%          |
| saturated        | 4.2% / 5.8%             | 0.4% / 0.4%        | 3.8% / 5.6%          |
| broad responders | **36.2% / 50.8%**       | 5.6% / 6.8%        | 4.8% / 4.8%          |

and with p < 0.2 (20% is right):

| Odors            | bootstrap of odor pairs | bootstrap of odors | permutation (Mantel) |
|------------------|-------------------------|--------------------|----------------------|
| alike            | 19.2% / 22.2%           | 5.6% / 5.0%        | 20.4% / 21.6%        |
| saturated        | 11.6% / 10.6%           | 2.4% / 1.4%        | 22.0% / 23.6%        |
| broad responders | 57.0% / 67.8%           | 22.2% / 23.8%      | 19.4% / 20.6%        |

- **Permutation** is right in every case to within sampling error: its furthest miss,
  23.6% at 0.2 (saturated, 30 odors), is 2 standard errors out, as one of 12 rates may
  well be by chance.
- **The bootstrap of odor pairs** is right for alike odors, where two pairs sharing an
  odor are about uncorrelated (for independent random vectors, a's similarity to b and
  its similarity to c are). For broad responders it is badly wrong: p < 0.05 for a third
  to half of unrelated spaces. There, each odor's gain raises or lowers all its
  similarities together (a row effect), in each space. Two unrelated spaces' row effects
  agree or disagree by chance about as much as a correlation of n values does, but that
  agreement is spread over all n(n − 1)/2 pairs. Resampling the pairs as if they were
  independent sees only the much smaller spread of a correlation of n(n − 1)/2 values,
  so its p-values come out too small, more so with more odors (the pairs grow as n²,
  the odors carrying the effect only as n). For saturated odors it is about right at
  0.05 but not at 0.2 (11%): its p-values are not uniform when nothing is related.
- **The bootstrap of the odors** keeps the row effects, so it is about right for broad
  responders (5.6–6.8%). Otherwise it is far too conservative (0.2–0.4% at 0.05):
  its resamples spread wider than r really varies, as an odor drawn twice brings all its
  pairs twice and about a third of the odors are left out of each draw. It would rarely
  find a relation that is there.

### Why permutation is the default

- It answers the question asked, whether two spaces' similarities are related at all,
  with an exact test. If they are unrelated, shuffling B's odor labels changes nothing
  about how r is distributed, so the data's r is just one of the equally likely
  shuffled ones, however the pairs depend on each other. It needs no model of that
  dependence, which is exactly what both bootstraps get wrong.
- The bootstrap of odor pairs fails in the case most like real data: odors differ
  widely in how strongly they drive ORNs and PNs (some activate many glomeruli strongly,
  and concentration scales responses). It is still offered, as it was asked for first,
  with a warning in the p-values' heading.
- The bootstrap of the odors has little power to test against 0, far too conservative
  unless odors differ a lot in how strongly they respond. It suits other questions, such
  as a confidence interval for r or whether one space matches B better than another
  does, which is how Nili et al. 2014 use it.
- It costs no more than the bootstrap of the odors (every pair, each draw).

Its limits:

- With few odors there are few distinct shuffles (n!: 24 for 4 odors), so p cannot go
  much below 1 / n! however many permutations are run. No test can show much from a
  handful of odors.
- A small p says the spaces are related, not how strongly (r says that). A large p from
  few odors is not evidence that they are unrelated.
- No relation is taken to mean all shared odors are interchangeable. Shuffling ignores
  any structure among them, such as one chemical at several concentrations (each counts
  once here, at the concentration chosen).
- The simulations cover only Spearman correlations, Pearson similarities within
  spaces, normal data of 30 dimensions and three kinds of odors. They do not include
  missing values or the ties of binary reference data.

### Correcting for testing every two spaces

k spaces shown give m = k(k − 1)/2 tests: each two spaces once, as the matrix is
symmetric. Their p-values are adjusted by Holm's method
([Holm 1979](https://www.jstor.org/stable/4615733);
[Wikipedia](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method)). Sorted
ascending, p(1) ≤ … ≤ p(m), the i-th becomes min(1, (m − i + 1) × p(i)), raised to at
least the one before it so the order is kept. This keeps the family-wise error rate, the
chance of any false positive among the m tests, at α whatever the dependence between
them. These tests do depend on each other: A–B and A–C share A, and all share odors.
Holm's method rejects everything Bonferroni's correction does, and possibly more.

The alternatives were not chosen:

- Hochberg's and Hommel's methods, and Benjamini–Hochberg's false discovery rate, have
  more power but need the tests to depend on each other in a particular positive way
  (PRDS), which is not known here.
- Benjamini–Yekutieli allows any dependence, but controls only the false discovery
  rate, a looser guarantee, at a similar cost in power for few tests.

With a handful of spaces (a few to tens of tests), each relation claimed should hold on
its own, which is what a family-wise error rate gives. The correction cannot rescue a
test whose own p-values are too small, as the pair bootstrap's can be: it adjusts for
many tests, not for an invalid one.

### A first simulation, discarded

The first run of these simulations drew its normal values from a hand-written linear
congruential generator, seed = (seed × 1103515245 + 12345) mod 2³¹, in JavaScript
numbers. The product exceeds 2⁵³, so its low bits were lost and it fell into a cycle of
10,466 values (after 4,871 draws from seed 11). Each run needed over half a million
values (2 per normal one), so every space was cut from the same 10,466, overlapping and
shifted, and spaces meant to be unrelated often shared odors' values. For alike odors,
from 300 pairs of spaces each, it gave these rates of p < 0.05:

| Test                    | 15 odors | 30 odors |
|-------------------------|----------|----------|
| bootstrap of odor pairs | 4.3%     | 8.0%     |
| bootstrap of odors      | 0%       | 0%       |

Permutation, run later with the same generator (after other draws, but into the same
cycle), gave exactly the same rates as the bootstrap of odor pairs. An exact test should
not reach 8.0% on unrelated spaces, and that gave the flaw away. These figures were
reported, and briefly committed (in `0a65d85`: "somewhat liberal", 4–8%), before the
generator was replaced: with `Math.random`, whose figures were the same within sampling
error, then in `tests/simulate_pvalues.mjs` with a seeded sfc32, which gave the tables
above.

## Headspace calculator

The Headspace calculator tab gives how much of each odor of a mixture is in the air above
it: odors of the odor table diluted together in one vial (each a log10 v/v concentration,
as in the data), at equilibrium at 25 °C, in paraffin oil or water. The physics is in
`headspace.py`; the properties it needs of each odor are looked up through chemutils
(`chemprops.py`) the first time a calculation needs them, and kept in the `pubchem` table
with the odor's CID, so that a calculation needing nothing new does not start chemutils.
(Constants in oil are computed by chemutils, not looked up: with `thermo` and `ugropy`,
offline, a second or so each, the first time.)

- **Paraffin oil, by Henry's law** (the default): p = c / H_cp, with c from the odor's
  volume, density and molar mass, and H_cp = c_oil / (γ∞·p_sat), as chemutils estimates it
  for n-hexadecane (`inchi2k_henry_pfo`, with K_oil/air = c_solv·R·T / (γ∞·p_sat), and
  n-hexadecane's own c_solv, 3401.8 mol/m³), but of the oil (`headspace._law`): c_oil is
  its moles in a volume, from its density and molar mass, and γ∞ the activity coefficient
  of the odor when dilute by the same modified UNIFAC (from its functional groups,
  `unifac_groups`, kept with chemutils' constant), in the n-alkane of about the oil's
  molar mass (`headspace._gamma_inf`, with `thermo`, a millisecond or so; C32 at 450
  g/mol), and p_sat the one chemutils used, from `thermo`'s fits to measurements where it
  has them (else PubChem's, else estimates). A test checks that of n-hexadecane's own
  molar mass and density (226.45 g/mol, 0.7703 g/mL) it is chemutils' constant.
  γ∞ cannot stay n-hexadecane's when the molar mass changes: a larger solvent lowers both
  c_oil and γ∞, which mostly cancel, as K_oil/air is by volume. From C16 to C32, by
  UNIFAC, c_oil halves, but H_cp falls only to 0.64-0.79× of what it was (at one density).
  Halving H_cp would overestimate the headspace by 1.3-1.6×. That is Raoult's law below
  times γ∞: e.g. ethyl acetate's is 2.0 (at -3, 138 Pa, 1360 ppm) and ethanol's 20. No measured solubility in oil or alkanes is used
  (chemutils can take one, but none is at hand), so each constant is an estimate, its
  vapor pressure measured or not (both said in the table). Like Henry's law in water, it holds for
  dilute solutions: alcohols and acids associate as they get more concentrated, which
  lowers their headspace again (chemutils' note on them says so), and p is at most p_sat.
  With no constant estimated (no UNIFAC groups or parameters for it), Raoult's law.
- **Paraffin oil, by Raoult's law only** (if chosen): an ideal solution, p = x·p_sat. The
  moles of each odor are from its volume, density and molar mass; those of the oil from
  its density and molar mass. E.g. ethyl acetate at -3 (0.900 g/mL, 12.4 kPa): x = 0.0054,
  67 Pa, 660 ppm. An ideal solution takes molecules of about one size, which a viscous
  oil's and an odor's are not: x rises in proportion to the oil's molar mass, without the
  fall in γ∞ below 1 that comes with it (limonene's 1.05 in n-hexadecane, 0.78 at C32), so
  it overestimates more the larger the molar mass, and is above Henry's law for odors
  with γ∞ below 1.
- **Paraffin oil's density and molar mass**: given with the mixture (`oil_density`,
  `oil_molar_mass`; `headspace.SOLVENTS` where blank), for the mixture, the serial
  dilutions and the oil to match VCF's foods. By default 0.85 g/mL, within what is sold as
  viscous paraffin oil (e.g. Sigma's 18512: 0.827-0.890 g/mL and 110-230 mPa·s at 20 °C, as
  Ph. Eur. has liquid paraffin), and 450 g/mol: such an oil is a mixture, and its suppliers
  do not give an average. JECFA's classes of mineral oil have averages of 300-400 g/mol at
  3-7 mm²/s at 100 °C, 400-480 at 7-8.5, 480-500 at 8.5-11 and over 500 above; 110-230
  mPa·s at 20 °C is roughly 7-11 mm²/s at 100 °C (by typical white oils' viscosity
  indices: not measured), so 400-500 g/mol, and 450 its middle. Between those ends, the
  headspace changes by about ±5% by Henry's law and ±11% by Raoult's law.
- **Water**: Henry's law, p = c / H_cp, with c from the odor's volume, density and molar
  mass, and H_cp (mol/m³/Pa) from henrys-law.org (Sander's compilation), else NIST, both
  at 25 °C. It holds for dilute solutions only, so p is at most the odor's vapor
  pressure. With no constant found, Raoult's law for an ideal solution in water, which is
  too low for most odors (esters' activity coefficients in water are from tens to thousands).
- **Vapor pressure**: PubChem's (the mean of its measured values at or near 25 °C, else
  of those with no temperature given, else of the estimates it lists), else estimated
  from the structure by SIMPOL.1 (`chemutils.inchi2est_vapor_pressure`, often within 3×,
  but several times too low for furans, tertiary alcohols and some phenols); in oil by
  Henry's law, the one its constant was estimated with. Each is labelled measured or an estimate as chemutils
  says (`pubchem.<property>_measured`): SIMPOL.1's always are estimates; PubChem's are
  measured unless it lists only estimates (those looked up with chemutils before
  fda8e3b are not labelled until looked up again in the Admin tab).
- **Density**: PubChem's (most of its values relative to water, taken as g/mL), or
  ChemSpider's, given a key; else 1 g/mL, for most odors between 0.8 and 1.1 g/mL, so
  off by at most ~20%.
- **Units**: from the partial pressure at 1 atm and 25 °C: ppm and ppb of the air by
  volume (p / 101325 Pa), log10 of that v/v, mol/L and molecules/cm³ by the ideal gas
  law, and µg/L (mg/m³) with the molar mass. These are computed in the browser, so that
  changing them asks the server nothing.
- **How each was calculated**: `calculate` also gives the steps to each partial pressure
  (each odor's v/v, density as used, moles, and its pressure by Henry's law before it is
  at most p_sat; the solvent's moles, and all of them), which the browser shows by each
  headspace, with the values used, to the value shown: what was computed, not computed
  again (the browser itself computes only the units, c = n·10⁶, c_oil, and the sums it
  shows). What each symbol is, and its value, is said where it is first used.
- **Kept in the browser**: each calculation since the page was opened, by its mixture,
  solvent, model and oil, so that going back to one shows it at once (and asks nothing).
- **Panels**: a mixture can start from a panel of the datasets: the odors presented in it
  (over every dataset with it, matched to the odor table as in Browse) that are in the
  odor table with a CID, but solvents (`headspace.SOLVENT_NAMES`), each at the highest
  concentration presented, with what was left out said. E.g. kiwi: EtOH -2, IAol -3.6,
  IaA -3.7, ea -4.2 and eb -3.5 (not pfo, nor the mixture kmix), as in its YAML.

What is left out: UNIFAC is within about 2× of measured oil/air partitioning for simple
functional groups, less sure for acids (which dimerize); how it changes with the oil's
size has not been checked against measurements here, and it takes the oil as an n-alkane,
with no rings or branches (squalane, C30 and branched, gives about what a straight C30
does); Raoult's law only leaves out that polar odors are less soluble in oil than an ideal
solution, so it is too low for them, and the size of the oil's molecules, so it is too
high for odors with little else to tell them from oil. Neither models air flowing over the vial (which depletes the headspace) or
diluting it before it reaches the fly.

### Serial dilutions

Below the mixture, how to make each of its odors at its concentration from the neat
chemical (`dilution.py`, in the server, so that it is tested; `POST
/api/headspace/dilutions` as typed), in the mixture's solvent, each in vials of its own:
into each vial the same amount of solvent (2 mL by default; paraffin oil weighed, as it
is viscous, by the density given with the mixture; water measured by volume, with no
density), then the neat chemical (into the first) or some of the vial before. Volumes are taken as additive, so v µL into V µL of
solvent dilutes by v / (v + V), not v / V: 2 µL of the neat chemical into 2 mL is -3.0004.

- **The neat chemical's volume** changes from odor to odor, within its limits (2 to 200
  µL by default, so from -3.0 to -1.04 in 2 mL): an odor within them needs no dilution;
  one above them cannot be made in one vial's solvent (what it would need is said).
- **The dilutions' volume** is the same for every dilution of every odor where it can be,
  so that their pipette can be left on one setting (as diluting viscous paraffin oil is
  most of the work). Of round volumes (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8 × 10^k µL),
  and those that just make an odor's concentration with the most or least of its neat
  chemical (for neat chemicals' limits too narrow for round volumes), it is chosen: so
  that as many odors as can be are made within the neat chemical's limits; within the
  dilutions' limits (by default from 100 µL, or a vial's solvent if less, to a vial's
  solvent), unless none within them does as well; the same for as many odors as can be
  (each volume so in turn, of those left: a volume of their own only where no one volume
  makes them all); with the fewest dilutions; with the least volume pipetted (of the neat
  chemicals and the dilutions) as large as can be, as pipettes are least precise at
  their least, then the next least, and so on; then round (so only between volumes as
  good by all else, e.g. a dilutions' least typed as 23.7 µL is kept over 25). With d =
  log10((v + V) / v) the decades a dilution takes, an odor at c needs the fewest n with
  c + n·d at least the neat chemical's least; any d no more than the neat chemical's
  range (1.96 decades by default, any v of at least 22 µL in 2 mL) makes every odor, but
  a larger d (a smaller v) can take fewer dilutions: e.g. -4.2 and -6 take one and three
  of 100 µL, one and two of 20 µL, or one each of 2 µL. The least by default, 100 µL, is
  so that viscous paraffin oil is not pipetted in volumes too small to pipette well; as
  smaller dilutions need more of each neat chemical (for as many dilutions), the volume
  chosen is mostly that least.
- **Volumes** are rounded to 3 significant digits, as pipettes are set, and the
  concentrations of the vials shown are from them as rounded.

What is left out: the volume taken out of each vial before the last (it does not change
the next's concentration), and mixing the odors in one vial (each is made on its own).

### Foods' volatiles (VCF)

Below the mixture, a search of VCF's foods (`vcf.py`): of a reference dataset of one value
per line whose file also has `k_henry` and `vapor_pressure` columns (`vcf.sources`), as
the VCF CSVs made with chemutils do. The file is read again as its lines (kept in memory
while it is unchanged), its chemicals and products being the reference dataset's rows
and columns (by the fields chosen for it), and its values taken as mg/kg.

- **Search**: what is typed, in a product's name, category or group (but for case).
- **One quantity per chemical**: each reference's lines on a product averaged (as in the
  reference dataset's matrix: e.g. two cultivars), then reduced across the product's
  references, then across products (median by default; mean, geometric mean, max or
  min), each over those that quantify it: a paper that does not list a chemical may not
  have looked for it, so absence is not taken as 0. Its chemicals that are one odor of the
  odor table (`vcf.match_odors`, as its reference dataset's are matched: CID, InChI, the
  same but for stereochemistry, ...) are one, as in the Compare tab: in each sample, their
  quantities merged by the dataset's ``merge`` field (`vcf._MERGE`, as
  `reference.MERGES`), before the reductions; its constants and vapor pressure of the one
  that is the odor's own CID or InChI, else with the most lines (stereoisomers' differ
  little, enantiomers' not at all).
- **Ambiguity** (`search`'s ``ambiguity``, said as the Reference data tab says it,
  `reference.unresolved`): what may be miscounted, unresolved, first: an odor's chemicals
  given in one sample that `reference.may_overlap` (the same, or one leaving unspecified
  what the other gives, so maybe its total: summed, twice; or not, as VCF's isomenthone,
  whose InChI has no stereo layers, beside dl-menthone), a chemical with no CID or InChI
  that may be an odor by its name (`OdorIndex.maybe`: names but for locants and
  stereo descriptors, so `pentanol (unkn.str.)` may be 1-pentanol), one that could be
  several odors; then the odors only as the same but for stereochemistry.
- **Headspace over the samples** (`headspace.sample`, `vcf.add_headspace`): each taken as
  water (0.997 g/mL), each chemical on its own (dilute): c = ppm · ρ_water / M,
  p = c / H_cp, at most its vapor pressure; else Raoult's law with its vapor pressure,
  too low for most volatiles; else none. M is from the InChI's formula
  (`vcf.molar_mass`), so nothing is looked up for it. Sugars, salts and fat in a real
  sample change these (fat holds hydrophobic volatiles back); nothing models that.
- **Constants and vapor pressures** (`vcf.USED`): looked up again through chemutils
  (`inchi2k_henry`: henrys-law.org, else NIST, whose mol/kg/bar are taken per kg of
  water; `inchi2vapor_pressure`: PubChem's at or near 25 °C), as the file's are from an
  older chemutils (its vapor pressures from values at any temperature: isoamyl alcohol's
  1.7 kPa, now 0.32), and henrys-law.org has several values for most chemicals. What
  chemutils finds is used, else the file's, else estimates (`inchi2est_k_henry`:
  solubility in water over vapor pressure, VP/AS, only reasonable for chemicals not very
  soluble; `inchi2est_vapor_pressure`: SIMPOL.1), asked for only once neither the file
  nor the lookup has one. A difference of more than `vcf.MISMATCH` (10%; about two in
  three of banana's) is shown with both values and a warning. They are kept in the
  `vcf_properties` table, by CID and property, apart from the odor table's `pubchem`
  (so that the Admin tab's counts and looking up again are of the odor table's alone),
  and looked up in a thread of the server's (`main._vcf_look_up`, 10 CIDs at a time) by
  priority (`main.VCF_PRIORITY`): of chemicals the file has neither of, then no
  constant of, then what paraffin oil needs, then checking the file's. Each search asks
  for what its chemicals lack (those that could not be looked up in the last hour
  aside), and the browser asks again every 3 s while any is being looked up.
- **Paraffin oil for the same headspace** (`headspace.invert`): `calculate` backwards, of
  every chemical with a headspace, together. By Henry's law each v/v is from its own
  headspace, f = p·H·M/(10⁶·ρ); by Raoult's law from x = p/p_sat, with the moles of the
  whole solution N = (n_oil·(1 − F_H) + n_H) / (1 − Σ x·(1 − n_oil/n_pure)) (F_H and n_H
  the volume and moles of those by Henry's law, n_pure the moles in a mL of each, pure),
  so that `calculate` of the result gives the headspace back exactly (tested). A
  headspace of at least the vapor pressure cannot be reached. What it needs of each
  (density, vapor pressure, constant in oil) is looked up through chemutils as above,
  kept in `vcf_properties`. At most 500 chemicals with a headspace per search, so that
  a search of `a` does not look up thousands for oil.
- **Sorting**: the tables are in the order chosen (quantity, headspace or name; the
  matching lines by their chemicals', then by value), but *Make them the mixture* takes
  those with the most headspace first.
- **Make them the mixture**: those whose v/v was computed that are odors of the odor table
  (matched as reference datasets' chemicals are, by CID, else InChI, ...), at most 50,
  most headspace first, become the mixture above in paraffin oil, by the same model, to
  check or change (their headspace is then calculated as the mixture's).

## Signals extracted as al_analysis does

*Extract signals* (the AL segmentation tab; `app/extract.py`) computes, for a fly's ROIs,
what al_analysis' `ij_traces` and `compute_trial_stats` compute, with hong2p's
`ijroi_masks`, `extract_traces_bool_masks` and `rois2best_planes_only`: each ROI's trace
in each recording, and its response in each trial.

- **The same numbers, not nearly the same.** Signals extracted here are to be put beside
  those al_analysis made, so every step is its step: the same recordings' movies
  (`mocorr.tif`, else `flipped.tif`, else `raw.tif`), ROIs left out (`AL`, names ending in
  `+`), masks, means (of the movie's own number type, over a mask's pixels in the same
  order, so the same to the last bit), baseline (the mean over all of a trial's time
  points before the odor: `n_volumes_for_baseline = None`), statistic
  (`sign_preserving_maxabs` over `n_volumes_for_response = 2` time points, with the
  response window set to 2: by default it is as long as the odor pulse, below) and best plane
  (the greatest of each plane's largest response over the recording's trials; the first,
  of planes alike). Checked against al_analysis' own `full_traces`, `best_plane_traces` and
  `ij_trial_df_cache` of 9 recordings of 4 of Tom's flies (2023-05-08/1, 2023-11-21/2 and
  /3, 2024-01-05/1): every trace of every plane, the planes chosen and every response
  identical, bit for bit, as are their row and column labels, but for two odors'
  abbreviations (below).
- **Masks are hong2p's, flaws and all.** hong2p asks matplotlib's `Path.contains_points`
  whether the point (x, y) is in an ROI's polygon, for whole x and y, with the image's rows
  as matplotlib's x. `extract.inside` is that rule in numpy (its crossings test, edge by
  edge, the same inequalities: checked against matplotlib on 3,000 random polygons, and on
  every ROI of a fly), as matplotlib is not in the site's image, and making a mask over a
  polygon's bounding box alone is faster than asking it of every pixel of the plane. That
  the rows are x matters: which side of an outline a point exactly on it falls is decided
  by the direction of the ray cast, and ImageJ's quarter-pixel points put many pixels
  exactly on outlines. Read the other way (rows as y), 65 of a fly's 100 masks differed.
- **One signal of an ROI's planes, four ways.** al_analysis' (`best_plane`) is the default,
  so that what is extracted here is what it would have made. `best_plane_fly` chooses
  the plane once for the fly (the greatest of each plane's largest response in any
  recording), so that a glomerulus is the same pixels in every panel. `all_planes` is the
  mean of all its voxels (each plane's mean, by its pixels). `weighted` answers "a weighted
  average, how?": each plane's trace is divided by its mean over the recording, so that a
  brighter plane does not count more for being brighter, and the planes are averaged with
  weights 1 / σ², σ² the variance of that plane's dF/F over the time points before each
  odor (about each trial's own F0, pooled over the recording's trials). That is the
  average of least variance of independent estimates of one quantity, so the best there
  is if the planes hold the same dF/F and differ only in noise; where a plane's signal is
  weaker (the edge of a glomerulus) it is still counted by its noise alone. Weighting by
  the response itself (a matched filter) would count such planes less, but chooses by the
  responses it then reports, the fault of the best plane (below), so it is not offered.
  Not by the planes' pixels alone either: that is `all_planes`.
- **The response window covers the odor pulse, by default.** al_analysis takes a response
  from a hardcoded two volumes from the odor's onset, which is right for one pulse length
  and volume rate at a time: at 0.67 volumes/s a 3 s pulse reaches a third volume in four
  of ten trials, and a 5 s pulse (Sam's ramps, at 0.57) a fourth. Here the window is, in each
  recording, as many volumes as its pulse can reach: floor(pulse / volume + 1/2) + 1
  (`extract.window_volumes`), since the first odor volume is the first whose middle is
  after the valve opens (hong2p's `assign_frames_to_odor_presentations`), so the pulse
  begins at most half a volume before that middle. The pulse's length is `settings:
  timing: pulse_us` of the stimulus YAML the recording's notes name (found as hong2p
  finds it, in `stimulus_data_files/` above the raw recording, or in a folder of odor
  YAMLs a user set in Settings; a generator's own configuration, with `pulse_s`, is read
  too); a volume's is its planes and flyback frames over its frame rate, by its
  `Experiment.xml`. So it needs the fly's raw data folder: a prediction's, the site's
  for its own flies, `raw_data/` beside `analysis_intermediates/` for a folder entered by
  hand, or one entered with it. Never fewer than al_analysis' two, and two where either
  length is not found, saying why (the box says how many volumes it will be in each
  recording before anything is asked for, with the working on hover; the log, README and
  `provenance.json` of an extraction say it again). A number can be set instead, for
  every recording: 2 gives al_analysis' numbers. The best plane is chosen by responses
  over the same window, as al_analysis would with its setting changed.
  *One window per recording, from the nominal lengths, not each trial's own from
  ThorSync.* Looked at in the ThorSync data of twelve recordings of 2021 to 2026 (Tom's,
  Sam's, one of Remy's; `notes/trace_extraction_odor_frames.py`): the valve's line
  (`olfDispPin`, analog, 0 to 4.9 V) gives each pulse to 0.03 ms whether thresholded at
  hong2p's 4.5 V or at the middle of its two levels, hong2p's assignment of frames
  reproduces al_analysis' trial files exactly, and the pulse reaches the nominal count of
  volumes in some trials and one fewer in the rest (by when in a volume the valve
  opened), never more. A window of each trial's own count would make the statistic, the
  largest of the window, of more volumes in some trials than others of the same odor, and
  needs 1 to 2 GB of ThorSync data read per recording (9 to 142 s each); the most any
  trial reaches, for all, is the same from two small files.
- **Run by the fit worker, in a thread of its own** (`fit_worker.extract_loop`), like
  predictions: the web server is one process, and reading a fly's movies (1.5 GB for a
  fly of five recordings: 23 s the first time, from tensor, 2 to 3 s once the server has
  them in memory) is not for a request to wait on, nor is it worth a third container. It
  needs no GPU, so it runs whatever fits and predictions are doing. Its time is estimated
  from the seconds the last ten took per byte of their flies' movies, and from how far it
  has read once it has begun.
- **Names are al_analysis'.** A recording's panel is as its `get_panel` names it (from the
  folder's name: `glomeruli_diagnostics` for one with `diag` in it, `megamat`, ...), else
  the name less a number at its end. An odor is abbreviated as hong2p abbreviates its name,
  else by its own abbreviation in the recording's trials (from the odor's YAML): for two
  odors of nine recordings these differ from the tables al_analysis left (`1-prop` for its
  `1-3ol`, `PAA` for `paa`), whose abbreviations come from a cache of every YAML it has
  loaded on its computer; they are the ones it changes those to later
  (`convert_my_abbrevs_to_remy`). `responses_glomeruli.csv` is laid out as an upload, of
  the ROIs an upload accepts, so that it can be dropped on the Upload tab.
- **Not kept in backups**: an extraction is made again from the movies and the ROIs. The
  ROIs edited by hand are (`backup.ALSO_KEPT`), as nothing makes those again.

### Where it deviates from al_analysis

The numbers of the default way are al_analysis'; what is around them is not all its own.
`notes/trace_extraction_notes.md` (al_analysis' `BUGS.md`) has each of these at more
length.

- **Labels.** Odor abbreviations are hong2p's hardcoded ones, else the recording's trials'
  own, without the cache of its computer's YAMLs that al_analysis also has (above). A
  recording's panel, where `get_panel` knows none, is its folder's name less a number at
  its end, not None. `is_pair` is always False (al_analysis: `is_pairgrid`).
- **Recordings.** A `<name>_redo` folder is in place of `<name>`, whole, as in the site's
  lists of movies. al_analysis processes both and later blanks, odor by odor, all but the
  last recording of each of a panel's odors (`drop_redone_odors`), whatever the folders
  are called: so a redo of some odors only loses the first recording's others here, and
  odors given again in a folder not named so are both kept here, as further repeats. Every
  folder with a movie and its trials is taken, of one plane too: al_analysis' own choices
  of what to analyze (flies, dates, recordings with no stimulus YAML or whose frames could
  not be assigned) are not applied.
- **ROIs.** A recording's `RoiSet.zip`, else the fly's folder's, which al_analysis does
  not read (it links each recording's to its first diagnostic recording's). Rectangles,
  ovals and composite ROIs are read, which al_analysis' reader refuses; an ROI on no plane
  is left out, where it tries the ROI's name for one.
- **It stops at al_analysis' per-recording table** (`ij_trial_df`). ROIs are not merged
  across recordings, uncertain ROIs are not dropped where there is a certain one,
  concentrations that are not a panel's final ones are not blanked, and no means are
  taken. `responses_glomeruli.csv` is of the ROIs an upload accepts, not al_analysis'
  certain ones, and the fly's `responses.csv` (every recording's trials, repeats counted
  through a panel's recordings) is a table al_analysis does not make.
- **The response window** is by default as many volumes as the recording's odor pulse
  can reach (above), not al_analysis' hardcoded two: the same where a pulse reaches two
  (3 s pulses at 0.33 to 0.44 volumes/s, as in Tom's flies since late 2023 and Sam's of 2024),
  longer where it reaches more (three at 0.67
  volumes/s: in the 2023-05-08 fly, 9 to 21% of a recording's responses then differ from
  al_analysis', 2 to 9% of those over 0.3, r = 0.97 to 0.99 between the two; one ROI's
  best plane changes in one recording). Set to 2, the numbers are al_analysis'.
- **Its other settings are al_analysis' current defaults, fixed**: not `-R`'s mean,
  z-scored traces, or another baseline. Only ImageJ's ROIs, not suite2p's.
- **The three other ways to make one signal of an ROI's planes** are not al_analysis' at
  all (and the weighted one's traces are of relative F).
- **Not checked**: recordings with 8 or more time points before the odor, where numpy and
  pandas may not add F0 in the same order (a last digit); movies that are not 16-bit
  integers, checked against al_analysis' steps written out, not its own outputs; and
  recordings acquired in several blocks, imaging stopped between them. Nothing here
  assumes one continuous acquisition (each trial's frames are as al_analysis' trial file
  gives them, and no time point outside a trial is used), but every recording checked was
  one: all of Tom's are, and two of Sam's looked at.

### What is questionable in the calculation

Looked for in the code, then measured on three of Tom's flies (2023-05-08/1, 2023-11-21/2,
2024-01-05/1: 17 recordings, 97 to 117 outlines each), with `extract.py`'s own functions.
None of it is corrected in what is extracted (the numbers are al_analysis'), but two of
the ways to combine planes avoid the second.

1. **Masks are not the pixels ImageJ shows in an outline.** ImageJ takes a pixel whose
   centre (x + 0.5, y + 0.5) is inside; hong2p takes it if its corner (x, y) is, so every
   mask is that of the outline moved half a pixel right and down, and pixels whose corner
   is exactly on the outline go in or out by the direction the outline was drawn in. A
   square drawn over 3 × 3 pixels is 2 × 3 pixels of them and of the next column; a
   diamond is 14 pixels drawn one way round and 24 the other (`tests/test_extract.py`).
   On the flies, 9% of an outline's pixels (median; up to 32%) are in one of hong2p's and
   ImageJ's masks and not the other, and 64 to 67% of outlines would give another mask
   drawn the other way round (by 1 to 2 pixels). It matters little to the responses:
   those with ImageJ's masks correlate with al_analysis' at r ≥ 0.997 in every recording,
   and responses over 0.2 differ by 1.0 to 1.4% (median), 5 to 7.5% at the 95th
   percentile, though the worst by twice their size. al-diag-seg makes its training masks
   from the same outlines with scikit-image's rule, which need not treat points on an
   outline as either does.
2. **The best plane is chosen in each recording, so a glomerulus changes plane between a
   fly's recordings.** Of the ROIs drawn on several planes (about half: 27 to 34 a fly),
   74 to 85% were read on different planes in different recordings of the same fly (up to
   4 planes). Their responses on a recording's own best plane are, in the median, the same
   as on the fly's (1.00 ×), but from 0.33 to 1.75 × for single ROIs (and once of the
   other sign): a glomerulus' diagnostic and panel responses can be of different pixels, at
   different gains.
   al_analysis says so itself (its TODO to choose across a fly's recordings).
   `best_plane_fly` does that.
3. **The plane is chosen by the largest single response, signed.** One trial decides, so
   one artefact can. And for a glomerulus that is only ever inhibited, the largest
   response is the least negative one: its "best" plane is the one that responds least,
   or is noisiest.
4. **The plane is chosen by the responses then reported**, which favours a plane's
   noise. Measured by choosing on two of three repeats and reading the third: an ROI's
   largest response on its chosen plane is 1.13 to 1.16 × the mean of its planes' on the
   trials it was chosen by, and 1.10 to 1.11 × on the others, so 2 to 5% of it is the
   choosing. Small beside 2.
5. **F0 is of very few time points, which is a choice and costs little.** It is the mean
   of all of a trial's time points before the odor: 4 or 5 volumes in the 2023-05-08 fly
   and 2 or 3 in the later two. A trial starts as long before its odor as the recording ran
   before its first (7 s), so every trial has the baseline the first one has, which has
   nothing before it; imaging runs on through these recordings (not through everyone's:
   some may be acquired in blocks), so the time points before a trial's start are the end
   of the trial before, and using none of them assumes nothing of how responses decay, nor
   that there is anything before a trial at all. Its cost is noise: the
   variance of a response R of one time point is about σ²(1 + (1 + R)² / n), σ one time
   point's noise (4 to 5.5% of F0). Measured, a baseline with less noise (the median of
   five neighbouring trials' F0) cuts the s.d. of a response between an odor's repeats by
   11 to 16% (7 to 8% with the trial's own F0 still subtracted), and F0 does move between
   successive trials by 1.4 to 1.6 × the variance its noise would give, so pooling would
   cost a bias. There is none as it is: after a response over 0.5, F0 over all the time
   points is within 0.4% (median) of F0 over the last two (`notes/trace_extraction_notes.md`
   has the rest).
6. **The statistic is biased away from zero where there is no response.** The larger in
   magnitude of two time points is never near zero: taken of two time points with no
   odor (the last two before it, in the fly with enough of them), it has a mean magnitude
   of 0.063 and s.d. 0.090, where their mean has 0.037 and 0.058. Non-responses are so
   about 1.6 × as far from zero as they need be, with either sign. The mean of the two,
   al_analysis' statistic before this one, keeps the sign too.
7. **Two time points catch most peaks, not all.** Of responses passing 0.3 anywhere in
   their trial, 86 to 95% peak in the first two time points from onset; 3 to 9% peak
   later than the third, and for 4 to 10% the first two hold under 80% of the peak. The
   comment at `n_volumes_for_response` asks for it in seconds: two volumes are 3.0 s in
   the 2023-05-08 fly (0.67 volumes/s) and 4.5 s in the later two (0.44), by their
   `Experiment.xml` (the motion-corrected movies do not say). The odor pulse is 3.0 s
   (the stimulus' `pulse_us`; the valve's signal in ThorSync), so at 0.67 volumes/s it
   reaches into a third volume whenever it begins after the first odor volume has (11 and
   13 of 30 trials, in two recordings' ThorSync data), and al_analysis' window leaves
   that volume out; at 0.44 two volumes always hold it. The site's default window is as
   many volumes as the pulse can reach (above), so three there.
8. **No background is subtracted before dF/F** (al_analysis has a TODO for it), so F0
   holds the detector's offset and out-of-focus light, and dF/F is smaller by that share,
   differently in dim and bright glomeruli. Nor is F0 kept from being near zero.
9. Smaller: `ijroi_masks` asserts square frames (rows and columns were never told apart
   by a test); an ROI named twice on one plane counts as two planes.

### Neighbouring ROIs unmixed (option)

*Extract signals*' option `unmix` (`app/unmix.py`; demixing_plan.md, section 4), off by
default, writes the same tables again in `unmixed/`, of each ROI's signal with its
neighbours' light taken out; the plain tables are as without it (identical, as the tests
check), so al_analysis' numbers are still there.

- **A model of light, not of dF/F.** On each plane the movie's fluorescence is
  F(pixel, t) = Σ_k a_k(pixel) f_k(t): each ROI's footprint times its signal (light adds;
  dF/F does not). Least squares makes each f_k a weighted sum of the pixels (the
  footprints' pseudo-inverse), so an ROI's unmixed trace is read in the same chunked pass
  over the movie as its mask mean (`extract.plane_traces` with weight images), and
  windows, statistics and `MODES` are as for the plain traces. An ROI's own part of its
  mask mean is f_k times its footprint's mean over its mask.
- **The dF/F trap.** Unmixing takes the neighbours' light out of F0 as well as out of dF,
  and dF over that smaller F0 would be inflated. So the unmixed trace is the mask mean less
  the change, from each trial's baseline, of the rest of it: its F0 is the mask mean's,
  and F − F0 the ROI's own. The README of an extraction says so.
- **Footprints, three ways, all fit to the fly's trials.** Each trial's dF map (the mean F
  over its response window less its baseline's, per pixel: read first, from those frames
  alone, so a movie is read twice) of every recording. `blur` (the default): each mask
  blurred by a Gaussian whose width is the one of least residual of the dF maps (over 0 to
  3 µm, then refined), per set of ROIs, fit and read over the masks alone. `nmf`: a seeded
  non-negative factorization (each footprint started at its mask, kept within 2 µm of it,
  the maps' coefficients of either sign; HALS) over the masks and 2 µm round them, to a
  relative change of 10⁻⁴ or 100 iterations (6 to 100 a plane; 20 and 300 gave the same
  numbers). `nmf_rims`: that factorization with a component more per ROI-plane for the
  pixels round it (its rim: of the region's pixels outside every mask, those nearest its
  own, where there are at least 8), started at those pixels and kept within 1 px of them,
  so reaching 1 px into the masks. The rims are fit and solved with the ROIs' footprints
  (they count in an ROI's variance inflation as its neighbours do), and their own signals
  are not kept: they stand for the light of glomeruli without an ROI and for neighbours'
  spill, which is then not read as an ROI's own. It stops as `nmf` does, which with rims
  is nearly always at the 100 iterations (below).
- **Guards.** An ROI-plane whose footprint is nearly a combination of the others'
  (variance inflation over 10: an ROI drawn twice) is left as its mask mean; so is one
  holding at least half of a smaller one's mask, left out of the model too: an outline of
  others (Sam's `AL_plane1` … `AL_plane10`, which hong2p's `AL` rule does not catch and
  which every other ROI lay inside, so that the first try subtracted the lobe's response
  from all of them: 70 to 107 new negative responses in that fly), or one drawn over
  another (one of Tom's). Each recording's `unmixing.csv` says, per ROI-plane, its
  variance inflation, noise gain, the plane's condition number, the ROIs whose footprints
  are most in its mask, and how its responses changed.
- **Time.** The dF maps are read from the trials' baselines and windows alone, and the
  second pass is mostly from memory, so where a fly's movies come from tensor unmixing
  takes about as long as the plain extraction (38 s for 0.73 GB of movies, against 48 and
  95 s plain for 1.3 and 1.5 GB on a loaded hal); with the movies in memory, 8 to 10 s
  against 2 to 5 s plain. The blur's fit takes 2 to 4 s; an NMF 20 s more (its fly 29 s in
  all). With rims an NMF has twice the components (every mask of the four flies below had
  a rim) and took 3 to 7 times as long to fit: 10 to 22 s a set of ROIs where `nmf` took
  1.5 to 6 s (those flies' diagnostic recordings' maps, on 8 CPUs of a loaded hal).
  Waiting extractions' times are reckoned with unmixing as twice the movies
  (`UNMIX_COST`), whichever the footprints.
- **How it did, and why it is as it is** (fit 7's 4 held-out flies, their diagnostic
  recordings, with their predicted ROIs and, apart, their manual ones;
  `notes/unmix_validation.py`). Per ROI-plane and odor, the mean over trials of its
  response (as extracted, each recording's window), plain and unmixed, and of its core
  (the mask eroded 3 px), with the neighbours of `notes/roi_contamination_edges.py`: (a)
  where its core is quiet (< 0.15) and its nearest neighbour's core responds (> 0.3), the
  ROI's mean response (the target: its core's); (b) where every neighbour's core is quiet,
  the median ratio unmixed / plain of the responses over 0.3 in size (median over the
  flies; the target 1); (c) pairs below −0.3, plain → unmixed (how many are new); (d) the
  share of pairs over 0.3. Pooled over the flies (2,280 to 3,312 pairs each), and per fly
  for the default:

  | footprints | ROIs | (a) plain → unmixed (core) | (b) | (c) | (d) % |
  |---|---|---|---|---|---|
  | **blur, masks alone (default)** | predicted | 0.045 → 0.039 (0.030) | 0.998 | 52 → 58 (6) | 23.5 → 23.1 |
  | | manual | 0.041 → 0.039 (0.019) | 1.000 | 55 → 55 (0) | 22.5 → 22.4 |
  | blur, masks and 2 µm round them | predicted | 0.045 → 0.020 (0.030) | 0.988 | 52 → 60 (9) | 23.5 → 22.3 |
  | | manual | 0.041 → −0.000 (0.019) | 0.971 | 55 → 64 (14) | 22.5 → 22.2 |
  | nmf (2 µm) | predicted | 0.045 → 0.042 (0.030) | 0.988 | 52 → 48 (1) | 23.5 → 22.5 |
  | | manual | 0.041 → 0.048 (0.019) | 0.994 | 55 → 49 (2) | 22.5 → 22.2 |
  | nmf_rims (2 µm, rims 1 px into the masks) | predicted | 0.045 → 0.033 (0.030) | 0.983 | 52 → 52 (5) | 23.5 → 21.8 |
  | | manual | 0.041 → 0.031 (0.019) | 0.975 | 55 → 54 (2) | 22.5 → 21.1 |
  | blur (2 µm), with a background | predicted | 0.045 → −0.072 (0.030) | 0.848 | 52 → 221 (170) | 23.5 → 15.8 |
  | | manual | 0.041 → −0.113 (0.019) | 0.767 | 55 → 500 (445) | 22.5 → 13.9 |
  | nmf, with a background | predicted | 0.045 → 0.007 (0.030) | 0.941 | 52 → 97 (50) | 23.5 → 20.1 |
  | | manual | 0.041 → 0.024 (0.019) | 0.951 | 55 → 107 (57) | 22.5 → 20.5 |

  | fly | ROIs | blur fit | (a) plain → unmixed (core) | (b) | (c) | (d) % |
  |---|---|---|---|---|---|---|
  | Sam 2024-06-11/2 | predicted | 0.74 µm | 0.051 → 0.043 (0.040) | 0.998 | 4 → 5 (1) | 19.2 → 19.0 |
  | | manual | 0.28 µm | 0.063 → 0.062 (0.046) | 1.000 | 9 → 9 (0) | 19.7 → 19.6 |
  | Tom 2023-05-08/1 | predicted | 0.61 µm | 0.038 → 0.033 (0.025) | 0.996 | 5 → 6 (1) | 15.2 → 14.7 |
  | | manual | 0.84 µm | 0.029 → 0.024 (0.014) | 0.990 | 9 → 9 (0) | 14.7 → 14.4 |
  | Tom 2023-11-21/3 | predicted | 0.51 µm | 0.043 → 0.035 (0.025) | 0.999 | 16 → 18 (2) | 32.9 → 32.3 |
  | | manual | 0.28 µm | 0.008 → 0.006 (−0.014) | 0.999 | 20 → 20 (0) | 28.4 → 28.3 |
  | Tom 2024-09-12/2 | predicted | 0.35 µm | 0.045 → 0.042 (0.025) | 0.998 | 27 → 29 (2) | 25.6 → 25.3 |
  | | manual | 0.27 µm | 0.062 → 0.061 (0.021) | 1.001 | 17 → 17 (0) | 25.9 → 26.0 |

  On masks matched to a manual one (IoU ≥ 0.5, 215 in-plane pairs), the share over 0.3 is
  24.6 → 24.3% predicted and 24.9 → 24.8% manual: unmixing does not close or open a gap
  between them. How much it depends on the blur's width (set, not fit; over the masks
  alone), and on the NMF's reach and iterations, pooled as above:

  | footprints | (a) predicted | (a) manual | (b) predicted, manual | (c) new, predicted, manual | (d) % predicted, manual |
  |---|---|---|---|---|---|
  | blur 0.25 µm | 0.043 | 0.041 | 1.000, 1.000 | 3, 0 | 23.4, 22.5 |
  | blur 0.5 µm | 0.039 | 0.038 | 0.998, 0.992 | 5, 0 | 23.2, 22.2 |
  | blur 1 µm | 0.033 | 0.035 | 0.990, 0.980 | 5, 0 | 22.8, 21.7 |
  | blur 1.5 µm | 0.027 | 0.030 | 0.982, 0.972 | 5, 0 | 22.2, 21.5 |
  | nmf, 1 µm reach | 0.046 | 0.049 | 0.994, 0.996 | 2, 1 | 22.9, 22.3 |
  | nmf, 3 µm reach | 0.035 | 0.040 | 0.983, 0.991 | 2, 2 | 21.9, 21.8 |
  | nmf, 20 or 300 iterations | 0.042 | 0.048 | 0.988, 0.994 | 1, 2 | 22.5, 22.2 |
  | nmf_rims, 20 iterations | 0.032 | 0.030 | 0.977, 0.966 | 6, 2 | 21.6, 20.8 |
  | nmf_rims, 300 iterations | 0.033 | 0.032 | 0.985, 0.978 | 5, 2 | 21.9, 21.2 |

  (plain: (a) 0.045 and 0.041, cores 0.030 and 0.019; (d) 23.5 and 22.5%.) Smooth in the
  width, with no new negative responses to speak of at any: a wider blur takes more both
  of a neighbour's light and, where the neighbours are quiet, of an ROI's own response
  (b falls below 1 from about 1 µm). The fit's own width is in the narrow half. Read so:
  - *There is little to unmix in a whole ROI's mean.* Where the core is quiet and the
    neighbour responds, the plain mask mean is only 0.015 (predicted) and 0.022 (manual)
    above its core's: the neighbour's share of the facing edge (0.30) is diluted by the
    rest of the mask, as the plan's yardstick found (0.04 of a whole ROI). The default
    takes about 40% of that excess from predicted ROIs and about 10% from manual ones,
    whose masks have gaps between them that a blur of 0.3 µm does not cross, and it
    leaves the rest of the responses as they were (b, c, d).
  - *No background term*, though the plan had one: uniform over the region, its level was
    set by the region's pixels outside the ROIs, which are mostly glomeruli with no ROI,
    so it took their responses from every ROI on the plane (50 to 445 new negative
    responses, responses with quiet neighbours 0.77 to 0.95 of what they were, a third of
    those over 0.3 lost with the blur), at every width tried (0.5 to 2 µm alike). It stays
    in `unmix.py` (`BACKGROUND`), off.
  - *The blur is fit over the masks alone.* With pixels round them, its width grew with
    how far they reached (predicted: 0.35 to 0.74 µm over the masks, 1.1 to 1.8 µm with
    1 µm round them, 1.6 to 2.7 µm with 2, 1.7 to 2.9 µm with 3; manual: 0.27 to 0.84 µm
    over the masks, then 2.0 to 3 µm, the widest tried in 9 of the 12 fits): it was
    explaining glomeruli without an ROI by the ROIs' footprints, which then took more from
    their neighbours than down to their cores' level (above: to 0.020 and 0, against cores
    of 0.030 and 0.019).
  - *A blur of 1 µm, set, is a choice too* (`blur_1um`: the row above), for taking about
    what the factorization with rims takes without its fit, at 1 to 2% of the ROIs' own
    responses.
  - *NMF is kept as a choice, not the default*: it changed responses little either way
    and moved none of (a) towards the core (with a background, it took real responses as
    the blur did, less).
  - *NMF with rims (`nmf_rims`) is a choice too, not the default.* It takes about 80% of
    the neighbours' excess from predicted ROIs ((a) 0.033, their cores' 0.030) and about
    45% from manual ones (0.031, cores' 0.019), where the default takes 40 and 10%, and
    `nmf` 20% and none. It costs what the default does not: about 2% of the responses of
    ROIs whose neighbours are quiet (b 0.983 and 0.975), 1.7 and 1.4 points of the pairs
    over 0.3 (d; on matched masks 24.6 → 23.5% predicted and 24.9 → 23.8% manual), and 5
    and 2 new negative responses (c). A blur of 1 µm, set and not fit, takes about as
    much of the excess (0.033 and 0.035) for less of the rest (b 0.990 and 0.980, d 22.8
    and 21.7%: the table above). With the rims among the footprints the planes are less
    well conditioned (condition numbers to 4.8 and 8.7, against 1.3 and 1.1 without them;
    variance inflations to 6.1 in predicted ROIs), and 2 of the 438 manual ROI-planes
    were refused, left as their mask means (variance inflations 16 and 19; none of the
    456 predicted).
    *Its factorization does not settle.* All but 1 of the 77 planes ran to the 100
    iterations (3 did without rims), the footprints still changing by 10⁻⁴ to 10⁻² of
    their size at the last. Where it is stopped matters little to the responses but more to
    which ROIs are refused: at 20, 100 and 300 iterations (a) is 0.032, 0.033 and 0.033
    (manual 0.030, 0.031, 0.032) and b 0.977, 0.983 and 0.985 (0.966, 0.975, 0.978), while
    the largest variance inflation goes from 2.3 to 6.1 to 26 (3.4, 19, 92) and the
    ROI-planes refused from none to none to 8 (none, 2, 5): the longer it runs, the
    nearer some ROIs' footprints come to combinations of the others', rims among them.
    The 100 are `nmf`'s own (`NMF_ITERS`), not chosen for this.
    What rims are for shows most in the tests' made-up movie, where a bright glomerulus
    without an ROI touches one that has (an extreme): that ROI's responses are then off
    by up to 0.09 in its mask mean, 0.08 by the blur, 0.42 by `nmf` (whose footprint
    grows over the light beside it) and 0.04 with rims.
  - *Glomeruli that respond together* are not told apart from each other's light by
    any of them: the share each footprint has in a neighbour's mask is taken from the
    neighbour's response, shared or not. With the default's narrow footprints that share
    is small (b stays at 1), but where masks overlap it is not, and those ROIs' entries in
    `unmixing.csv` (neighbours, slope) say how much.
- **Tried since (2026-11-15; `notes/unmix_movie_nmf.py`, same four flies):** the NMF's
  footprints from every frame of the movies rather than one dF map per trial (not taken),
  and a component more per ROI-plane for the pixels just outside it (its rim: light of
  glomeruli without an ROI, and neighbours' spill; taken since as the choice `nmf_rims`,
  its rims reaching 1 px in, fit to a map per trial as the other ways are). Predicted ROIs
  ((a) plain 0.045, core 0.030; (d) plain 23.5%):

  | footprints | (a) unmixed | (b) | (d) % |
  |---|---|---|---|
  | NMF, a map per trial (the choice `nmf`) | 0.042 | 0.988 | 22.5 |
  | NMF, every frame of every recording | 0.041 | 0.975 | 22.5 |
  | the same with rims reaching 2 µm into the masks | 0.025 | 0.946 | 20.4 |
  | with rims reaching 1 px in | 0.032 | 0.977 | 21.9 |
  | with rims outside the masks | 0.035 | 0.987 | 22.4 |
  | rims reaching 1 px in, a map per trial (the choice `nmf_rims`) | 0.033 | 0.983 | 21.8 |

  (Manual ROIs: every frame 0.041 → 0.049; rims 2 µm 0.019, b 0.901; rims 1 px 0.033,
  b 0.976; rims 1 px from a map per trial 0.031, b 0.975.) Every frame makes the evidence
  of a pixel's glomerulus about twice as good (deep core pixels seeming to hold over 0.2
  of their neighbour: 15.7% of them by a map per trial, 7.4% by every frame), but the
  ROIs' signals no better; the rims are what take the neighbours' excess, down to the
  cores' level, and with it 1 to 10% of the ROIs' own responses where their neighbours
  are quiet. They do so as well from a map per trial as from every frame (negative
  responses 52 → 52, 5 new, against 52 → 53, 3 new; manual 55 → 54, 2 new, against
  55 → 53, none new), so the choice reads the movies no more than the other ways do. Nor
  do the movies tell a mask
  over two glomeruli from one: of 24 masks holding at least 40% of two drawn ROIs, 11
  are less alike in tuning than the halves of 95% of masks over one, 13 in every frame,
  12 in what is not locked to the stimulus. The excess they could take is small anyway:
  in no ROI-odor pair whose core is quiet and whose neighbour responds does a predicted
  ROI's mean reach 0.3, and the neighbour's share of whole ROIs' means is no worse in
  predicted ROIs than in manual ones (90th percentile 0.11 and 0.16;
  `notes/roi_contamination_tail.py`), so al-diag-seg's trimming of masks is the tool for
  edges. The GPU is not needed here: one plane's seeded NMF took 0.4 to 2.3 s on it
  against 0.6 to 6.4 s on the CPU (the same footprints), less than reading the movies
  (6 to 72 s a fly); it would be for factorizing whole planes, unseeded, to find
  glomeruli without an ROI (100 iterations of 80 components over 2,500 frames: 0.9 s
  against 19 s), which has not been tried.

## Code layout

```
app/main.py        HTTP API (Starlette) and static file serving
app/config.py      runtime configuration (environment variables)
app/ingest.py      CSV/parquet loading + validation → units, trials, float32 matrix
app/odors.py       odor string parsing/formatting (hong2p.olf's conventions; stricter parsing of uploads)
app/glomeruli.py   accepted glomerulus names (config/glomeruli.txt overrides)
app/yamlcheck.py   odor YAML parsing, what looks wrong in one, and the matrix ⊂ YAML check
app/thorimage.py   Experiment.xml summary, and a .raw file's layout (with hong2p.thor)
app/fits.py        fits of al-diag-seg models: records, options, held-out flies, their manifest, time estimates
app/fit_worker.py  the fit worker (python -m app.fit_worker): runs fits one at a time, with al-diag-seg,
                   and predictions (GPU or CPU), refinements and extractions of signals beside them
app/predictions.py predictions of flies' glomerulus ROIs by fits' models: records, the fly's folders, time
                   estimates, the viewer's images, their ROIs as edited there, downloads
app/refinement.py  a prediction's ROIs refined (split, trimmed, kept apart: al-diag-seg's Model.refine), with it or
                   after, from what it kept: state, undoing one, what was done to each ROI, scores before and after
app/batches.py     batches of predictions: many flies at once, the odors each lacked, their signals joined into a temporary dataset
app/nmf_check.py   glomeruli a prediction's ROIs miss, looked for in the fly's movies (al-diag-seg's alseg.nmf):
                   the look's state, what it found, ROIs' names with candidates merged in, and what the web
                   server asks of the fit worker meanwhile
app/naming.py      how a prediction's ROIs were named, for the naming explorer: the ROIs named, the atlas on the
                   fly's planes, its volumes as bytes, and every glomerulus' cost for every ROI (made by the fit worker)
app/by_glomerulus.py   how a fit's model did on each glomerulus over an experimenter's flies: each prediction's ROIs
                   matched to its fly's own (made by the fit worker, kept with it), and the sums over them
app/extract.py     signals of a fly's ROIs extracted from its movies as al_analysis does: masks, traces, dF/F,
                   responses, one signal of an ROI's planes; records, time estimates, its files
app/unmix.py       its option unmix: neighbouring ROIs' signals unmixed (footprints fit to the trials' dF maps,
                   the weights reading each ROI's own light out of the movie, guards)
app/model_data.py  model data for the Models tab: folders of model outputs on tensor, scanned into a table of
                   models (params.csv rows, provenance.json keys), their spike count files matched, a run read
app/baseline_summaries.json  how each baseline model was made, a few sentences each (model_data.baseline_summary)
app/model_collections.json  the collections of models shown in the Models tab: each a title, description, experiment
                   and its models with a summary each (model_data.collections_config)
app/apl_matrices.py  a model's odor–odor matrices (APL on, acute APL off, their difference) beside Yang's APL16 KC
                   data's, as the KC-remapping queue's Summary computes them (a collection's model's Matrices)
scripts/make_baseline_models.py  the reference baseline models (the bouton base and its controls) made with pyolfsysm,
                   laid out as the KC-remapping archive, and chosen as baselines on a site
app/metadata.py    form model (pydantic) and README.md generation
app/db.py          SQLite schema and queries
app/reference.py   reference datasets: built-in and added ones, reading them, matching their chemicals
app/metacyc.py     MetaCyc bundles as reference data: odors matched to compounds, compounds × pathways, the
                   pathway LCA distance, pathways, compounds and searches for the Reference data tab
app/metacyc_build.py  MetaCyc's SmartTables checked and read into a bundle (python -m app.metacyc_build), and
                   its two reference datasets added through the Admin tab's API
app/bundle_import.py  bundles imported in the Admin tab: the raw folder uploaded, kept, built (by the build
                   script, in a process of its own) and its reference datasets added
app/metacyc_import.py MetaCyc's files of an upload, found by name, checked as metacyc_build.py checks them, its
                   version told from them
app/lotus.py       LOTUS bundles as reference data: its view's settings (and how they are said), odors matched to
                   structures, chemicals × taxa, a cell's organisms and papers
app/lotus_build.py LOTUS's frozen records and metadata checked and read into a bundle (python -m
                   app.lotus_build), and its reference dataset added through the Admin tab's API
app/lotus_import.py LOTUS's files of an upload, found by the paths lotus_build.py finds them by, checked as it
                   checks them
app/export.py      downloads: zips of dataset files, concatenated wide/long matrices
app/merge.py       merged downloads of a coding unit: one calculation of the same recordings, grouping datasets,
                   scaling groups to each other
app/compare.py     datasets averaged for the Compare tab (odors × glomeruli or ROIs); ECFP fingerprints (RDKit)
app/odormeta.py    odor table: sheet parsing / validation, sync diff, links, dataset matching
app/chemprops.py   odors' vapor pressures, molar masses, densities and Henry's law constants, looked up through
                   chemutils in a process of its own
app/headspace.py   headspace concentrations of odors diluted together (Headspace calculator), over samples
                   taken as water, and the concentrations giving a headspace
app/dilution.py    serial dilutions of odors from their neat chemicals (Headspace calculator)
app/vcf.py         VCF's foods, from a reference dataset of its quantities: search, one quantity per chemical
app/tensor.py      users' folders on tensor: path checks, finding a dataset's flies, recordings, YAMLs
app/sandbox.py     folders the server may read and write (Admin tab): settings, path checks, Landlock
app/filelog.py     the files the server has read and written in its own folders (Admin tab), paths on the server
app/backup.py      backups of the database and files into a folder the server may write (Admin tab)
app/movies.py      a dataset's movies on tensor: finding them, reading their planes, their ImageJ ROIs
app/trial_dff.py   each trial's dF/F image of a movie, and each odor's mean: al_analysis', or made in the background;
                   of a fly, all its recordings', in the order of the player's P
app/roi_responses.py  an ImageJ ROI's mean response to each odor in its fly's recordings (the player's P), reading only what it needs
app/movie_memory.py   the movies of open players' flies, held in memory for those plots (a few slots, set in the Admin tab)
config/odor_sheet_template.csv   odor sheet columns, with the odors from the thesis tables
app/static/        frontend: index.html, app.js, heatmap.js, colormaps.js (+ mpl_luts.js),
                   app.css, cluster.js (+ cluster-worker.js), figure.js (SVG/PDF/PNG export),
                   player.js (movie player; roi_edit.js: a prediction's ROIs edited in it;
                   identity.js: what a predicted ROI's name cost; nmf_merge.js: ROIs found by NMF
                   merged into those edited), naming.js (the naming explorer: the atlas on a fly's planes, each
                   name's cost, other thresholds; naming_solve.js: ROIs matched to glomeruli again, as al-diag-seg does),
                   by_glomerulus.js (a model's predictions summed by glomerulus, under Past fits),
                   similarity.js (odor similarities, and between them;
                   pvalue-worker.js their p-values), metacyc.js (MetaCyc below its matrices: pathways
                   drawn, compounds, LCA paths, search), lotus.js (LOTUS with its matrices: how
                   made, a cell's organisms and papers), imports.js (MetaCyc and LOTUS imported
                   in the Admin tab), fits.js, predictions.js and extract.js (the AL segmentation tab's
                   fits, predictions and extractions of signals; flymenu.js: a menu of flies with a search box), models.js (the Models
                   tab: its table of models and a run's viewer; apl_matrices.js: a collection's model's
                   Matrices), latex.js (labels with
                   LaTeX math, by MathJax: vendor/mathjax/), atlas.js (the AL atlas tab: the
                   Grabe 2016 glomeruli in 3D, by three.js: vendor/three/; their meshes in
                   atlas/, made by atlas/make_grabe2016.py)
manage.py          list / show / export / delete datasets from the server
deploy/            systemd units; Dockerfile + docker-compose.yml at the top level
tests/             pytest tests
```

## Storage

`data/olfdb.sqlite3` tables: `datasets` (metadata, README, summary), `dataset_panels`,
`units` (date, fly_num, roi, bad, other column levels), `trials` (panel, odor, components, repeat), `responses`
(one row per cell, for SQL queries), `matrices` (the same values as a float32 blob for
fast serving), `users` (each user's folders on tensor), `odors` and `odor_syncs`,
`pubchem` (each odor CID's InChI, and its properties looked up through chemutils: vapor pressure,
estimated vapor pressure, molar mass, density and Henry's law constants in water and paraffin oil, each
with where it is from, when it was looked up, the chemutils commit that did, whether measured, and for
constants in oil what they were estimated with), `vcf_properties` (the same of VCF's chemicals, and
estimated Henry's law constants, by CID and property, apart from the odor table's), `settings` (site-wide settings from the Admin tab:
the odor sheet's link, panels shown renamed), `reference_datasets` (reference datasets added there),
`model_sources` (folders of model data added there, by their path on tensor, with their lists of parameters and of spike count files that are not models),
`model_baselines` (models chosen there to show first, by their experiment's folder on tensor, name, base and row; when their files were imported, and their sizes, times and SHA-256),
`model_collections` (the collections of `app/model_collections.json` imported there, by key: when, each file's size, time and SHA-256, each model's files, and their fit_mb_model kwargs),
`model_runs` (baseline models run on datasets: who asked, its baseline and how it is run, datasets, panels and tuning, its progress and result), `fits`
(fits of al-diag-seg models), `predictions` (glomerulus ROIs their models predicted for flies), `extractions`
(signals of flies' ROIs extracted from their movies) and
`file_log` (the files the server has read or written in its own folders). Files:
`data/datasets/<id>/` holds the original data file (or files, if several were combined:
`datasets.data_files`, with each one's sha256; `data_file` and `data_sha256` are the first's),
`README.md`, `metadata.json`,
`odor_yaml/*.yaml` and the `Experiment.xml`. Also
under `data/`: `admin.json` (the folders set in the Admin tab), `deleted/<id>/` (the
folders of datasets deleted in the Admin tab), `references/<id>/` (reference datasets
added there, as read), `model_baselines/<id>/` and `model_collections/<key>/` (the files of baseline models and of
collections of models, as imported), `fits/<id>/`, `predictions/<id>/` and `extractions/<id>/` (what each of those made:
`fits.py`, `predictions.py` and `extract.py` say what), `staging/`, `exports/`,
`odor_previews/` (parsed sheets awaiting confirmation), `tmp/`
(temporary files, such as uploads being received) and `chemutils_cache.sqlite`
(chemutils' cache of what it looked up; not backed up). An `odor_structures/` folder, of
PubChem's images, is left from before structures were drawn here, and can be deleted.

## HTTP API

Used by the frontend; handy for scripts too.

```
GET    /api/health                          {"ok": true, "time", "started", "version"} (when the server started; app/version.py)
GET    /api/options                         dropdown values (indicators, drivers, panels, ...)
POST   /api/metadata/check                  {"metadata": {...}} → problems with upload form defaults
GET    /api/user?name=                      a user's folders on tensor ("user": null if none saved)
POST   /api/user                            {"name", "raw_dirs", "mocorr_dirs", "odor_dirs"} → each
                                            folder checked on tensor; saved if all are there
GET    /api/user/flies?name=                the flies in a user's folders on tensor whose ROIs can be predicted
                                            (in both the raw and the motion-corrected data, with a recording's
                                            mean dF/F), each with its folders and whether it has ROIs
POST   /api/tensor/check                    {"path"} → a dataset's data folder checked on tensor
GET    /api/tensor/list?path=[&archives=1]  what is in a folder on tensor ('' its top), to complete a path
                                            typed: its folders (and archives; or with &files=reference,
                                            the files a reference dataset can be read from), not hidden
                                            ones nor a NAS's own (`tensor.list_dir`: listing one is
                                            0–2 ms there)
POST   /api/stage                           multipart 'file' (repeatable: their data one dataset's) →
                                            validation + matrix payload (422 with ``rois`` when ROI
                                            names are not accepted: each, and the accepted glomerulus
                                            names; of several, ``files``: each not accepted, with its
                                            problems)
GET    /api/stage/{id}                      a staged upload and its matrix payload, with its odor
                                            YAMLs' checks (to continue it)
GET    /api/stage/{id}/odors                its odors matched to the odor table, as for a dataset
POST   /api/stage/{id}/lookup               {"name", "raw_data_path"} → the flies searched for in the
                                            raw data path (else that user's folders), and the
                                            recordings and odor YAMLs of the staged dataset
POST   /api/stage/{id}/odor_yaml            multipart 'file' (repeatable), or {"tensor_paths": [...]}
                                            → what was added (or replaced), each file's own check
                                            (against the odor table), and the subset check
DELETE /api/stage/{id}/odor_yaml/{name}     → the same, without that file
POST   /api/stage/{id}/experiment_xml       multipart 'file', or {"tensor_path"}
DELETE /api/stage/{id}/experiment_xml
POST   /api/stage/{id}/readme               {"metadata": {...}} → README.md text, and the orphaned
                                            permalink it would take over: {slug, exact, differences}
POST   /api/stage/{id}/commit               {"metadata", "readme", "readme_edited", "permalink_proceed"}
                                            → {"dataset_id", "permalink": the one it took over}
                                            (422 unless each odor is one in the odor table)
GET    /api/datasets                        list, and calculations (the sets of the same recordings
                                            calculated otherwise, each [{ids, default}])
GET    /api/datasets/{id}                   metadata + README (markdown and HTML, and its path), its
                                            permalink and default_permalink (the name one would have),
                                            calculations (the other datasets of its recordings
                                            calculated otherwise: [{id, title, response_calc}]) and
                                            default_calc (the id of their default, null if none)
PUT    /api/datasets/{id}/default_calc      optional {"others": [id]} → it made the default calculation
                                            of its recordings, and each of "others" of its own:
                                            {ok, ids, default, others: [{ids, default}]} (422, setting
                                            none, if one has no other calculation, or two are of the
                                            same recordings)
PUT    /api/datasets/{id}/readme            {"readme", "base"} → the README overwritten (409 if it is
                                            no longer "base", the one the edit started from)
PUT    /api/datasets/{id}/metadata          {"metadata", "base"} → the values entered at upload replaced,
                                            checked as an upload's: {changed, readme: "generated" |
                                            "kept", permalink} (409 if they are no longer "base"; 409
                                            {permalink_change: {from, to}} until "permalink_proceed" is
                                            "to", if they would rename its permalink)
PUT    /api/datasets/{id}/permalink         {"slug"} → its permalink made or renamed (422 if not a
                                            name; 409 if another's)
GET    /api/permalinks/{name}               {slug, dataset_id (null: orphaned), custom, summary, …}
GET    /d/{name}                            → #browse/{name}
GET    /api/datasets/{id}/matrix            units, trials, base64 float32 values
GET    /api/datasets/{id}/files/{path}      original files
GET    /api/compare/datasets/{id}           its odors × glomeruli (or ROIs), every trial (and fly) averaged,
                                            each odor's odor table id if it is one chemical alone;
                                            ?units=1: by ROI, even of glomeruli
GET    /api/compare/ecfp?diameter=6         ECFP fingerprints of the odor table's chemicals (bits set)
GET    /api/datasets/{id}/odors             its odors (per panel) matched to the odor table; rows
                                            for the odor sheet for those not in it (and as cells
                                            to paste, in the order of the sheet's columns)
GET    /api/datasets/{id}/odors.csv         those odors as a file: odors.csv's columns, or a LaTeX
GET    /api/datasets/{id}/odors.tex         longtable (named as its other downloads, with _odors);
                                            ?lower=1 for odor names in lowercase, as downloads take
GET    /api/datasets/{id}/data_paths        where its raw and motion-corrected data are on the
                                            server, and what is in them (or why they are not), with
                                            the recordings in one and not the other, and all of
                                            both side by side, in the order they were recorded
PUT    /api/datasets/{id}/data_paths        {"raw_data_path", "mocorr_data_path"} (either) → set, if
                                            found on tensor
GET    /api/datasets/{id}/movies            its movies in its raw and motion-corrected data folders
GET    /api/movie?path=                     a movie's shape (t, z, c, y, x), pixel type, frame rate
GET    /api/movie/planes?path=&t=&n=&z=&c=  n planes from time t (z: a plane, or 'max'), as numbers;
                                            their type in X-Dtype, their shape (n, y, x) in X-Shape
GET    /api/movie/rois?path=[&dataset=]     the ImageJ ROIs of a RoiSet.zip (or .roi), with their planes and
                                            kinds (glomerulus, tentative, other; also by the dataset's ROIs)
GET    /api/movie/rois/download?path=       that file as it is, to save under its own name (the viewer's
                                            Download the ROIs: a prediction's as edited, else as predicted)
GET    /api/movie/trials?path=              the trials of an al_analysis trial_frames_and_odors.json: frames, odor
POST   /api/movie/roi_responses             {"path", "trials", "rois", "index", "name", "window"} → an ImageJ ROI's
                                            mean response to each odor, in each recording of its fly
POST   /api/movie/memory                    {"holder", "path", "trials"} → a player's fly's movies held in memory,
                                            if a slot is free; /release {"holder"}: let go of 30 s later
GET    /api/admin/movie_memory              how many players may have movies held, and each slot; POST {"slots"}
GET    /api/download?ids=1,2&format=files|wide|long
                                            a zip, or a CSV for the matrix of a single dataset;
                                            &lower=1 for odor names in lowercase (but in files)
GET    /api/merge                           the coding units recorded from, with their datasets (and how
                                            many are other calculations of another's recordings)
POST   /api/merge/preview                   {"coding_unit", "mode": "none"|"groups", "by": [...],
                                            "target", "tolerance", "power_tolerance", "calc"} → the
                                            datasets merged and those left out (other calculations of
                                            their recordings), the groups, their factors and each dataset's
GET    /api/merge/download?coding_unit=&format=wide|long&mode=&by=a,b&target=&tolerance=&power_tolerance=&calc=
                                            every dataset of the coding unit (one calculation of the same
                                            recordings), scaled, as a zip (&lower=1 too)
GET    /api/merge/scales?(the same, without format)
                                            each dataset's group and scale factor (scaling.csv)
GET    /api/roi_training[?datasets=1,2][&kept=1]
                                            the flies of glomeruli datasets with a diagnostic panel to
                                            export for ROI training (each its files' total size, its
                                            glomeruli and its panels but diagnostic ones), and those
                                            left out, with why (roi_training.py). Looking on tensor takes
                                            seconds, so the answer for all datasets is kept
                                            (data/roi_training/summary.json): kept=1 gives the last one at
                                            once (with "kept": when it was made), and the tab shows that
                                            first, then asks again without it
GET    /api/fits                            every fit (those running and waiting with when they should end), and
                                            the fit worker's status (fits.py)
POST   /api/fits                            ask for a fit: {name (a first name), options (among them require_odors: only
                                            the flies with these are fit to; image_odors: "shared" or "all"; align: "affine",
                                            "shift" or "none")}; who and from where are kept
POST   /api/fits/{id}/cancel                stop a fit (one waiting now, one running at its next step)
DELETE /api/fits/{id}                       delete a fit and its files (409 while it runs)
GET    /api/fits/{id}/log                   its log
GET    /api/fits/{id}/download              its model and results, as a zip sent as it is written
GET    /api/fits/by_glomerulus              how a fit's model did on each glomerulus over an experimenter's flies it
                                            predicted that have ROIs of their own (by_glomerulus.summary): ?fit, ?who
                                            (default the newest fit with such flies, the experimenter with most),
                                            ?flies (new: not trained on; all), ?rois (final; pred: the model's own);
                                            with the fits and experimenters to choose from, and the predictions
                                            not matched to their flies' own ROIs yet
POST   /api/fits/by_glomerulus              the fit worker matches those: {predictions: ids}, as many as it gets to
                                            in a while (made, failed, left); 503 if it does not answer
GET    /api/predictions                     every prediction of a fly's glomerulus ROIs (those waiting and running
                                            with when they should end; those done with their ROIs as edited, if
                                            they were), the models to predict with, the fit worker's status, and
                                            how long one asked for now should take (predictions.py)
POST   /api/predictions                     ask for one: {name, fit, dir, raw_dir (the fly's folders), overwrite,
                                            and its refinement: clean, clean_params, split};
                                            409 with the one there is of that model and fly, unless overwrite
DELETE /api/predictions/{id}                delete one and its files (409 while it runs, or is refined)
GET    /api/predictions/missing?fit=&dir=   the odors of a fit's model a fly lacks (predictions.fly_missing)
POST   /api/predictions/batch               ask for a model's predictions of many flies: {name, fit, flies: [{dir, raw_dir}],
                                            and how their ROIs are cleaned}; 201 with the batch (batches.py)
DELETE /api/predictions/batches/{id}        forget a batch (its predictions stay)
POST   /api/extractions/batch               the signals of all of a batch's flies, then joined into a temporary dataset:
                                            {name, batch, rois: predicted | edited, and an extraction's options}
DELETE /api/datasets/{id}/temporary?name=   delete a temporary dataset, as whoever asked for it
GET    /api/datasets/{id}/deleting          how far its deletion is: {done, total} ROIs' responses (404: not being deleted)
GET    /api/predictions/{id}/log            its log
GET    /api/predictions/{id}/view           what the movie player shows of one done: the fly's images, each with
                                            the ROIs predicted and the fly's own; and the predicted ROIs as edited
                                            ("edited": their file, when and by whom saved, how simplified;
                                            "revision"); once refined, what was done to each ROI by plane
                                            ("refined") and each image's "unrefined" (the model's own ROIs)
GET    /api/predictions/{id}/identity       what its ROIs' names cost, as al-diag-seg wrote it: each term's value
                                            for every ROI's 5 best glomeruli, the weights, the most a name may cost
GET    /api/predictions/{id}/naming         what the naming explorer shows of one (naming.view): the ROIs its names
                                            were given to, each glomerulus of the atlas on its fly's planes (its
                                            peak, its middle) and how that atlas was moved onto the fly's glomeruli
                                            (alignment), the model's glomeruli (flies, position SD), the terms
                                            above; 409 if its folder has not its ROIs' labels
GET    /api/predictions/{id}/naming/volumes its volumes, as bytes (naming.volumes): the average image, the ROIs'
                                            labels and each glomerulus' probability, after a small JSON header
GET    /api/predictions/{id}/naming/costs   what naming each ROI as each glomerulus costs, term by term, and what
                                            the layout term is made of (naming.make_costs); only {made: null} if
                                            it is not made yet
POST   /api/predictions/{id}/naming/costs   the same, made by the fit worker now if it is not (a few seconds);
                                            503 if the worker did not
PUT    /api/predictions/{id}/edited         save its ROIs as edited in the player: {rois: [{name, z, points, nmf}],
                                            base (the revision edited from), name, simplified, points_edited, nmf
                                            (what was merged of the look for missed glomeruli)};
                                            409 if they were changed elsewhere since base
DELETE /api/predictions/{id}/edited?base=   delete its edited ROIs (those predicted are left as they are)
GET    /api/predictions/{id}/nmf            the look for glomeruli its ROIs miss (nmf_check.py): its state
                                            ("nmf": status, who asked, how far it is: "fraction") and, once done,
                                            what it found ("found": the candidates with their outlines and names,
                                            and every ROI's name with all of them merged in)
POST   /api/predictions/{id}/nmf            ask for one: {name, settings (its thresholds, n_free: 0 for no
                                            factorization, split)}; 201 queued, 200 if one is waiting or running
POST   /api/predictions/{id}/nmf/plan       the ROIs' names with candidates merged in: {chosen: their ids, joint:
                                            all named again together (the default), or the predicted names kept};
                                            503 if the fit worker, which names some of them, did not
POST   /api/predictions/{id}/refine         refine its ROIs (refinement.py): {name, clean, clean_params, split};
                                            201 queued (one refined before undone at once), 200 if one is waiting
                                            or running; 409 for nothing asked, or core of one that did not keep
                                            Cellpose's probabilities
GET    /api/predictions/{id}/download       its folder, as a zip sent as it is written
GET    /api/extractions                     every extraction of a fly's ROIs' signals (those waiting and running
                                            with when they should end), the ways to make one signal of an ROI's
                                            planes, and the seconds one takes per GB of movies (extract.py)
POST   /api/extractions                     ask for one: {name, rois: "own" (with dir: the fly's motion-corrected
                                            data folder, and raw_dir: its raw data folder, if not beside it) |
                                            "predicted" | "edited" (with prediction: its id), mode, window (the
                                            response window, in volumes; without it, those the odor pulse can reach),
                                            unmix (neighbouring ROIs' signals unmixed too: "blur", "nmf", "nmf_rims" or true; off
                                            without it)}
POST   /api/extractions/window              the response window one asked for so would have in each of the fly's
                                            recordings, and how each is worked out (extract.preview)
DELETE /api/extractions/{id}                delete one and its files (409 while it runs)
GET    /api/extractions/{id}/log            its log
GET    /api/extractions/{id}/download       its folder (its tables, README.txt, provenance.json), as a zip
GET    /api/models                          every model of the folders of model data added (model_data.listing):
                                            the folders (whether they can be read), the table's columns,
                                            experiments (params.csv's columns, provenance.json as
                                            parameters), models (params.csv rows, their own provenance.json
                                            parameters, runs) and files of none; gzipped (~1.2 MB → ~100 kB)
GET    /api/models/baselines                the models chosen as baselines, as /api/models has them (with
                                            whether each is found, and why not), as imported (with how
                                            their files on tensor differ: "drift"), else read on tensor;
                                            each with "summary": how its model was made (or null); "details":
                                            app/baseline_details.md as HTML (or null)
GET    /api/models/collections              the collections of app/model_collections.json, each with its
                                            models (whether each is found, why not; its summary and kwargs)
                                            and its copy (when imported, "drift"), and their models as
                                            /api/models has them (runs olfdb:collections/<key>/<folder>/<file>);
                                            "error": what is wrong with the file (or null)
GET    /api/models/run?id=<path on tensor>  a run's spike counts: KCs (labels, types) × odors (matched to
                                            the odor table), float32 base64, and its provenance.json; of a
                                            baseline's copy (id olfdb:baselines/<id>/<file>), with
                                            "imported": {"at", "drift"}; of a collection's model (id
                                            olfdb:collections/...), "imported" if read from its copy
GET    /api/models/matrices?id=<APL-on run>  a model's odor–odor distances with APL on and acute APL off (the
                                            run beside it), under Yang's APL16 KC data's (control flies, APL
                                            output blocked (TNT): config.APL16_KC_DATASETS), on the odors both
                                            have ("odors", each "stand_in" or not; "left_out"), with the
                                            Summary's statistics and response rates (apl_matrices.matrices)
POST   /api/models/run/download             {"id", "format": "files" | "wide", "rows", "cols", "transpose"}
                                            → its files (zip) or its spike counts as shown (CSV), see
                                            matrix_download.py
GET    /api/models/runs                     the baselines (each runnable or not, why), the datasets of
                                            glomeruli, the model worker, and every run (its progress,
                                            or result), with the done runs' models for the viewer
POST   /api/models/runs/preview             {"datasets", "panels"} → their panels, and how they
                                            would be scaled into spike rates (or why they cannot be)
POST   /api/models/runs                     {"name", "baseline", "datasets", "panels", "tuning":
                                            "fixed" | "tuned"} → queued (one is run at a time)
POST   /api/models/runs/{id}/cancel         stops it (queued: now; running: within seconds)
DELETE /api/models/runs/{id}                it and its files deleted (409 while it runs)
GET    /api/models/runs/{id}/download       everything it wrote and was run on, as a zip;
                                            ?what=csv: its spike counts alone (KCs × odors)
GET    /api/roi_training/download[?stacks=0&datasets=1,2]
                                            a zip of their files where they are on tensor, sent as it is
                                            written, with roi_training.json, and their anatomical stacks
                                            (but with stacks=0)
GET    /api/odors                           the odor table (with each odor's `inchi`,
                                            `vapor_pressure_kpa`, `molar_mass_g_mol`, ...)
GET    /api/odors/status                    the odor sheet, when it was last read, whether it
                                            changed since the last sync
POST   /api/odors/preview                   the sheet (or multipart 'file', a CSV) validated and
                                            diffed against the odor table (`aliases_tab`: whether the
                                            sheet has a tab of aliases, and how many it lists)
POST   /api/odors/apply                     {"fingerprint", "changes", "deletions"}
GET    /api/odors/structure/{cid}           its structure, drawn by RDKit (SVG)
GET    /api/odors/template.csv              config/odor_sheet_template.csv
GET    /api/odors.csv, /api/odors.tex       the odor table as a file (?q= as the Odors tab's
                                            filter; ?lower=1 for abbreviations in lowercase)
POST   /api/headspace                       {"solvent": "paraffin oil" or "water", "model": "henry"
                                            or "raoult" (oil only), "oil_density", "oil_molar_mass"
                                            (oil only; optional), "components": [{"odor_id",
                                            "log10_conc"}, ...]}: the partial pressure (Pa) above
                                            the mixture of each odor, with the properties used,
                                            where they are from and whether measured, and the
                                            steps to it
GET    /api/headspace/panels                the panels of the datasets as mixtures
POST   /api/headspace/dilutions             {"targets": [log10 v/v, ...], "solvent_ml", "neat_ul":
                                            [least, most], "dilution_ul": [least or null, most or
                                            null]}: for each, the µL of its neat chemical, of the
                                            dilutions, and the log10 v/v of each vial
GET    /api/headspace/vcf                   the VCF reference datasets to search, with the names of
                                            their products, categories and groups
POST   /api/headspace/vcf                   {"source", "query", "across_references", "across_products",
                                            "model": null, "henry" or "raoult", "oil_density",
                                            "oil_molar_mass" (optional)}: the matching lines,
                                            one quantity per chemical, the headspace over the samples
                                            (constants and vapor pressures as chemutils finds them,
                                            else the file's, else estimates; where they differ), and
                                            (with a model) the v/v in paraffin oil for it, with how
                                            many are still being looked up
GET    /api/headspace.csv, .tex             a calculation's table as a file: ?solvent=, model=,
                                            oil_density=, oil_molar_mass=,
                                            odors=<odor id>:<log10 conc>,... (calculated again, from
                                            what was looked up for it), units= (for LaTeX), lower=1
GET    /api/reference                       every reference dataset: whether it can be read (why
                                            not), how many of its chemicals are identified
GET    /api/reference/{id}                  one, for the viewer (its chemicals as in the odor table;
                                            of odors as datasets write them, "odor_check")
POST   /api/reference/{id}/download         {"format": "files" | "wide", "rows", "cols", "transpose"} → its
                                            files (zip) or its matrix as shown (CSV), see matrix_download.py
GET    /api/reference/{id}/metacyc/pathway/{frame}    of a MetaCyc bundle's: a pathway, to draw (its
                                            reactions' main and side compounds) and describe
                                            (classes, superpathways, species and their genomes,
                                            summary)
GET    /api/reference/{id}/metacyc/compound/{frame}   a compound or class: identifiers, classes,
                                            pathways (and through classes), reactions
GET    /api/reference/{id}/metacyc/structure/{frame}  its structure from its InChI, as SVG
GET    /api/reference/{id}/metacyc/lca      ?a=, b= (frame IDs) → their pathway LCA distance in its
                                            view's network, and the paths from their LCAs
GET    /api/reference/{id}/metacyc/search   ?q= → pathways and compounds by name or frame ID
GET    /api/reference/{id}/lotus/cell       ?structures= (its row's lotus), name=, kingdom= (its
                                            column's; or organism=) → of a LOTUS bundle's: the
                                            organisms of the taxon the structures are reported in,
                                            each with its papers
GET    /api/admin                           the folders the server may read and write (saved, in
                                            effect since it started, checked), the odor sheet's
                                            link; Landlock, restarts
POST   /api/admin/check                     {"read_dirs", "write_dirs"} → each folder checked
GET    /api/admin/backups                   the backups in the folders it may write, the one being
                                            made, the last one and whether it is current
POST   /api/admin/backups                   {"folder"} → a backup started there (409 if one is being
                                            made, or it may not write there); as from GET
GET    /api/admin/files                     the files the server has read or written in its own
                                            folders (not the repository's), as paths on the server
POST   /api/admin                           {"read_dirs", "write_dirs"} → saved, in effect from
                                            the next restart
POST   /api/admin/odor_sheet                {"url"} (empty to clear it) → saved, in use at once;
                                            the sheet read to check it
POST   /api/admin/odor_case                 {"lowercase_only": bool} → whether new odor names may
                                            only be lowercase, at once
GET    /api/admin/host                      the server's name and IP addresses
GET    /api/admin/panels                    the panels shown renamed, and every panel of the datasets
POST   /api/admin/panels                    {"renames": [{"from", "to"}, ...]}: saved, if allowed
GET    /api/admin/chemutils                 the chemutils installed, what was looked up through
                                            it (how much with an older one than changed how), and
                                            the last re-lookup
POST   /api/admin/chemutils/relookup        {"props": [...]}: look up again (in the background,
                                            not from chemutils' cache) every value of these
POST   /api/admin/restart                   {} : the server stops, for Docker or systemd to start it
                                            again (409 if neither would); {"full": true}: everything
                                            rebuilt and restarted by restart-olfdb, asked of systemd
                                            (409 if nothing takes the request); either 409 with
                                            "jobs" (each "what", "started_at", "ends_at", "then") and
                                            "queued" while jobs it would stop are under way, unless
                                            "stop_jobs": true
GET    /api/admin/restart                   the last full restart's output (data/restart.log): its
                                            last "lines" (30), and "failed": not restarted
GET    /api/admin/jobs                      what a full restart would stop ("jobs", "queued", as
                                            POST /api/admin/restart gives them), for restart-olfdb
DELETE /api/admin/datasets/{id}             the dataset deleted, its folder moved to
                                            data/deleted/<id>/ → {"files": where it went, "orphaned":
                                            its permalink, if any}
GET    /api/admin/permalinks                every permalink, the orphaned last
DELETE /api/admin/permalinks/{name}         an orphaned permalink deleted (409 if it points to one)
POST   /api/admin/references/check          {"path", "chemical_axis", "kind"} → whether it can be
                                            added, read now (a preview) or after a restart (steps);
                                            of odors as datasets write them, "odor_check" (as an
                                            upload's)
POST   /api/admin/references                {"path", "title", "description", "source", "kind",
                                            "chemical_axis", "value_label", "row_label", "col_label"}
                                            → added (its file to the folders it may read, if need be)
PATCH  /api/admin/references/{id}           any of those adding it takes but "path" (e.g. "fields":
                                            a LOTUS bundle's settings, or a file's value field) →
                                            changed, its file read again by them
DELETE /api/admin/references/{id}           its copy deleted (never its file) → {"revoked": the path
                                            taken off the folders it may read, if any; "moved": where
                                            MetaCyc or LOTUS imported for it was moved, if it was
                                            the last of it}
DELETE /api/admin/references                {"ids": [...]} → each deleted as above: {"deleted": [{id,
                                            moved, revoked}], "errors": [{id, error}]}
POST   /api/admin/models                    {"path" (on tensor, from its top), "hidden", "first", "last"
                                            (comma-separated parameters), "skip" (comma-separated
                                            patterns of spike count files that are not models, by
                                            their paths in it)} → the folder added, with what it has (400 if it
                                            has no params.csv; 409 if added already)
PATCH  /api/admin/models/{id}               {"hidden", "first", "last", "skip"}: its lists changed
DELETE /api/admin/models/{id}               forgotten (nothing on tensor touched)
POST   /api/admin/models/baselines          {"experiment" (as /api/models keys it: "<folder id>/<its
                                            folder>"), "row"} → that model chosen as a baseline (404 if
                                            no such model; 409 if it is one already), its files imported
POST   /api/admin/models/baselines/{id}/import  its files imported again from tensor, in place of its
                                            copy (404 if its model is not there any more)
DELETE /api/admin/models/baselines/{id}     a model no longer a baseline (its copy moved to data/deleted/)
POST   /api/admin/models/collections/{key}/import  a collection's files imported from tensor, in place of any
                                            copy (all or none: 404 if one of its models is not there)
GET    /api/admin/metacyc                   MetaCyc imported here: what an upload is to have (each
                                            role's files and what it is, and how they are found:
                                            "how"), the import under way or the last ({"running",
                                            "stage", "label", "log", "error", "added"}), and those kept
                                            (folder, size, their reference datasets)
POST   /api/admin/metacyc                   multipart 'file' (repeatable: the files of the raw folder,
                                            or archives of it), 'mtimes' (JSON: each file's
                                            lastModified, by name), 'version' (else told from them)
                                            → 422 {"errors": what is missing or not as expected, or a
                                            version not theirs}, 409 while one is under way, else
                                            {"job"} (its "label" and "note": how the version was
                                            told): built and added in the background
GET    /api/admin/lotus                     LOTUS imported here, as /api/admin/metacyc
POST   /api/admin/lotus                     multipart 'file' (repeatable: the files of LOTUS/raw,
                                            gzipped or not, named by their paths in it; or archives
                                            of it) → as /api/admin/metacyc
POST   /api/admin/{metacyc|lotus}/tensor/check  {"path"} (from the top of tensor) → {ok, error, path
                                            (normalized), kind: "folder" | "archive", size, n, files:
                                            those of the folder the build reads}
POST   /api/admin/{metacyc|lotus}/tensor    {"path", "version"} → 422 {"errors"} if the path is not
                                            one, 409 while one is under way, else {"job", "source"}:
                                            copied, checked, built and added in the background
```

Matrix payloads carry `values_b64`: little-endian float32, row-major
`(n_units, n_trials)`; `NaN` marks missing cells. A reference dataset's of a matrix most
of whose cells are 0 (MetaCyc's compounds by pathways) carries `values_sparse` instead:
`index_b64` (little-endian uint32: the flat, row-major indices of its other cells) and
`values_b64` (theirs, as above).
