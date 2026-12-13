# Navarasa Collection and Annotation App

This is a local Streamlit tool for preparing a Bharatanatyam Navarasa pilot
dataset. It is separate from the React frontend and FastAPI backend. It does
not make model predictions or train models.

## What it stores

- SQLite metadata and append-only annotation history.
- Images as byte-identical copies in a workspace `originals` directory.
- Consent status and pseudonymous consent-record references in a separate
  SQLite table. Signed forms and identity/contact keys belong elsewhere.
- QA and training exports under the workspace `exports` directory.

Workspaces default to
`%LOCALAPPDATA%\BharatanatyamNavarasa\workspaces`. Set
`NAVARASA_WORKSPACE_ROOT` to use another private local directory. Run the app
with its server bound to `127.0.0.1`; do not expose it on a network or use
Streamlit sharing for identifiable research images. Streamlit usage statistics
are disabled in the run command below. The app does not encrypt data at rest;
use an access-controlled Windows account and encrypted storage such as
BitLocker, and account for any backups or folder synchronization.

## Windows Command Prompt setup

Run these commands from the repository root. Python 3.10 or newer is required.

```cmd
py -3.13 -m venv ml\collection_app\.venv
call ml\collection_app\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r ml\collection_app\requirements.txt
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
python -m streamlit run ml\collection_app\app.py --server.address 127.0.0.1 --browser.gatherUsageStats false --client.toolbarMode minimal
```

Open the local URL printed by Streamlit. The default is
`http://127.0.0.1:8501`.

To select a private workspace directory before starting Streamlit:

```cmd
set "NAVARASA_WORKSPACE_ROOT=D:\PrivateResearch\NavarasaWorkspaces"
```

## Suggested first-use walkthrough

1. Create a workspace with a non-identifying project name.
2. Use a few consent-cleared images for a smoke test. Never import images while
   consent is pending or restricted.
3. Assign generated pseudonymous performer/session IDs or enter existing
   pseudonymous codes. Keep any re-identification key outside this app.
4. Import images, inspect the Dashboard, and annotate one image at a time.
   `Reviewed independently`, `Needs expert review`, `Adjudicated`, and
   `Rejected / unusable` are the UI labels for the corresponding schema states.
5. Use the Review queue for items requiring expert review. Ambiguous samples
   remain recorded and are not silently relabelled or discarded.
6. Create a QA export for consented internal review. A training-eligible export
   additionally requires `approved_internal_and_features` consent, an
   adjudicated label, final expert review, and no ambiguity/exclusion flag.
7. Run the existing validator on the exported copy from Validation results.
   Errors and warnings are shown as reported; the application does not fix them.

Exported image files are byte-identical copies. The source copy in `originals`
is not changed. Copies can retain embedded EXIF/device metadata, so keep them
private and review metadata before any approved sharing.

## Consent, exclusion, and withdrawal

The app stores a consent status and an optional pseudonymous record reference;
it does not store signed forms or personal contact information. `approved_internal`
allows internal QA export only. `approved_internal_and_features` is required for
training-eligible export. Pending, restricted, and withdrawn samples are not
exported. Excluded and ambiguous samples are also withheld from training export.

The explicit withdrawal action removes the app-owned image copy and annotation
history, clears linked performer/session metadata, and leaves a minimal
random-ID withdrawal tombstone. It cannot remove the user's original upload,
external backups, synced copies, or copies already downloaded; follow the
project's deletion process for those locations too.

## Tests

```cmd
python -m unittest discover -s ml\collection_app\tests -v
```

Tests create small temporary image fixtures and remove them when finished.
