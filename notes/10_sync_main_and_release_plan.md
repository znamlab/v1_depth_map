# Release of the revised analysis: what is left

**Updated:** 2026-12-03. The release is tagged and pushed; only the items in §2 remain. The
full sync plan (Phases 1–3, commit classification, cherry-pick log) is in git history
(`4cc611e`, `2cc90f3`). The lasting facts are
in `notes/02_processing_fits.md` §9 (refits, frame matching) and in `CLAUDE.md` § Release
branch (branch rules, package content).

Everything in §2 is done except publishing on figshare (on hold). Delete this note when
the item is published, or now if the publish no longer needs tracking.

## 1. State

- **`release/paper`**: `3737fd1`, pushed, level with origin. Tag **`v3.0.1`** (on origin)
  points to it; `v3.0.0` stays on `2c56e28`. The package README and the figshare
  description cite `v3.0.1`.
- **`main`**: origin at `c11c8ed`; local `f613707` (new manuscript title) not pushed.
  `README.md` is identical to the release's (synced 3 Dec: run times, no frame-matching
  caveat).
- **`cottage_analysis`**: `reviews` at `de77258`, pushed; pinned by the release.
- **Data package** on NEMO,
  `/nemo/lab/znamenskiyp/home/shared/published_data/v1_depth_map/science_resubmission`:
  `processed/` rebuilt 30 Nov, `analysis/` refilled from the validation run (30 Nov) and its
  figures redrawn with the final code (1 Dec), manifests and `README.md` updated 1 Dec. `raw/` unchanged since 20 Nov.
- **Figshare** item 27135029: the split upload (`science_resubmission_upload_split`, 22 files:
  `raw.zip`, `analysis.zip`, 12 `processed_<mouse>.zip` + `processed_shared.zip`, manifests,
  `ARCHIVES.md5`, `README.md`, `offline_database.json`, `config_template.yml`) was processed
  by figshare (FTP `processed_files_log.txt`): `raw.zip`, `MANIFEST_raw.tsv` and
  `config_template.yml` unchanged since the 23 Nov upload, the rest on 1 Dec 11:40–13:04
  (`README.md` re-sent at 13:01, identical to the package copy). The item has no public version (public API: no versions).

## 2. Still to do

1. ~~Figshare file list~~ cleaned by the user (3 Dec). **Publishing is on hold** (user
   decision, 3 Dec): the item stays private for now. The staging folders are deleted, so a
   changed file would have to be rebuilt from the package before re-uploading.
2. ~~Overleaf~~ done (user, 3 Dec).
3. ~~Untracked `FIGSHARE_DESCRIPTION.md`, `PACKAGE_README.md`~~ deleted (3 Dec; the package
   README is on NEMO and figshare, the description on figshare).
4. ~~Clean up~~ done (3 Dec). Kept on NEMO, as the only copies: the row-matched gratings
   backup and the old Fig S7 traces (`notes/02` §9, backups table).

Already removed: locally the release worktree, the `main-pre-sync` branch (contained in
`origin/main`), `analysis_release/`, `analysis_removed_20261129/`, `agent_cache/notes_backup/`;
on NEMO `science_resubmission_upload/` and `science_resubmission_upload_split/` (3 Dec) and
`~/data_package_build_202611/` (build scripts, validation run, `removed_from_package/`,
`row_matching_rerun_202611/`) and the November run folders in `slurm_jobs/` (3 Dec).
