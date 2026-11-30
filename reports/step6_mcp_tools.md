# Step 6: MCP Server and Tools

## Server

`src/server.py` — FastMCP server named `structRFM`, 19 tools.
`src/jobs/manager.py` — background job manager with durable per-job
metadata, logs and results under `jobs/<job_id>/`, adapted from the
`trrosettarna2_mcp` template (atomic metadata writes, cancel-request race
fix, restart recovery) with one addition: every `submit_job`/`run_sync` call
threads a `python_exe` override down to the subprocess, so one script can
run under a different interpreter than the rest (see below).

## Scripts wrapped

All seven Step 5 scripts are wrapped as-is (none needed changes for MCP
use); each already accepts `--result-json` / the `STRUCTRFM_RESULT_PATH`
env var and is a single subprocess-able unit (see
`scripts/README.md`). The job manager sets `STRUCTRFM_RESULT_PATH` for every
job rather than passing `--result-json` as an explicit CLI flag.

| Script | Environment | Sync tool | Submit tool |
|---|---|---|---|
| `extract_rna_features.py` | `env` | `extract_rna_features` | `submit_rna_feature_extraction` |
| `predict_secondary_structure_zeroshot.py` | `env` | `predict_secondary_structure_zeroshot` | `submit_secondary_structure_zeroshot` |
| `predict_secondary_structure_finetuned.py` | `env_py3.8` | `predict_secondary_structure_finetuned` | `submit_secondary_structure_finetuned` |
| `classify_rna_homology.py` | `env` | `classify_rna_homology` | `submit_rna_homology_classification` |
| `classify_ncrna_family.py` | `env` | `classify_ncrna_family` | `submit_ncrna_family_classification` |
| `predict_splice_sites.py` | `env` | `predict_splice_sites` | `submit_splice_site_prediction` |
| `classify_ires.py` | `env` | `classify_ires` | `submit_ires_classification` |

Plus `get_job_status`, `get_job_result`, `get_job_log`, `cancel_job`,
`list_jobs` (job management, 5 tools) — 7 + 7 + 5 = 19.

## API type: sync, not submit-only

All seven use cases were verified end-to-end in 4-6s against the demo
sequences (`reports/step4_execution.md`); this is small-model, single/few-
sequence inference, not a structure-search or folding pipeline. Every tool
therefore has both a synchronous form (blocks, 600s ceiling — the <10 min
boundary the task brief draws between sync and submit) and a `submit_*`
form for longer FASTA batches or GPU contention. There is no separate
"batch of files" tool: every script already accepts a multi-sequence FASTA
as `--input`, so processing many sequences in one call needs no additional
API surface.

## Two environments, one job manager

`predict_secondary_structure_finetuned` is the one script that must run
under `./env_py3.8` (its SSP head imports a compiled Python-3.8 extension,
see `scripts/README.md`). Both its sync and submit tool wrappers pass
`python_exe=PY38_INTERPRETER` through to `job_manager.run_sync`/
`submit_job`; every other tool uses the manager's default
(`env/bin/python`). This is simpler than the alternative of running two
separate job-manager processes.

## Pipeline gap this step repaired: `./env` was missing transitive deps

Running every script through the job manager (which exports
`PYTHONNOUSERSITE=1`, as the sibling MCPs do, so the install cannot
silently depend on the ~500 unrelated packages in this machine's
`~/.local/lib/python3.10/site-packages`) surfaced that `./env` was in fact
shadowed by the user site for four packages: `mpmath` (sympy's own
dependency, pulled in by `torch`/`transformers`), `joblib` +
`threadpoolctl` (used by `transformers.data.data_collator`), `pyarrow` +
`aiohttp` (used by `datasets`). Step 3/5's installs had succeeded without
`PYTHONNOUSERSITE=1`, so pip silently treated the user-site copies as
satisfying the requirement and never installed them into `./env`. Fixed
with:

```bash
PYTHONNOUSERSITE=1 env/bin/pip install --no-user \
    "mpmath==1.3.0" joblib threadpoolctl pyarrow aiohttp
```

(`mpmath` pinned to `1.3.0` — the first `pip install mpmath` pulled `1.4.1`,
which conflicts with `sympy==1.13.1`'s own `mpmath<1.4` requirement.)

Re-verified afterward: `PYTHONNOUSERSITE=1 env/bin/python -c "from
structRFM.infer import structRFM_infer"` succeeds in full isolation, and all
seven scripts were re-run through `job_manager.run_sync`/`submit_job` with
`examples/data/sample.fasta` (+ `homology_reference.fasta`), producing
output byte-identical to Step 4/5 (same dot-bracket strings, same predicted
family/similarity, same feature shapes). `./env_py3.8` already had all four
packages correctly installed and needed no change.

This is now folded into the "Installation" section of the top-level
`README.md` so a fresh install does not hit it.

## Bug found and fixed in the job manager

`_run_job`'s non-zero-exit-code branch used
`metadata.setdefault("error", f"Process exited with code {returncode}")`.
`submit_job` always pre-populates `metadata["error"] = None`, so the key
already exists and `setdefault` is a no-op — every job that failed via a
plain non-zero exit code (as opposed to an exception caught by the
`except Exception` block, or a timeout) got `"error": null` in its metadata
and in `get_job_result`'s payload, with the real reason visible only in
`log_tail`. This is present verbatim in `trrosettarna2_mcp`'s manager.py
(the template this one was adapted from) and likely in the other MCPs
sharing it. Fixed here with an explicit `if not metadata.get("error")`
check; confirmed with a rejected-path test
(`input=/etc/passwd` → `"error": "Process exited with code 1"`, previously
`"error": null`).

## Verification

- All 19 tools enumerate correctly via `FastMCP.list_tools()`.
- All 7 sync tools run end-to-end against the demo data with output
  matching Step 4/5 exactly (see above).
- Submit → poll (`get_job_status`) → `get_job_result` → `list_jobs` cycle
  verified on `classify_ires`.
- Error paths: unknown job id (`Unknown job: <id>`), invalid job id
  (`../../etc` → `Invalid job id`), and an out-of-root input path
  (`/etc/passwd` → containment `ValueError`, job marked `failed` with a
  populated `error` field) all behave as expected.
- Job test artifacts (`jobs/*`, `results/mcp_smoke_*`) were removed after
  verification; `jobs/` is created fresh by the job manager at first use.

## Design notes

- **No mock mode.** Every tool runs the real model, matching the
  `trrosettarna2_mcp` convention.
- **Script-level containment.** Inputs/outputs are validated with
  `resolve_allowed_path`/`resolve_allowed_directory` from
  `scripts/lib/path_utils.py` (widen with `STRUCTRFM_ALLOWED_ROOTS`).
- **`head_finetuned` is surfaced, not hidden.** `classify_ncrna_family`,
  `predict_splice_sites` and `classify_ires` run as smoke tests (randomly
  initialized head) without a fine-tuned `--checkpoint`; this is called out
  in each tool's docstring so a caller doesn't mistake a smoke-test
  prediction for a real one.
