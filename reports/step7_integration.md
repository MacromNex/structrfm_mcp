# Step 7: Integration Test Results

## Test Information

- **Test Date**: 2026-11-30
- **Server Name**: `structrfm`
- **Server Path**: `src/server.py` (19 tools)
- **Environment**: `./env` (Python 3.10), `./env_py3.8` for the fine-tuned SSP tool

## Test Results Summary

| Test Category | Status | Notes |
|---|---|---|
| Pre-flight validation | Passed | `py_compile`, import, `list_tools()` all pass; 19 tools enumerated |
| Claude Code installation | Passed | `claude mcp add structrfm -- env/bin/python src/server.py`; `claude mcp list` shows `✔ Connected` |
| Gemini CLI installation | Passed | Added `structrfm` entry to `~/.gemini/settings.json`; `gemini mcp list` shows `✔ Connected` |
| Automated integration tests | Passed | 10/10 (100%), via `tests/run_integration_tests.py` |
| Sync tools | Passed | 5 of 7 use cases exercised directly (incl. the `env_py3.8` fine-tuned SSP path); all complete in a few seconds |
| Submit API (submit → status → result → log) | Passed | Full lifecycle verified on `submit_ires_classification` |
| Job management | Passed | `list_jobs`, unknown-job-id handling verified |
| Error handling | Passed | Invalid input path returns `"status": "error"` with the real subprocess traceback in `log_tail` |
| Bug fixes needed this step | None | Both bugs found in Step 6 (job manager `error` field, atomic metadata writes) were already fixed before this step; no new issues surfaced |

## Detailed Results

### Pre-flight Validation

```
python -m py_compile src/server.py          -> OK
python -c "from src.server import mcp"      -> Server imports OK
mcp.list_tools() (async)                    -> 19 tools
```

### Claude Code Installation

```
claude mcp add structrfm -- /abs/path/env/bin/python /abs/path/src/server.py
claude mcp list
  structrfm: /abs/path/env/bin/python /abs/path/src/server.py - ✔ Connected
```

The README's registration snippet previously omitted the `--` argument
separator; corrected during this step to match the command verified above.

### Gemini CLI Installation

Added a `structrfm` entry to `~/.gemini/settings.json` (same `command`/`args`/
`PYTHONPATH` shape as the sibling `DetectRepeats-MCP-Server` entry already
present there).

```
gemini mcp list
  ✓ structrfm: /abs/path/env/bin/python /abs/path/src/server.py (stdio) - Connected
```

(Four unrelated, pre-existing entries in that file — `pdb`, `rosetta`,
`cycpep-highfold3`, `cycpep-highfold` — show `✗ Disconnected`; out of scope
for this MCP.)

### Automated Integration Tests (`tests/run_integration_tests.py`)

In-process `fastmcp.Client` run against the live server object (same pattern
used by `detectrepeats_mcp/tests/run_integration_tests.py`). Two consecutive
runs, both 10/10:

| Test | Result |
|---|---|
| `tool_listing` | 19/19 tools found |
| `extract_rna_features` (sync) | `status: success` |
| `predict_secondary_structure_zeroshot` (sync) | `status: success` |
| `predict_secondary_structure_finetuned` (sync, `env_py3.8`) | `status: success` |
| `classify_rna_homology` (sync) | `status: success` |
| `classify_ncrna_family` (sync, smoke test) | `status: success`, `head_finetuned: false` as documented |
| Sync error handling (`/nonexistent/file.fasta`) | `status: error`, real traceback in `log_tail` |
| `submit_ires_classification` → poll → `get_job_result` → `get_job_log` | job reached `completed`, result payload matches the sync tool's shape |
| `list_jobs` | returns all 7 jobs submitted during the run, most recent first |
| Unknown job id (`get_job_status`) | `{"status": "error", "error": "Unknown job: ..."}` |

Test artifacts (`jobs/`, `results/mcp_integration_test/`) are removed by the
test runner itself at the end of every run.

### Manual Test Prompts

Documented in `tests/test_prompts.md` — 17 prompts covering tool discovery,
all sync tools, submit/status/result/log/cancel lifecycle, the two
smoke-test-only classifiers, an end-to-end two-tool scenario, and an
explicit check of the Python-3.8 dual-interpreter path. Intended for a live
Claude Code or Gemini CLI chat session (not run by this report, since a
freshly-registered MCP server only becomes reachable as chat tools in a new
client session).

## Issues Found & Fixed

None new. The two bugs identified and fixed in Step 6
(`reports/step6_mcp_tools.md`) — the job manager's `error`-field
`setdefault` no-op on non-zero exit, and non-atomic metadata writes — were
verified still fixed; no regressions surfaced across two full automated
test runs.

### Documentation fix

- **Description**: README's Claude Code registration command omitted the
  `--` argument separator used by the command actually verified to work.
- **Severity**: Low (docs only)
- **Fix Applied**: Added `--`; also added the missing Gemini CLI
  registration snippet, a "Integration testing" subsection, and `tests/` to
  the directory tree.
- **File Modified**: `README.md`
- **Verified**: Yes — the corrected command was the one used to register
  the server in this step.

## Summary

| Metric | Value |
|---|---|
| Total automated tests | 10 |
| Passed | 10 |
| Failed | 0 |
| Pass Rate | 100% |
| Claude Code registered | Yes |
| Gemini CLI registered | Yes |
| Ready for production | Yes |
