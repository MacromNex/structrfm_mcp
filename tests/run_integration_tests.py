#!/usr/bin/env python3
"""Automated integration test runner for the structRFM MCP server.

Run with the MCP's own Python environment:
    ./env/bin/python tests/run_integration_tests.py
"""

import asyncio
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

MCP_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(MCP_ROOT))

from fastmcp import Client  # noqa: E402
from src.server import mcp  # noqa: E402

SAMPLE_FASTA = str(MCP_ROOT / "examples" / "data" / "sample.fasta")
HOMOLOGY_REFERENCE = str(MCP_ROOT / "examples" / "data" / "homology_reference.fasta")
OUTPUT_DIR = MCP_ROOT / "results" / "mcp_integration_test"
JOB_POLL_INTERVAL_SECONDS = 1
JOB_POLL_MAX_ATTEMPTS = 120  # generous headroom on a loaded host


async def wait_for_job(client: Client, job_id: str) -> dict[str, Any]:
    for _ in range(JOB_POLL_MAX_ATTEMPTS):
        status = await client.call_tool("get_job_status", {"job_id": job_id})
        if status.data["job_status"] in ("completed", "failed", "cancelled"):
            return status.data
        await asyncio.sleep(JOB_POLL_INTERVAL_SECONDS)
    return {"job_status": "timeout"}


async def run_tests() -> dict[str, Any]:
    results: dict[str, Any] = {}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    async with Client(mcp) as client:
        tools = await client.list_tools()
        results["tool_listing"] = {
            "status": "passed" if len(tools) == 19 else "failed",
            "found": len(tools),
            "names": sorted(t.name for t in tools),
        }

        r = await client.call_tool(
            "extract_rna_features",
            {"input_file": SAMPLE_FASTA, "output_dir": str(OUTPUT_DIR / "features")},
        )
        results["sync_tool_extract_rna_features"] = {
            "status": "passed" if r.data.get("status") == "success" else "failed",
            "output": r.data,
        }

        r = await client.call_tool(
            "predict_secondary_structure_zeroshot",
            {"input_file": SAMPLE_FASTA, "output_dir": str(OUTPUT_DIR / "ssp_zeroshot")},
        )
        results["sync_tool_predict_secondary_structure_zeroshot"] = {
            "status": "passed" if r.data.get("status") == "success" else "failed",
            "output": r.data,
        }

        r = await client.call_tool(
            "predict_secondary_structure_finetuned",
            {"input_file": SAMPLE_FASTA, "output_dir": str(OUTPUT_DIR / "ssp_finetuned")},
        )
        results["sync_tool_predict_secondary_structure_finetuned_py38"] = {
            "status": "passed" if r.data.get("status") == "success" else "failed",
            "output": r.data,
        }

        r = await client.call_tool(
            "classify_rna_homology",
            {"query_file": SAMPLE_FASTA, "reference_file": HOMOLOGY_REFERENCE},
        )
        results["sync_tool_classify_rna_homology"] = {
            "status": "passed" if r.data.get("status") == "success" else "failed",
            "output": r.data,
        }

        r = await client.call_tool(
            "classify_ncrna_family", {"input_file": SAMPLE_FASTA}
        )
        results["sync_tool_classify_ncrna_family_smoke_test"] = {
            "status": "passed" if r.data.get("status") == "success" else "failed",
            "output": r.data,
        }

        r = await client.call_tool(
            "extract_rna_features",
            {"input_file": "/nonexistent/file.fasta", "output_dir": str(OUTPUT_DIR / "error")},
        )
        results["sync_tool_error_handling"] = {
            "status": "passed" if r.data.get("status") == "error" else "failed",
            "output": r.data,
        }

        submit = await client.call_tool(
            "submit_ires_classification",
            {"input_file": SAMPLE_FASTA, "job_name": "integration_test"},
        )
        job_id = submit.data["job_id"]
        final_status = await wait_for_job(client, job_id)
        result = await client.call_tool("get_job_result", {"job_id": job_id})
        log = await client.call_tool("get_job_log", {"job_id": job_id, "tail": 20})
        results["submit_workflow"] = {
            "status": "passed" if final_status.get("job_status") == "completed" else "failed",
            "final_status": final_status,
            "result": result.data,
            "log_lines": len(log.data.get("lines", [])),
        }

        jobs = await client.call_tool("list_jobs", {})
        results["job_listing"] = {
            "status": "passed" if jobs.data.get("status") == "success" else "failed",
            "output": jobs.data,
        }

        r = await client.call_tool("get_job_status", {"job_id": "not-a-real-job"})
        results["unknown_job_id_handling"] = {
            "status": "passed" if r.data.get("status") == "error" else "failed",
            "output": r.data,
        }

    return results


def main() -> int:
    results = asyncio.run(run_tests())

    total = len(results)
    passed = sum(1 for t in results.values() if t["status"] == "passed")
    summary = {
        "test_date": datetime.now().isoformat(),
        "server_path": str(MCP_ROOT / "src" / "server.py"),
        "tests": results,
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": f"{passed / total * 100:.1f}%" if total else "N/A",
        },
    }

    report = json.dumps(summary, indent=2, default=str)
    print(report)

    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    shutil.rmtree(MCP_ROOT / "jobs", ignore_errors=True)

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
