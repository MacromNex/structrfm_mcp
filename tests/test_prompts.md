# structRFM MCP — Manual Test Prompts

For use in a live Claude Code or Gemini CLI session with the `structrfm`
server registered (see README.md "Running the MCP server"). All paths are
relative to `tool-mcps/structrfm_mcp`; pass absolute paths if your session's
working directory differs (see "Path containment" in README.md).

## Tool Discovery

1. "What tools are available from structrfm? List them with their descriptions."
2. "Explain how to use the `predict_secondary_structure_finetuned` tool, including all parameters."

## Sync Tools

3. "Use `extract_rna_features` with input_file='examples/data/sample.fasta' and output_dir='results/test_features'."
4. "Run `predict_secondary_structure_zeroshot` on examples/data/sample.fasta, output_dir='results/test_ssp', with layer=-1 and threshold=0.5."
5. "Predict the fine-tuned secondary structure for examples/data/sample.fasta, output_dir='results/test_ssp_ft', format='dbn'."
6. "Classify the sequences in examples/data/sample.fasta against the reference families in examples/data/homology_reference.fasta."
7. "Try running extract_rna_features with input_file='/nonexistent/file.fasta' — what error do I get?"

## Submit API (job lifecycle)

8. "Submit an IRES classification job for examples/data/sample.fasta."
9. "Check the status of job `<job_id>` from the previous step."
10. "Once that job is done, get its result."
11. "Show me the last 20 lines of logs for job `<job_id>`."
12. "List all submitted jobs and their current status."
13. "Submit a feature extraction job, then cancel it immediately — confirm it's marked cancelled, not failed."

## Smoke-test tools (no fine-tuned head installed)

14. "Classify examples/data/sample.fasta into an ncRNA family with `classify_ncrna_family` — note that `head_finetuned` will be false since no fine-tuned head is installed."
15. "Run splice site prediction and IRES classification on examples/data/sample.fasta and compare their `head_finetuned` flags."

## End-to-End Scenario

16. "For examples/data/sample.fasta: first extract its structRFM features, then predict its zero-shot secondary structure, and summarize both results."

## Dual-interpreter check

17. "Confirm `predict_secondary_structure_finetuned` runs correctly — this is the one tool that must execute under the legacy Python 3.8 environment (`env_py3.8`) rather than the main `env`."
