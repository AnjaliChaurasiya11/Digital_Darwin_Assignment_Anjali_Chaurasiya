# Section A · Saathi Mart support agents

The command-line application accepts English and Hinglish support cases. An LLM plans delegations and requests tools. The host validates actions and uses three subprocesses running the official Model Context Protocol Python SDK over stdio. Refund calculations and eligibility checks use verified CRM evidence and `Decimal`.

## Setup

Use Python 3.11 and GNU Make for the evaluation command. On Windows, a GNU Make installation such as MSYS2 works with the native Python 3.11 executable. Install `make` in an [MSYS2](https://www.msys2.org/) terminal with `pacman -S make` and use its shell or add the matching bin directory to PATH. On Linux and macOS, use the system package manager or tools installation.

```sh
cd section_a
python -m venv .venv
# Activate .venv (on PowerShell use .venv\Scripts\Activate.ps1).
python -m pip install -r requirements.txt
```

Set the values shown in `.env.example` in your environment or a local `.env`. Use an OpenAI-compatible API base such as `http://127.0.0.1:11434/v1` for a local Ollama instance. Set `LLM_MODEL` to a model already available at the endpoint. Supply `LLM_API_KEY` only if your server requires it. Paths in `DATA_DB` and `DOCS_DIR` override the included SQLite database and KB. A default case supplies current IST when `input.as_of` is missing.

```sh
python -m app.run --input cases.jsonl --output out/
make eval
python -m unittest discover -s tests -v
```

If `cases.jsonl` is absent in the working directory, the literal example command loads the bundled `data/cases.jsonl`. A different input path is read directly. Each input line has a `case_id` and `input` with `text` and optional `as_of`. Review `out/results.jsonl` and individual files under `out/traces/`. `make eval` uses the bundled gold cases and writes metrics to `eval/results.json`. It records per-case results and traces in the same folder. Its failure fixture directs only the marked case to a real CRM MCP process configured with a nonexistent read-only DB.

Agents select tools from discovered schemas. The orchestrator shares an evidence ledger per case and reserves each actual LLM HTTP request against the maximum of ten, including explicit retries. Tool calls do not use LLM budget. Model action validation restricts tool arguments to advertised schemas, case IDs and verified facts where applicable. Cache or reuse of one case’s evidence in another case is unnecessary. [MCP Python SDK](https://py.sdk.modelcontextprotocol.io/)

## Refund interpretation

Percent and currency calculations use order-wide proportional coupon allocation and round the final eligible amount to the nearest paise, half up. The customer’s requested figure is complaint context. Eligible gross item value is the sum of eligible units before discounts. **The ₹5,000 escalation test uses the verified net refund amount** after proportional coupon and a delivery fee when all ordered units qualify. It triggers strictly above ₹5,000. Three or more refunds in the prior interval `[as_of - 30 days, as_of)` also trigger escalation, including across orders. Gold validity is inclusive and escalation takes precedence over immediate wallet treatment.

Eligibility is inclusive to 48 hours for perishables and seven days for other items. A missing, invalid or future delivery time leaves eligibility unverifiable. If an order has a previous refund and item or fee detail is unavailable, the agent abstains from an exact current amount. A confirmed escalation uses P1. Verified money due without escalation uses P2. Information-only answers use P3. Unresolved cases use false and null in the required fields and distinguish uncertainty through status and reply. Existing recorded refund status remains separate from a new refund amount.

## Evaluation

Answer accuracy checks status, category, priority, eligibility and amount exactly. Correct abstentions count how many expected abstentions the model identified. Required-agent and tool-choice accuracy score a case when the required set is contained in the actual trace, allowing alternate evidence paths and legitimate extra steps. Citation accuracy scores case-level required evidence coverage using the exact citation identifiers. The runner accepts citations over real case-local retrieved evidence. The additional citation-coverage field reports required identifiers found divided by required identifiers. All answer and trace metrics are evaluated on the same 20 fixtures.

Rebuild the bundled synthetic SQLite snapshot and Markdown knowledge base with `python scripts/generate_data.py`. Date-sensitive examples use timestamps fixed by the dataset generator.

The accepted local Qwen run scored **19/20 answers**, **20/20 sub-agent selections**, **18/20 tool selections**, **19/20 citations**, and **2/2 expected abstentions**. The highest case used seven model requests. See [results](eval/results.json) and the corresponding traces. CASE-014 lacked a customer lookup and asked for clarification where an escalation was expected. CASE-016 answered correctly using `orders_list` and `refunds_list`, while the fixture required `order_get`.

### Local model selection

Seven short probes covered English and Hinglish, JSON form, multiple arguments, clarification and abstention. In this probe, `qwen2.5:7b` produced valid JSON in 7/7 and the correct action and arguments in 6/7. `llama3.2:latest` produced valid JSON in 4/7 and the correct action and arguments in 3/7. Qwen occupied approximately 4,097 MiB VRAM loaded and completed warm probes in 1.83–7.07 seconds. Llama occupied 2,535 MiB and completed warm probes in 0.37–1.23 seconds. Cold first probes took 111 and 61 seconds, respectively, on the inspected RTX 4050. The local evaluation uses Qwen based on action accuracy. These are probe results with short prompts and a 128-token limit. The full agent trace latency is workload-dependent. Re-run with `python scripts/benchmark_ollama.py --out benchmark.json qwen2.5:7b llama3.2:latest`.
