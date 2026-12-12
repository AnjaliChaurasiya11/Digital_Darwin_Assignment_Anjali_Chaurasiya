# Section C sizing and operating assumptions

All figures are design estimates for Brahmaputra Logistics. Benchmark using the actual policy corpus and the selected Mumbai service account before launch. Unit prices are USD unless specified. The model covers recurring infrastructure and managed inference. It assumes the three-person implementation team and existing connectivity and SSO are funded separately.

## Documents and retention

| Quantity | Calculation | Estimate |
|---|---|---:|
| Active pages | 50,000 documents × 12 pages | 600,000 |
| Scanned Hindi pages | 600,000 × 15%, assuming the same mean length | 90,000 |
| Changed documents/month | 50,000 × 8% | 4,000 |
| Changed pages/month | 4,000 × 12 | 48,000 |
| Incremental OCR/month | 48,000 × 15% | 7,200 pages |
| Indexed chunks | 600,000 pages × 2 chunks/page × (1 + 12 × 0.08) | 2,352,000 |
| Monthly embedding tokens | 48,000 × 2 × 300 tokens | 28.8M |
| Initial embedding tokens | 600,000 × 2 × 300 tokens, excluding legacy backfill | 360M |
| Raw vector storage | 2.352M × 768 dimensions × 4 bytes | 7.23 GB |
| Chunk text and metadata | 2.352M × 3 KB | 7.06 GB |
| Online index | (7.23 + 7.06) × 2 engine allowance × 2 primary/replica copies | 57.2 GB |
| Reindex peak | Existing index plus rebuilt index | 114.3 GB |
| PDF version storage | (50,000 + 12 × 4,000) × 2 MB | 196 GB per region |
| India-region object storage allowance | Approx. 392 GB PDF copies across Mumbai and Hyderabad plus snapshots and margin | 600 GB |

Sizes use decimal GB. The online estimate includes 12 months of changed versions, held as searchable effective-date intervals. Preserve older originals and metadata in a colder tier under company policy. Support an older effective date by querying an authorized archive when available, or state that evidence for the date is unavailable. Uncertain old dates receive the same version and access validation. Measure PDF sizes, pages, tokens and archive needs on a sample before committing storage.

Process digitally readable PDFs with a text parser. Detect scanned pages, normalize orientation and deskew, then OCR with Tesseract Hindi and English models in India. An owner reviews low-confidence dates, amounts, eligibility thresholds and tables. Chunks keep policy/version IDs, source page, bounding region when available and an extraction checksum. Embeddings use the 768-dimensional multilingual E5 model. Preserve lexical text and document structure separately.

If one CPU core averages 2 seconds per OCR page, 7,200 pages need about 4 core-hours monthly and the initial 90,000 need about 50 core-hours. At an illustrative E5 worker throughput of 1,000 tokens/s, embeddings need 8 worker-hours monthly and 100 worker-hours initially. These rates are assumptions. A 50 worker-hours/month allowance gives room for slow OCR, validation and reprocessing. At $0.1785/hour, an illustrative 120-hour initial worker run is about ₹2,035 before overhead, taxes or manual validation.

## Access and policy versions

- Keep one immutable source PDF and content checksum for each policy/version pair. Store approved dates and ACLs in a canonical registry and project them onto all derived chunks. Use `effective_from <= requested_IST_date < effective_to`, with a null end treated as open-ended. Alert content owners and halt publication for overlapping approved versions within a policy and audience.
- Resolve current grade and department from verified SSO and the canonical employee directory. Apply allowed department and permitted grade conjunctively for a matching grant, with explicit deny overriding a grant. Missing attributes, unavailable current ACLs and registry/index ACL mismatches prevent document access. A historical policy date selects the version of the policy, while access uses the employee's current entitlement to that historical version.
- Always use identical authorized version predicates inside lexical and native filtered vector queries. Rerank only filtered candidates. Recheck canonical version and ACL before snippets enter model context, when emitting citations and at controlled document download. Never make the S3 object directly public. Signed links target an authenticated application route that rechecks the bounded object and page on open.
- Key any retrieval cache by policy-manifest revision, entitlement fingerprint and effective date. Limit its lifetime and invalidate on ACL changes. Run denied-user tests across search, returned metadata, stale caches and file opens. Independently test boundary dates and answerability.
- For privacy, provision compute, object stores, keys, model runtime, backups and observability in the two India regions. Use allowlisted regional service endpoints and deny general egress for workloads with access to policy content. Confirm no body logging, no cross-country backup target and retention mode none before pilot traffic. If the provider cannot prove the model/account supports these controls, use the authorized extractive path while evaluating a compliant alternative.

## Traffic and latency

- 9,000 × 30 = 270,000 questions per month. Average arrival rate across a full day is 0.104 QPS. Use 5 QPS for capacity.
- 1,800 input tokens = about 550 for instructions, query and metadata plus 5 × 250 evidence tokens. 128 output tokens covers short answers and citation anchors. Monthly quantities are 486M input, 34.56M output, 520.56M total. Retrieval and embedding work is separate.
- At peak, expect 300 RPM, 540,000 input TPM, 38,400 generated output TPM and 640 output tokens/s. Use a 40-request concurrency target based on 5 requests/s × 8 s and provision at least 60 in-flight slots to support the 7.5 QPS stress test. Set an explicit model response cap of 128 tokens, and test genuine p95 service levels end to end.
- Working per-stage allocation in seconds is 0.20 gateway/SSO/ABAC, 0.55 query embedding and filtered hybrid search, 0.30 reranking/authorization/context assembly, 1.25 model queueing and first token, and 0.20 first complete evidence-checked sentence streaming overhead. Total 2.50 seconds to first visible answer words. Budget a further 5.00 seconds for remaining decode and 0.50 seconds for validation and completion, totaling 8.00 seconds. Target at least 26 tokens/s per stream for 128 tokens over 5.00 seconds. Stage budgets are engineering targets. The load test calculates actual end-to-end p95 directly.

## Monthly budget

Use ₹95/USD as a planning assumption. Use 730 hours/month for always-on compute. Add 20% contingency and a planning allowance of 18% for tax. Reserved rates, discounts and tax treatment require commercial confirmation. The document’s operating target includes these allowances.

| Cost driver | Unit rates, quantities and calculation | Estimate INR/month |
|---|---|---:|
| Bedrock Gemma 3 12B standard, Mumbai | 486 × $0.11 + 34.56 × $0.34 = $65.2104 | 6,195 |
| Hybrid index | 3 × m7i.2xlarge × 730 h × $0.4242/h × ₹95 | 88,255 |
| API and metadata | (2 × c7i.large × $0.0893 + 2 × m7i.xlarge × $0.2121)/h × 730 h × ₹95 | 41,804 |
| OCR and embeddings | 50 h × c7i.xlarge × $0.1785/h × ₹95 | 848 |
| EBS, snapshots, versioned S3 | 600 GB EBS × $0.10/GB-month + 600 GB S3 × $0.03/GB-month + $15 requests/snapshots allowance | 8,835 |
| Private networking, ALB, moderate transfer | Planning allocation for Mumbai ALB, interface endpoints, regional replication and network | 12,000 |
| Observability, backup/restore and Hyderabad standby | Planning allocation for short-retention logs, metrics, budget alarms, cross-region replication controls and a limited-capacity extractive standby | 18,000 |
| **Subtotal** | Unrounded total ₹175,936.853 | **175,937** |
| **Budget with contingency and tax provision** | Unrounded subtotal × 1.20 × 1.18 | **249,127** |
| **Margin against ₹300,000 cap** | ₹300,000 − ₹249,127 | **50,873** |

Managed inference is about ₹6,200/month before allowances. For comparison, two Mumbai g5.xlarge A10G replicas at about $1.208/h × 2 × 730 × ₹95 are approximately ₹167,550/month for model compute alone. This would bring the planned total to about ₹4.78 lakh/month after applying the same contingency and tax assumptions. It still needs an actual throughput benchmark. Managed inference uses standard token pricing and the in-region Mumbai model API. Account-level quotas and actual latency still require verification. If token use doubles, the planned total rises by about ₹8,800 after allowances.

The first ingestion project, staffing and purchase of any private circuit are outside recurring model costs. Retention growth, higher transfer, more replicas or a different model require recalculating the budget and revisiting the launch gate.
