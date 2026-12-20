---
title: "What Makes an Enterprise AI Agent Platform Work?"
permalink: /posts/enterprise-ai-agent-platform/
date: 2026-12-19
last_modified_at: 2026-12-19
eyebrow: "FIELD NOTE / ENTERPRISE AGENTS"
dek: "A practical design for local agents built around permissions, trustworthy knowledge, and continuous evaluation."
read_time: true
comments: false
share: false
related: false
---

When I think about an AI assistant for employees, the hardest question is often where the company keeps its knowledge. A model can understand a question and still fail because the answer lives in an inaccessible attachment or a decision exists only in a colleague's memory.

I would build the platform around four things: identity and permissions, reliable knowledge, an orchestrator that can inspect its work, and evaluation that runs continuously. Slack can be the first place employees meet the system. A local chat or coding interface can use the same services.

This is a design note based on practical observations. The architecture below is a proposal; it does not describe a verified deployment or a controlled model comparison.

![Proposed request path from chat through identity, orchestration and a gateway to knowledge sources]({{ '/assets/images/posts/enterprise-ai-agent-platform/architecture.svg' | relative_url }})
*The employee's identity should travel with the request so each source can enforce access.*

## Start with the employee's question

Imagine someone asks, in Korean, “이날 이후 경영계획 숫자 어디에 있어?” The system needs to know which date the speaker means, which plan version applies, and whether the numbers are in an attachment. It must also know whether that employee can read the attachment.

If the message says “해당 스레드에 남겨두었습니다,” the link may be in an earlier message. A stronger language model cannot reliably recover a link it cannot access. I would preserve thread context, resolve dates against the message timestamp and timezone, and ask for clarification when several interpretations remain.

In informal troubleshooting, missing context and unclear time references seemed to explain a large share of failures. I would treat the impression of roughly 80% as a hypothesis until a labeled sample establishes the denominator and error categories.

## Give the agent the employee's permissions

Authentication identifies the employee. Authorization decides which documents and actions that employee may access. An MCP gateway can centralize tool access, but the gateway and downstream services must enforce permissions for each request.

> **In simple words - Authorization:** The system checks whether this employee may read this document or perform this action. A valid login alone does not grant access to every file.
{: .notice--info}

The orchestrator should pass a verified user identity or appropriately scoped delegated credentials to the tool layer. Avoid a shared administrator token that lets the model read everything. Check access on attachment retrieval as well as on the parent page, and prevent unauthorized content from entering prompts, caches, or logs. Separate read and write privileges; require explicit approval for consequential writes.

The Model Context Protocol (MCP) connects applications to tools and resources. Its authorization specification describes OAuth-based authorization for HTTP transports. Agent2Agent (A2A) addresses communication and task delegation between agents. Neither protocol automatically supplies the organization's access policy. Validate the receiving agent, scope delegated access, and retain an audit trail of the originating user. [MCP authorization](https://modelcontextprotocol.io/specification/latest/basic/authorization) · [A2A specification](https://a2a-protocol.org/)

## Build a knowledge system that remembers time

### Resolve ambiguity before adding more model capacity

An employee may use a banking abbreviation, an internal nickname, or a term with a narrower meaning in one project. A general model may understand the ordinary language while missing the organization's intended meaning. I would maintain a versioned glossary with aliases, definitions, examples, project scope and owners. When two meanings remain plausible, the agent should ask which one the employee means.

Korean phrases such as “그날 이후” and “해당 스레드” depend on earlier messages. Resolve them against the conversation timestamp, timezone and linked thread. Store the resolved time and the original expression so the decision can be checked. A missing link or restricted attachment should remain an explicit gap.

Models such as GLM, DeepSeek and Qwen are candidates for local experiments. Broad knowledge in a model does not establish that it can resolve a company's terminology or combine its records correctly. I would test domain abbreviations, ambiguous dates and cross-document links with a fixed set of examples before attributing failures to model size.

### Preserve project history across team changes

Teams and their membership can change as missions evolve. I would organize durable decisions around stable project IDs, with time-stamped events linking decisions, contributors, source versions and effective dates. A team name can be a searchable attribute without being the only home for a record.

The distinction matters when someone asks who approved a decision last quarter. Current team membership cannot answer that question. A historical event with its source can. Corrections should create a new version and retain the authorized audit history.

## Choose durable principles before choosing libraries

The durable requirements are searchable records, access control, source provenance and a timeline. The implementation can change. SQLite and MySQL are databases; GraphQL is an API query language that can expose data from a database. I would keep stable IDs and interfaces so a change in storage or API does not erase project history.

For a curated collection of structured documents, I would first inspect the repository layout, metadata and links. Git clones, file traversal and tools such as grep can expose exact matches and surrounding context. A document may have a creation date, a revision date and an effective date; these answer different questions.

> **In simple words - Provenance:** A record of where a fact came from, which version supplied it, and when it applied. It lets a reader check a claim against its source.
{: .notice--info}

Store stable document IDs, source URLs, versions, authorship where appropriate, effective dates, access rules, and attachment references. Track ingestion time separately from the time a fact became valid. Mark uncertain dates as unknown. Keep superseded versions available only to users authorized to see them.

![Document processing with version dates, access rules and evidence links]({{ '/assets/images/posts/enterprise-ai-agent-platform/knowledge-time.svg' | relative_url }})
*A document's version and effective date help resolve questions about what was true at a given time.*

For large or unstructured collections, lexical ranking such as BM25 and embedding search can help find candidates. I would compare them with metadata filters and direct file search on the actual workload. The right choice depends on collection size, structure, language and access rules. Search relevance alone does not establish which source is authoritative.

## Let the orchestrator decide when to search again

An orchestrator manages the question, chooses tools and tracks evidence. Candidate systems may include Notion, a curated knowledge base, Slack, Jira, Kibana and Grafana. Their roles differ: a policy document can establish a rule, a ticket can record a change, and a dashboard can show an operational signal.

> **In simple words - Orchestrator:** The component that decides which tool to call next and when enough evidence has been collected to answer.
{: .notice--info}

For each question I would identify the needed facts, select authorized sources by authority and freshness, then inspect retrieved passages and links. If evidence is missing, the agent can follow references or try another source. Set a maximum number of search rounds, a time budget and a stopping rule. On exhaustion, state what remains unknown. A permission denial should stop that access path; it is not a reason to try a more privileged identity.

## Make parallel work efficient

Agents can search independent sources in parallel. For example, a project decision might require a policy document and a change ticket. Once access is checked, those lookups can run together. A follow-up that depends on the ticket's link must wait for that result.

I would batch compatible queries, deduplicate repeated calls, and reuse results only within the same permission and freshness boundaries. Limit concurrency to protect source systems. Measure completed tasks, evidence coverage, tool calls per successful task, end-to-end latency and failures. Fewer calls are useful only if the answer still has sufficient evidence.

## Model choice includes the harness

In my question-answering trials, I currently prefer GLM-5.3-Flash. I also tried Qwen3.5-397B-A17B, Qwen3.5-35B-A3B and DeepSeek-V4.1-Flash. Qwen seemed particularly useful for interpreting wording, while GLM seemed strong at using structured context. DeepSeek appeared slightly behind GLM on answer quality but sometimes used roughly half as many tokens. These are informal observations, not measured general rankings.

The DeepSeek version was noted as “1.2, 1.4” in my initial notes; the official changelog lists V4.1-Flash-1214. I need to confirm the exact endpoint revision used in the trial. The Qwen model names distinguish total and active parameters for these mixture-of-experts variants. [Qwen 397B model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) · [Qwen 35B model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) · [GLM model documentation](https://help.aliyun.com/en/model-studio/glm-5-3-flash-by-zhipu) · [DeepSeek changelog](https://api-docs.deepseek.com/updates/)

The prompts were developed around GLM, which may favor it. A model can respond differently to the same instructions, tool schemas and context layout. I would therefore compare the model and its harness together. Here, the harness means the prompts, tool definitions, retrieval policy, retry rules and output parser surrounding the model.

| Comparison | What it tells us |
|---|---|
| Same harness across models | How well each model works with the existing system |
| Model-specific harness, equal tuning budget | How each model performs after comparable adaptation |
| Swap one component at a time | Whether wording, retrieval, routing or parsing explains a change |

I would keep a held-out question set and record answer quality, evidence coverage, input and output tokens, tool calls, latency and success per task. Count retries and reasoning tokens where the runtime exposes them. Compare cost and speed at similar success rates. A shorter answer or fewer tokens alone does not establish a better system.

The next experiment is a meta-harness that versions configurations and runs these comparisons systematically. Use the same permissions and source snapshots for each run. Keep model-specific tuning away from the final holdout so the comparison does not reward memorizing the test set.

```mermaid
flowchart LR
    U["Employee: Slack or local chat"] --> I["Identity and access policy"]
    I --> O["Orchestrator and model"]
    O --> G["MCP gateway: scoped tools"]
    G --> K["Authorized knowledge sources"]
    K --> E["Evidence, dates and links"]
    E --> O
    O --> A["Answer with sources or clarification"]
    O --> T["Redacted traces and evaluation"]
```

*Proposed architecture. Tool access is checked at the gateway and source; traces record decisions without exposing restricted content.*

## Serve local models and plan for failure

I would test locally served GLM or DeepSeek variants for question answering and coding, with a smaller fallback model for limited tasks when the primary service is unavailable. Keep redundant service capacity and durable logs where justified. A small fallback may summarize or route a request while declining tasks beyond its tested capabilities.

The model's parameter count alone cannot establish parity with Claude Code or Codex. Those products include tools and execution workflows as well as models. Compare specific checkpoints and complete agent configurations on the same tasks, permissions, time budgets and hardware. Record task success, latency, memory, cost and failure categories. A sub-trillion or roughly 300B model may be sufficient for some workflows; that remains a hypothesis for this platform.

## Evaluate the path and the answer

![Evaluation combining agent traces, code checks, model judgments and audits]({{ '/assets/images/posts/enterprise-ai-agent-platform/evaluation.svg' | relative_url }})
*The dashboard combines several checks so failures can be traced back to their source.*

> **In simple words - LLM as a judge:** A model scores an answer against a written rubric. For example, it can check whether a cited passage supports a claim. Its judgment also needs testing.
{: .notice--info}

I would record traces of tool choices, evidence references, elapsed time, access decisions and final answers in a system such as Langfuse. Apply access controls and retention limits to traces. Langfuse supports rubric-based judges and code evaluators; the platform still needs to define its own success criteria. [Langfuse evaluation guide](https://langfuse.com/docs/evaluation/overview)

Use deterministic checks for dates, required citations, schema validity and allowed tool actions. Use a judge for claim support and answer relevance. Compare judge decisions with a small audited sample and test controlled changes: remove the only supporting passage, change a date, or paraphrase without changing meaning. A missing passage should produce uncertainty; a contradiction should be flagged. [CheckList behavioral testing](https://aclanthology.org/2020.acl-main.442/) · [ARES evaluation](https://aclanthology.org/2024.naacl-long.20/)

For daily monitoring I would report task success, evidence precision and recall where reference facts exist, unresolved questions, permission failures, latency and tool cost. Regex checks can detect a missing date or citation; they cannot prove semantic correctness. Track changes by task mix and model version. Judge agreement alone cannot establish reliability. Audit disagreements and periodically sample ordinary cases to detect shared blind spots.

## Make the platform useful to employees

Slack offers a familiar entry point. Developers may prefer a terminal or desktop chat that can inspect a repository and propose changes. Both interfaces can share identity, tools, knowledge and evaluation services while keeping their permissions distinct.

A marketplace for reusable workflows could let teams register prompts, tools and agents they maintain. Each entry should name an owner, version, required permissions, examples and evaluation results. Review access before installation and allow teams to retire outdated workflows. Participation becomes easier when employees can discover and improve work they already repeat.

## What I would validate first

| Question | Proposed check |
|---|---|
| Can employees see only authorized data? | Test the same question with different roles and restricted attachments. |
| Does the system understand time? | Use dated and superseded documents, relative dates and ambiguous Korean requests. |
| Does search find the right source? | Compare direct search, BM25 and embeddings on a fixed set of questions. |
| Does the agent recover? | Simulate tool outages and missing links; measure bounded retries and useful abstention. |
| Can a local model do the work? | Compare complete workflows on held-out tasks and report hardware and latency. |
| Can the judge track quality? | Compare with audited labels and controlled perturbations; monitor drift. |

Occasional external evaluation may help on explicitly approved, non-sensitive examples. Review the data before sending it outside the company. For sensitive work, keep inference and evaluation local and check that logs and integrations do not export content.

## Limits and next steps

I have not measured the proposed model comparisons or the 80% estimate in a controlled study. The next step is to collect a permission-safe sample of questions, label failure categories, and compare retrieval and model configurations. I would report results by team and task only with enough data to avoid misleading rankings.

The platform should make it possible to answer a simple operational question: when an employee gets a poor answer, was the cause missing knowledge, access, routing, interpretation, or generation? That distinction tells us what to fix next.
