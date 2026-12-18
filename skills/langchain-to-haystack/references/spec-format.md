# Spec format

A spec is one Markdown file that describes an agent, a workflow or an index before anyone builds it. It says in plain language what it has to do, and it records a few technical decisions such as the model.

## Contents

- What it is for
- Example: a complete spec, and the folder with more
- The three types
- The header, and additional fields
- The body: its sections, execution logic, and the entries for tools, data, and integrations
- Technical decisions: models, and what belongs here
- Rules
- What is not in the file
- Specs written from existing code: the labels `[source: ...]` and `[inferred]`

## What it is for

- **A plan to approve.** A person describes what they want, or a coding agent reads existing code. Either way the result is a spec that the user reads and approves before anything is built.
- **A reference for evaluation.** Requirements can become evaluation goals, and examples can become test cases.
- **A record.** The spec is stored next to what was built from it and is kept up to date with it, so the two can be compared at any time.

## Example

````markdown
---
spec: "0.1"
type: agent
name: support-assistant
summary: Answers customer questions about orders and opens tickets.
tags: [support, chat]
---
# Support assistant

## Use case

Answer customers' questions about their orders in chat, and open a support
ticket when the agent can't solve the problem itself.

## User scenarios

### Look up an order

A customer asks about an order by its number.

- **E1**
  - Given: order 4711 has been shipped.
  - Input: "Where is my order 4711?"
  - Expected: the agent replies that order 4711 has been shipped.

### Open a ticket

A customer reports a problem the agent can't solve.

- **E2**
  - Input: "My order arrived damaged."
  - Expected: the agent opens a ticket (T2) and replies with the ticket ID.

## Requirements

- **R1** The agent must look up an order (T1) before it answers a question about it.
- **R2** When a customer disputes a charge, the agent must hand over to the billing specialist (T4).
- **R3** If a tool fails, the agent must tell the customer and must not retry silently.
- **R4** The agent must not change orders or issue refunds.

## Inputs and outputs

- Input: one chat message per turn, with the conversation history.
- Output: a free-text answer. It contains the ticket ID when a ticket was opened.

## Tools, data, and integrations

- **T1** Look up the status of an order in the order system.
  - Type: tool
  - Name: `lookup_order`
- **T2** Open a ticket in the ticket system.
  - Type: tool
  - Name: `create_ticket`
- **T3** Search the internal documentation.
  - Type: mcp-server
  - Name: `docs`
  - Location: `https://docs.example.com/mcp`
  - Secret: `DOCS_MCP_TOKEN`
- **T4** Hand a billing dispute over to the billing specialist.
  - Type: agent
  - Location: `billing-specialist.md`

## Technical decisions

- **D1** Chat model: GPT-5.4 mini.
- **D2** Model calls per run: at most 12.

## Open questions

- **Q1** Should the agent keep the full history of a long conversation, or a running summary? Default: full history.
````

The file has two parts:

- **The header/frontmatter:** It holds the type, the name, a summary and tags. It is what a library lists, searches and filters by.
- **The body:** It describes what the agent, workflow or index has to do, in fixed sections.

The letters in front of the numbers are labels: `E` for an example, `R` for a requirement, `T` for an entry under "Tools, data, and integrations", `D` for a technical decision, `Q` for an open question.

The folder `spec-examples/` has complete specs:

- [`plain-language-editor.md`](spec-examples/plain-language-editor.md): the smallest spec that is valid.
- [`it-helpdesk-agent.md`](spec-examples/it-helpdesk-agent.md): every section, and one entry of every type.
- [`deep-research-agent.md`](spec-examples/deep-research-agent.md) and [`deep-research-researcher.md`](spec-examples/deep-research-researcher.md): an agent and its sub-agent, written from existing code, with a label on every statement.
- [`ticket-triage.md`](spec-examples/ticket-triage.md): a workflow with execution logic.

## The three types

All three types use the same header and the same sections. They differ in what the sections hold:

| | `agent` | `workflow` | `index` |
| --- | --- | --- | --- |
| What it is | A model that decides at run time which tools to use | A fixed way from a request to a result, such as a search or a chat over documents | A process that turns files into an index that can be searched |
| Execution logic | Usually none | Optional | Optional |
| Tools, data, and integrations | Tools, MCP servers, sub-agents, skills, outside services | The index it searches, outside services | The index it fills |
| Typical technical decisions | The chat model, the highest number of model calls | The chat, embedding and ranker models, the number of passages kept | The embedding model, the passage size and overlap |
| Input of an example | A message | A question or a query | A file, or a search after files were added |

## The header

| Key | Required | Holds |
| --- | --- | --- |
| `spec` | Yes | Version of this format, `"0.1"`. |
| `type` | Yes | `agent`, `workflow` or `index`. |
| `name` | Yes | A short name in lowercase with hyphens. It is also the file name. |
| `summary` | Yes | One sentence, at most 200 characters. |
| `tags` | No | Free words for search and grouping. |
| `source` | No | Where the spec came from: a URL, or the code it was written from. |

The header holds nothing about how the thing is built. Models and other technical choices are in the body, under "Technical decisions". The header has no version of the spec either: a spec is stored and versioned together with what was built from it (rule 7).

### Additional fields

A platform or a library can add fields of its own to the header. They are not part of the format:

- Builders ignore them.
- A spec without them is complete. A spec that a coding agent writes from existing code, for example in a migration, has only the fields above.
- An additional field can't reuse the name of a field above.

## The body

| Section | Required | Holds |
| --- | --- | --- |
| Use case | Yes | One to three sentences: what people use it for, and who they are. |
| User scenarios | Yes | One heading per scenario with a one-line description and at least one example. An example has an input and the expected result, each on its own line. A "Given" line for the starting situation is optional. |
| Requirements | Yes | One rule per line, each with "must" or "must not", each testable on its own. Boundaries and edge cases go here too, and so do expectations on quality, safety and efficiency. |
| Inputs and outputs | Yes | What comes in and what goes out, with formats. |
| Execution logic | No | What happens, in which order and under which conditions, see below. Mostly for a workflow or an index. |
| Tools, data, and integrations | No | Everything it can use or reach, one entry each, see below. |
| Technical decisions | No | The few technical choices a user would make or tune, such as the model, see below. |
| Open questions | No | What the user has to decide before building, each with a default. |

Requirements should follow one of these sentence patterns. The subject is the type: the agent, the workflow or the index.

- "The agent must …" for rules that always hold.
- "When <something happens>, the workflow must …" for reactions.
- "If <something goes wrong>, the index must …" for edge cases.

### Execution logic

A workflow or an index can describe its execution logic: what happens, in which order and under which conditions. The section is optional. Without it, the builder decides. An agent usually has none, because the model decides at run time what to do next. It can describe one when a part of its logic is fixed.

```markdown
1. **Understand the question**: Rewrite the latest message into a standalone search question with the query rewriting model (D3).
2. **Find passages by words**: Search the index (T1) for passages that contain the words of the search question.
3. **Find passages by meaning**: Search the index (T1) for passages whose meaning is close to the search question. Takes the search question from step 1.
4. **Combine the matches**: Merge the results of steps 2 and 3 into one list and remove duplicates.
```

- **Form:** each step has a name in bold and one or two plain sentences that say what happens.
- **Order:** the numbers give the order. A step works on the result of the step before it. If it takes something else, its text says so, as in steps 3 and 4 above.
- **Not only a sequence:** a step that runs only under a condition, repeats, or runs next to another step says so in its text.
- **No rules:** steps say what happens and when. Anything that must hold goes under "Requirements".
- **No components:** a step names no component and no model. It refers to a technical decision and to an entry under "Tools, data, and integrations" by its ID.
- **For the builder:** a builder builds this logic. How each step is built is the builder's choice.

A platform can add a step type to each step, from its own list of step types: `` 1. **Find passages by words** (`keyword_retrieval`): … ``. Other builders ignore it.

### Tools, data, and integrations

Everything the agent, workflow or index can use or reach: tools, data such as an index, and outside services such as a ticket system, a chat channel or a CRM. Each entry starts with one sentence that says what it is for. Below it are short labelled lines:

| Line | Required | Holds |
| --- | --- | --- |
| `Type:` | Yes | One of the six types below. |
| `Name:` | No | The name the model sees. When it is set, the builder uses it exactly. When it is missing, the builder picks one. |
| `Location:` | No | Where it is: a URL, a path, or the spec file of another agent or of an index. |
| `Secret:` | No | The name of the environment variable or platform connection that holds the secret. Never the secret itself. |

| Type | What it is |
| --- | --- |
| `tool` | A function the agent can call. |
| `mcp-server` | A server whose tools the agent can call over the Model Context Protocol. |
| `agent` | Another agent that this one hands work to. `Location:` points to its spec. |
| `skill` | A folder of instructions in the Agent Skills format that the agent loads when it needs them. |
| `data-source` | Data that the workflow or index reads from or writes to, such as the index a workflow searches, the index an indexing process fills, the files people upload, or a database. |
| `system` | An outside service that is used without a model calling it, such as a ticket system, a CRM or a chat channel that results are posted to. |

A workflow or an index usually has only `data-source` and `system` entries. A workflow that searches an index points to the spec of that index with `Location:`.

An entry doesn't hold the tool's description for the model, its parameters or its code. Those belong to the implementation.

### Technical decisions

The few technical choices that a user would make or tune: which models, a size, a limit. Everything else about the implementation is the builder's choice. The section is optional.

Each decision is one entry in plain words:

```markdown
## Technical decisions

- **D1** Chat model: Claude Opus 5.5 on Bedrock. Why: OpenAI models aren't approved in this environment.
- **D2** Embedding model: `intfloat/e5-base-v2`.
- **D3** Passages kept for the answer: 8.
```

- **Form:** each entry has an ID, a name, a colon and the decision in a few words. A sentence that starts with "Why:" can follow. It gives the reason, or a constraint that a later change has to respect.
- **One decision per entry:** the model for one purpose, one size, one limit.
- **No schema:** nothing is required, and the names are free. The usual ones are in the table below. A builder reads the entries as it reads the rest of the spec.
- **Referred to by ID:** a step or a requirement that depends on a decision refers to it as (D1), so that a builder knows where it applies. The rest of the body doesn't repeat the value and names no model.
- **Easy to change:** to try another model, change its entry. The rest of the spec stays as it is.
- **It stays short:** it is not a configuration file. See "What belongs here" below.

| Usual name | Holds |
| --- | --- |
| Chat model | The model that writes text: the model an agent uses, or the model a workflow answers with. |
| Embedding model | The model that turns text into search vectors. |
| Ranker model | The model that reorders search results by relevance. |
| Passage size, Passage overlap | The target size of a passage in an index, and how much two neighbouring passages share. |
| Passages kept | The number of passages a workflow keeps at the end: the ones an answer is based on, or the ones a search returns. |
| Model calls per run | The highest number of model calls in one run of an agent. |
| A name of your own | Any other model or value, for example "Query rewriting model" or "Command time limit". |

#### Models

A model is named the way people say it, such as `GPT-5.4 mini` or `Claude Opus 5.5`. Where it runs can follow in words: `Claude Opus 5.5 on Bedrock`. An open model is named by its repository name, such as `intfloat/e5-base-v2`, because that is what people call it.

The exact ID that a provider expects, an inference profile or a region is not part of the spec. The builder resolves the name in the user's environment, and asks when the model isn't available there (rule 2).

A parameter of the model follows in words, in the same entry: "Chat model: GPT-5.4 mini, with low reasoning effort."

A model an agent searches with (the embedding model and the ranker of its search tool) is a decision of its own here, in the agent's spec.

A workflow and the index it searches have to use the same embedding model. The workflow states that as a requirement, because two model names can't be compared reliably as text.

#### What belongs here

- The model for each purpose.
- A value that an owner would tune: the size of a passage, the number of passages kept, a limit on model calls.
- A constraint of the environment with its reason: which providers can't be used, where a model has to run.

What doesn't belong here:

- Settings of a single component, such as batch sizes, worker counts, retries or vector sizes. The builder decides them.
- Names of frameworks or components.
- Exact model IDs, endpoints and deployment names.

If the section needs more than a handful of entries, it has started to describe one implementation.

## Rules

1. **Technical decisions are suggestions until the user has approved the spec.** The builder shows them to the user, who can change them. After the approval a builder follows every decision. It doesn't add, drop or change one without the user's confirmation.
2. **A missing or unavailable model is an open choice.** If the spec doesn't name a model that the build needs, or names one that the user's environment doesn't offer, the builder asks, or picks one where it can't ask. Either way it writes the choice into the technical decisions.
3. **Requirements outrank technical decisions.** If a decision contradicts a requirement, the builder stops and reports the conflict.
4. **Nothing is built while questions are open.** A spec is final when it has no open questions.
5. **Answers are written into the spec.** An answered question is deleted. Its answer goes into the technical decisions or into the section it affects.
6. **A spec written from existing code describes the code as it behaves.** Anything the author wants to change becomes an open question. Safety limits are the exception: they are requirements (a read-only database agent "must only read"), and the spec states them even when the code doesn't enforce them yet.
7. **The spec follows what was built.** When the implementation changes, for example to another model or by a new step, the spec is updated so that it describes the current state. A spec has no version of its own. It is stored and versioned with what was built from it.

## What is not in the file

| Left out | Where it lives |
| --- | --- |
| The system prompt | In the implementation. The rules it contains appear as requirements. |
| Tool descriptions, parameters and code | In the implementation. The spec has one entry per tool with its purpose, and its name where that is fixed. |
| Component choices | The builder decides them. A workflow or an index can describe its execution logic, but not the components that carry it out. |
| Exact model IDs, endpoints and deployment names | In the implementation. The spec names a model the way people say it, and the builder resolves the name. |
| Tuning values beyond the technical decisions | The builder decides them. |
| A version of the spec | The spec is versioned with what was built from it, for example with the workflow or in the repository. |
| Instructions for the builder | In the tool that builds, such as a skill or an assistant. |
| Notes about a migration, such as what could not be carried over | In the migration report. |

## Specs written from existing code

When a coding agent writes a spec from existing code, every statement ends with a label that says where it comes from:

```markdown
- **R1** The agent must look up an order before it answers a question about it. [source: app/prompts.py:5]
- **R3** If a tool fails, the agent must tell the customer and must not retry silently. [inferred]
```

`[source: …]` marks what the code says. `[inferred]` marks what the author concluded. The user can then check each statement before approving the spec.

A technical decision carries the label too. It points to the line with the exact ID, so the spec itself can name the model the way people say it:

```markdown
- **D1** Chat model: GPT-5.4 mini. [source: app/agent.py:12]
```
