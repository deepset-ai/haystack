---
name: langchain-to-haystack
description: >-
  Migrate LangChain or LangGraph code to Haystack. Use when the user asks to migrate, port, convert or rewrite
  LangChain or LangGraph code to Haystack, or to move off LangChain. Covers agents built with `create_agent` or
  `create_react_agent`, graphs built by hand with `StateGraph`, and old LangChain code with chains, `RetrievalQA`,
  `AgentExecutor` and memory: their tools, prompts, models, structured output, limits, human approval, conditions
  and loops. First writes a short spec of what the code does, with a
  source in the code for every statement, and waits for the user's approval. Then builds the Haystack `Agent` or
  `Pipeline` from the approved spec and reports what was built and what was not.
license: Apache-2.0
metadata:
  author: deepset
  version: "0.1"
  internal: "true"
---

## Overview

Moves an agent from LangChain or LangGraph to Haystack 3 in two parts. First, you write down what the agent does today
in a spec, and the user approves it. Then you build the Haystack code from that spec. All paths below are relative to
this skill's directory.

This version covers agents built with `create_agent` or `create_react_agent`, graphs built by hand with
`StateGraph`, and old LangChain code with chains and `AgentExecutor`. If the code uses another framework, say so
and stop after step 1.

## Hard rules

1. **No code before approval.** Until the user has approved the spec, create and edit no file except the spec.
2. **Keep the behavior, not the shape.** Build what the spec says with the means Haystack has. Don't copy the
   structure of the old framework.
3. **Describe the code as it behaves**, not as it was meant. If you can't find something out, write an open question.
   Never guess.
4. **Never write a Haystack API from memory.** Look it up first, see step 3.
5. **Move the code of tools as it is.** Keep the name of every tool, its docstring, and the names and types of its
   arguments. Change a tool only where the approved spec says so.
6. **Only names of secrets.** No key, token or password goes into the spec, the code or the report.
7. **No model call without the user's OK.** Running the old or the new agent on a real model costs money.
8. **Don't call two things "the same" when you didn't compare them.** Say what you compared and how.
9. **Leave the old code, the dependency files and the README as they are.** The user changes them.
10. **Don't change an approved requirement on your own.** If you can't build one, report it and ask.

## When to load what

| Load | When |
|---|---|
| `references/agent-or-pipeline.md` | in step 1, before you decide what the code becomes |
| `references/concept-mapping.md` | in step 1, once you know the code is covered. It says which behavior of LangChain you have to write down, and later how to build it. |
| `references/graphs.md` | in step 1, when the code builds a `StateGraph`, or when chains run one after the other. It says how to read the graph, and later how to build the `Agent` or the `Pipeline`. |
| `references/legacy-langchain.md` | in step 1, when the code is on LangChain 0.x or imports from `langchain_classic`: chains, `RetrievalQA`, `AgentExecutor`, the memory classes |
| `references/gaps.md` | in step 1, when the code uses a `checkpointer`, `interrupt`, `Command`, `Send`, a subgraph or `graph.stream` |
| `references/spec-format.md` | in step 2, before you write the spec |
| `references/spec-examples/deep-research-agent.md` | in step 2, as the pattern for the spec of an agent written from code. Its labels start at the folder that its `source` field names. Yours start at the root of the repository. |
| `references/spec-examples/ticket-triage.md` | in step 2, as the pattern for the spec of a workflow. It was not written from code, so it has no labels. Yours needs them. |
| `references/chat-models.md` | in step 3, when you pick the ChatGenerator for a model |

## Workflow

- [ ] **1. Take inventory.** Read only, change nothing.
  - Find where the agent is built and where it is called. Leave out virtual environments and this skill's folder:
    `grep -rnE "create_agent\(|create_react_agent\(|StateGraph\(|AgentExecutor\(|initialize_agent\(|LLMChain\(|RetrievalQA|\.invoke\(|\.run\(|\.stream\(" --include='*.py' --exclude-dir=.venv --exclude-dir=venv --exclude-dir=.claude --exclude-dir=.agents .`
  - Note the installed versions of `langchain`, `langgraph` and `haystack-ai`, and the pins in `pyproject.toml` or
    `requirements.txt`.
  - If `haystack-ai` is not installed in the environment of the project, ask the user now whether you may install
    it. Step 2 already needs it: the checker for the spec uses two packages that come with Haystack.
  - After the install, look at `haystack.__version__`. Old LangChain packages and the newest Haystack need
    different versions of the `openai` package, so next to old LangChain you may get an older Haystack than the one
    the reference files were checked with. If so, tell the user, and ask whether the new code should get an
    environment of its own. Where a reference file names an API that came later, it says in which version.
  - Decide what the code becomes with `references/agent-or-pipeline.md`. Then load `references/concept-mapping.md`.
  - Follow one real request from the entry point to the answer. Read every function on the way.
  - Write down, each with `file:line`: the model and its parameters, the system prompt, every tool (what it does,
    what it changes, which secret it needs), the structured output, every middleware, state and memory (checkpointer,
    `thread_id`), limits, the names of environment variables, who calls the agent and what they read from the
    result, and the tests.
  - Some behavior is not in the project's code. It comes from the defaults of LangChain: what happens when a tool
    fails, at the limit, or when the final answer doesn't fit its format. `references/concept-mapping.md` says what
    to look for. For chains and searches, `references/legacy-langchain.md` says it. Check it in the installed
    version. To see what the old code does in such a case, you may run it with a fake model that you script, see
    "Trying the old agent without a model" there. You may also run a Haystack snippet to check what you are about
    to say in an open question. Call no real model and leave no file behind.
- [ ] **2. Write the spec and stop.** Load `references/spec-format.md`.
  - Write one spec per agent or workflow, as `<name>.md` next to its code. A sub-agent gets a spec of its own.
    Name it after what it does, in lowercase with hyphens, such as `weather-agent`.
  - For a workflow, the order of the steps, the conditions and the loops go under "Execution logic", and the
    requirements read "The workflow must ...".
  - End every requirement, every tool entry, every decision and the `Expected:` line of every example with
    `[source: path:line]` or `[inferred]`. Paths start at the root of the repository.
  - Turn the code into statements like this:
    - Each rule in the system prompt becomes one requirement. One sentence of a prompt often holds two or three
      rules: write one requirement for each.
    - Behavior that only the code shows becomes a requirement too: what happens when a result is empty, when the
      user rejects a call, when a limit is reached.
    - Behavior that comes from the defaults of LangChain becomes a requirement as well. Mark it `[inferred]`,
      because no line of the project states it.
    - Default values and constants become technical decisions. Name a model the way people say it; the label
      points to the line with the exact ID.
    - A tool becomes one entry with its purpose and its name. Its description, parameters and code stay out.
    - Timeouts, retries and other settings of a single part stay out. So does the key of the model: note the name
      of its variable for the report.
    - What a caller does with the result, such as printing it or setting an exit status, is not the agent. Say it
      under "Inputs and outputs" if a person sees it.
    - Examples: use real inputs from tests, a README or docs if there are any. If the tests only have mock inputs,
      write two or three realistic ones. Label the `Expected:` line with the code that produces that behavior.
    - A limit that keeps the agent safe is a requirement even if the code doesn't enforce it, for example "must
      only read". Mark it `[inferred]`.
    - Name no framework, class or component in the spec. Names of tools and of output fields are fine, in
      backticks.
  - Write an open question, with a default, when:
    - you can't find something out;
    - something can't be carried over as it is. The usual cases are in `references/concept-mapping.md`: tool errors,
      which Haystack can't keep apart the way LangChain does; tool arguments, which Haystack doesn't check before a
      tool runs; what the model reads about a tool; a reply with no text and no tool call; a limit whose count
      starts again after an approval; and a text that names the old limit. For old LangChain,
      `references/legacy-langchain.md` has more: tool arguments that are not valid JSON, the limit text in the
      memory, and a search that returns other documents;
    - the code does something that looks unintended.

    As the default, take what is closest to what the old code does in a normal run, or the default that the
    reference file names. A question may say what Haystack can and can't do, because the user needs that to decide.
    A limit that converts one to one needs no question.
  - Run `python -B scripts/check_spec.py --from-code --root <repository root> <spec>` with the Python of the
    project, and fix the spec until it reports no error.
  - **Stop.** Give the user the path of the spec, a summary of five lines, the statements you marked `[inferred]`,
    and the open questions. Then wait.
  - When the user answers: write the answers into the spec, delete the answered questions, and change what the
    user wants changed. If an answer changes a decision, write the new value, say in a "Why:" sentence that the
    user chose it, and keep the label that points to the old value. If an answer changes a requirement, rewrite the
    requirement to what the user chose and keep its label. If an answer confirms what the spec already says, only
    delete the question. Every answer also goes into the report. Repeat until the user approves and
    `python -B scripts/check_spec.py --from-code --final --root <repository root> <spec>` reports no error.
- [ ] **3. Build the Haystack code from the approved spec.**
  - Look up every Haystack API before you use it. Use the `search_haystack_docs` tool if you have it. If not, read
    the installed package (`python -c "import haystack; print(haystack.__version__, haystack.__file__)"`) or
    `https://docs.haystack.deepset.ai`. The reference files were checked with Haystack 3.5. An older version may
    not have what they name.
  - Put the new code next to the old code, in new modules named `<old module>_haystack.py`. Don't import from the
    old modules, because that imports LangChain. Copy the data that the tools use together with the tools.
  - Keep what callers pass in and what they get back.
  - Copy the text of the system prompt as it is. Copy the tools as they are.
  - For a `StateGraph`, follow the rules in `references/graphs.md`.
  - Pick the ChatGenerator with `references/chat-models.md` and carry over every model parameter.
- [ ] **4. Handle what has no direct match.** If the spec has rewrites from `references/gaps.md`, build them as the
  user approved them. If something the old code does is neither there nor in `references/concept-mapping.md`, don't
  invent a replacement. Leave it out, and list it in the report under "Not built" with the reason.
- [ ] **5. Check that it runs.**
  - Import the new modules and build the agent.
  - Copy the tests of the tools and point the copy at the new modules. A Haystack tool is called as
    `my_tool.invoke(city="Berlin")`, not with a dict, see "Tools" in `references/concept-mapping.md`. Tests of the
    nodes of a graph are written again for the new components. Change a copied test only where the approved spec
    changed the behavior, and name each such change in the report.
  - Run the new agent with a scripted fake model, see "Trying the agent without a model" in
    `references/concept-mapping.md`. Try at least: a normal run, the limit, a failing tool, and each answer of an
    approval. For a workflow, try every path from the start to the end, and every way a loop can end. This costs
    nothing and finds most mistakes.
  - Compare what can be compared without a model: the name, description and parameters of every tool as the model
    gets them, the model ID, and every message of every model call when the old and the new code run on the same
    scripted replies. Both scripted models keep the messages they get, see `references/concept-mapping.md`.
  - If the user allows model calls: run every example of the spec once and read the result against its `Expected:`
    line.
  - This version of the skill does not compare the old and the new agent on a model. Say so in the report.
- [ ] **6. Report and update the spec.** Use the format below.
  - Give every requirement one status. "built": the new code does what the requirement says. "built differently":
    it does, but in a way that a caller or a user can notice, such as another error class, another text or no
    second call. "not built": it doesn't.
  - A requirement that is a rule of a prompt is "built" when the same prompt reaches the model. Say that it was
    not run on a model. A requirement that you rewrote to the user's answer is "built" too, with a note on what the
    old code did.
  - Any other statement of the spec that you built differently or not at all gets a row in the same table.
  - If the build changed a technical decision, for example because a model was not available, write the new value
    into the spec.
  - A requirement that you could not build stays in the spec as it is. List it in the report and ask the user
    whether the requirement should change.
  - Leave the labels as they are. They show where each statement came from. Tell the user that they point to the
    old code. A `Location:` that names an old module gets the new module, if the thing now lives there.

## Gotchas

- A plain function in `tools=[...]` passes when the `Agent` is built and fails at the first run. Put `@tool` from
  `haystack.tools` on every tool function.
- `recursion_limit` and `max_agent_steps` don't count the same thing. Work out how many model calls the old limit
  allows, and write that number into the spec, see "Limits" in `references/concept-mapping.md`.
- At the step limit LangGraph raises `GraphRecursionError`. Haystack raises nothing: check
  `result["exit_reason"] == "max_agent_steps"`.
- With `create_agent`, a tool that fails stops the run, while wrong arguments and an unknown tool go back to the
  model. With an `AgentExecutor`, wrong arguments stop the run too. In Haystack one switch decides for all of
  them. You can't keep both, so ask the user in the spec.
- Haystack passes the arguments on as the model sent them. LangChain converts them first, so `42` arrives as `42.0`
  for a `float`.
- `StructuredOutputHook` only reads the final answer. The model also has to be told the format: pass the schema to
  the ChatGenerator as well. With OpenAI and tools, that needs `tools_strict=True`.
- `result["structured_output"]` is a `dict`, not an instance of the Pydantic model. It can be `None` or missing.
- Approval has no pause and resume in Haystack. The run waits inside `ConfirmationHook` for the answer.
- The system prompt is a Jinja2 template. `{{`, `{%` or `{#` in the text break the run unless the text is between
  `{% raw %}` and `{% endraw %}`.
- A template of old LangChain can't be copied as it is: `{question}` becomes `{{ question }}`, and `{{` becomes
  `{`, see "Prompts" in `references/legacy-langchain.md`.
- `InMemoryBM25Retriever` leaves out documents that share no word with the query, and fails on an empty query.
  LangChain's `BM25Retriever` does neither, see "A search by words" in `references/legacy-langchain.md`.
- A pipeline has no shared state. In a loop, carry the state as one `dict` through a `BranchJoiner`. If a component
  in a loop gets a value straight from a component outside the loop, the loop stops after the first round without
  an error, see `references/graphs.md`.
- A plain function can't be a step of a pipeline. Write a class with `@component` and a `run` method.
- Building an `Agent` doesn't check the API key or the tools. Mistakes show up at the first model call, so run the
  agent with a scripted fake model.
- Don't write `ToolInvoker`, `OpenAIGenerator`, `AsyncPipeline` or `Agent(confirmation_strategies=...)`. Haystack 3
  doesn't have them, see the last table in `references/concept-mapping.md`.

## Output format

```
# Migration report: <name of the agent>

## Built
- <file>: <what it holds>

## Requirements
| Requirement | Status | Note |
|---|---|---|
| R1 | built | |
| R2 | built differently | <what differs and why> |
| R3 | not built | <why, and what the user can do> |

## Technical decisions
- D1 <name>: <value> -> <how it is set in the code>

## Your answers
- <the question in a few words>: <the answer> -> <what it changed in the spec, or "confirms R4">

## Not built
- <what the old code does>: <why there is no match> -> <what the user can do>

## Checked
- <what you ran and what came out, or why you did not run it>
- Compared without a model: <what you compared and what differs>
- Not compared on a model.

## Needs
- Packages that the project's dependency file doesn't list yet: <packages>
- Environment variables: <names>

## Left for you
- The old code, the LangChain packages, the dependency file and the README are as they were.
- The labels in the spec point to the old code.
- <requirements you have to decide on, and anything else the user has to do>
```
