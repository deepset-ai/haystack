---
name: langchain-to-haystack
description: >-
  Migrates LangChain or LangGraph code to Haystack. Use when the user asks to migrate, port, convert or rewrite
  LangChain or LangGraph code to Haystack, or to replace LangChain with Haystack. Covers agents (`create_agent`,
  `create_react_agent`, `AgentExecutor`), graphs and workflows built with `StateGraph`, and chains (`LLMChain`,
  LCEL chains written with `|`, `RetrievalQA`). Old LangChain 0.x code with memory classes is covered too. First
  writes a short spec of what the code does and waits for the user's approval. Then builds the Haystack `Agent`
  or `Pipeline` from the approved spec, compares its behavior with the old code, and reports what was built and
  what was not.
license: Apache-2.0
metadata:
  author: deepset
  version: "0.1"
---

## Overview

Moves LangChain or LangGraph code to Haystack 3 in two parts. First, you write down what the code does today in a
spec, and the user approves it. Then you build the Haystack code from that spec. Before you build, you record how
the old code behaves, and after it you compare the new code with that record.

- Where this file says "the agent", it means the agent or the workflow that you migrate.
- Paths that start with `references/` or `scripts/` are relative to this skill's directory. In a command,
  `<skill directory>` stands for its path.
- In a command, `python` means the Python of the project's existing environment, for example `.venv/bin/python`.
  In a uv project, use `uv run --no-sync python`, and only if that environment is already set up. Don't use a
  plain `uv run python`: it can write the lock file of the project and change its environment. A plain `python`
  on the PATH can be another one, with other packages.
- What the scripts need:
  - `scripts/check_spec.py`: PyYAML and jsonschema. Both come with Haystack.
  - `scripts/behavior_record.py` and `scripts/compare_runs.py`: only the standard library, on Python 3.9 or later.
  - `scripts/record_langchain.py`: the LangChain of the project, 0.0.170 or later, on Python 3.9 or later.
  - `scripts/record_haystack.py`: `haystack-ai` 3.4.1 or later.
- The reference files were checked with Haystack 3.6, LangChain 1.5 and LangGraph 1.3. `legacy-langchain.md` and
  `document-search.md` were checked with LangChain 0.3.

## Hard rules

1. **No code before approval.** Until the user has approved the spec, create and edit no file in the repository
   except the spec.
2. **Keep the behavior, not the shape.** Build what the spec says with the means Haystack has. Don't copy the
   structure of the old framework.
3. **Describe the code as it behaves**, not as it was meant. If you can't find something out, write an open question.
   Never guess.
4. **Never write a Haystack API from memory.** Look it up first, see step 4.
5. **Move the code of tools as it is.** Keep what the model reads about every tool: its name, its description, and
   the names and types of its arguments. Change a tool only where the approved spec says so.
6. **Only names of secrets.** No key, token or password goes into the spec, the code or the report.
7. **No model call without the user's OK.** Running the old or the new agent on a real model costs money. So
   does a call to an embedding model.
8. **Don't call two things "the same" when you didn't compare them.** Say what you compared and how.
9. **Leave the old code, the dependency files and the README as they are.** The user changes them. Install a
   package into the environment only, not with `uv add` or `poetry add`: those change the dependency files.
10. **Don't change an approved requirement on your own.** If you can't build one, report it and ask.
11. **A scripted run changes nothing and costs nothing.** A scripted model replaces only the model. The tools,
    the embedders and the code that runs at import are still the real ones. Before every scripted run of the old
    or the new code, follow "Scripted runs that are safe" in `references/concept-mapping.md`.

## When to load what

| Load | When |
|---|---|
| `references/agent-or-pipeline.md` | in step 1, before you decide what the code becomes |
| `references/concept-mapping.md` | in step 1, once you know the code is covered. Its list of contents says which parts to read. |
| `references/graphs.md` | in step 1, when the code builds a `StateGraph`, or when old chains become a `Pipeline` |
| `references/legacy-langchain.md` | in step 1, when the code uses a chain (`LLMChain`, `SequentialChain`, `prompt \| model \| parser`), `RetrievalQA`, `AgentExecutor`, `initialize_agent` or a memory class. Go by what the code uses, not by the installed version. |
| `references/document-search.md` | in step 1, when the code searches documents: a retriever, a vector store, embeddings, a text splitter or a document loader |
| `references/gaps.md` | in step 1, when the code uses a `checkpointer`, `interrupt`, `Command`, `Send`, a subgraph, `graph.stream` or `agent.stream` |
| `references/spec-format.md` and `references/spec-from-code.md` | in step 2, before you write the spec |
| `references/spec-examples/deep-research-agent.md` | in step 2, as the pattern for the spec of an agent |
| `references/spec-examples/ticket-triage.md` | in step 2, as the pattern for the spec of a workflow |
| the other files in `references/spec-examples/` | in step 2, only to see one case. `references/spec-format.md` says what each one shows. |
| `references/chat-models.md` | in step 4, when you pick the ChatGenerator for a model. Also after the stop of step 2, if the user allows the model check. |
| `references/behavior-check.md` | in step 1, before you try the old code with the scripted model. In step 3, before you record the old code. In step 6, when you compare the new code with it. |
| `references/live-runs.md` | at the stop of step 2, only its part "One process per example, with a log", for the estimate. All of it in step 3 and in step 6, each time only if the user said yes to that run on the model. |
| `references/report.md` | in step 7, before you write the report |

If you start at step 3 or later, for example in a new session after the user approved the spec, first load the
files that the table names for step 1.

## Workflow

Copy the seven step titles as a checklist, and check each one off when it is done.

- [ ] **1. Take inventory.** Change no file of the project.
  - Find where the agent is built and where it is called. Leave out virtual environments and this skill's folder:
    `grep -rnE "create_agent\(|create_react_agent\(|StateGraph\(|AgentExecutor\(|initialize_agent\(|LLMChain\(|RetrievalQA|\.invoke\(|\.run\(|\.stream\(" --include='*.py' --exclude-dir=.venv --exclude-dir=venv --exclude-dir=site-packages --exclude-dir=.claude --exclude-dir=.agents .`
  - Note the installed versions of `langchain`, `langgraph` and `haystack-ai`, and the pins in `pyproject.toml` or
    `requirements.txt`. If the LangChain packages of the project are not installed, ask the user whether you may
    install the pinned versions. If the user says no, don't run the old code: take its defaults from the reference
    files, and say under "Checked" in the report that the old code was not run.
  - Decide what the code becomes with `references/agent-or-pipeline.md`.
    - Not covered: tell the user what you found and where, and stop.
    - Covered: load `references/concept-mapping.md`, and every other file that the table above names for step 1
      and that fits the code.
  - If `haystack-ai` is not installed in the environment of the project, ask the user now whether you may install
    it. Step 2 already needs it, for the checker of the spec.
    First see what the install would change, with `pip install --dry-run haystack-ai` or
    `uv pip install --dry-run haystack-ai`. If it would replace a package that the old code uses, such as `openai`,
    the old code would stop working: don't install into this environment, and ask the user for an environment of
    its own for the new code.
  - Once it is installed, look at `haystack.__version__`. Next to old LangChain packages you may get an older
    Haystack than the one that the reference files were checked with, see the Overview, because they need another
    version of the `openai` package. If so, tell the user, ask whether the new code should get an environment of
    its own, and wait for the answer. With an environment of its own, use its Python for the checker and for the
    new code, and the Python of the project for the old code. Where a reference file names an API that came later,
    it says in which version.
  - Follow one real request from the entry point to the answer. Read every function on the way.
  - Write down, each with `file:line`: the model and its parameters, the system prompt, every tool (what it does,
    what it changes, which secret it needs), the structured output, every middleware, state and memory (checkpointer,
    `thread_id`), limits, the names of environment variables, who calls the agent and what they read from the
    result, and the tests.
  - Some behavior is not in the project's code. It comes from the defaults of LangChain: what happens when a tool
    fails, at the limit, or when the final answer doesn't fit its format. The reference files say what to look
    for. Check it in the installed version. To see what the old code does in such a case, you may run it with a
    fake model that you script, see "Trying the old agent without a model" in `references/concept-mapping.md`, and
    for a chain "Trying an old chain without a model" in `references/legacy-langchain.md`. You may also run a
    Haystack snippet to check what you are about to say in an open question. Call no real model and leave no file
    behind. Hard rule 11 holds for these runs too: the old code can call a paid service or write something as
    soon as it is imported.
- [ ] **2. Write the spec and stop.** Load `references/spec-format.md`, `references/spec-from-code.md` and the
  pattern spec that the table above names for an agent or for a workflow.
  - Write one spec per agent, workflow or index, as `<name>.md` next to its code. `references/spec-from-code.md`
    says how: what becomes a requirement, a tool entry or a technical decision, which label every statement
    gets, and when to write an open question with a default.
  - Run `python -B <skill directory>/scripts/check_spec.py --from-code --root <repository root> <spec>`, and fix
    the spec until it reports no error.
  - **Stop.** Give the user:
    - the path of the spec, a summary of five lines, the statements you marked `[inferred]`, and the open
      questions;
    - what you will not build: everything the old code uses that a reference file lists under "Not covered", or
      that no reference file has. If the program can't run from its entry point without such a part, say so
      plainly: the migration then leaves no program that runs;
    - three requests that cost money, each for a yes or a no:
      1. May you check with one small call per model that the models of the old code still answer? Old projects
         often name a model that its provider has retired.
      2. May you run the examples of the spec once on the old code with the real model, before you build anything?
         That records how the old code behaves today. The new code then runs on the recorded replies, which costs
         nothing, see step 3. Without request 1, a retired model only shows up here.
      3. May you run the examples of the spec on the real model once the new code is built?

      For requests 2 and 3, give one line per example with what it needs: the number of model calls, as a range if
      a loop or the model decides it, and every other paid call, such as a web search, an embedding model or a hook
      that calls the model, see "One process per example, with a log" in `references/live-runs.md`. An index that
      has to be built is one more line. For request 2, also name every tool that writes or sends something: in
      that run it does so for real.

    Ask the user to answer the questions and to approve the spec. Then wait.
  - When the user answers: write the answers into the spec, the way "When the user answers" in
    `references/spec-from-code.md` says.
  - If the user said yes to the model check: do it now, before you build anything, see "Is the model still there?"
    in `references/chat-models.md`. A model that is gone becomes a new open question, and you stop again.
  - Run `python -B <skill directory>/scripts/check_spec.py --from-code --final --root <repository root> <spec>`
    and fix what it reports.
  - Answers alone are not an approval. If a question is still open, or the user has not said that the spec is
    approved, show what you changed, ask again, and wait. Go to step 3 only when the user has approved the spec and
    the command reports no error.
- [ ] **3. Record how the old code behaves.** Load `references/behavior-check.md`. Change no file of the project:
  everything of this step stays in one folder in the temporary folder of the system. Tell the user its path.
  - Write the scenario file: one scenario per example of the spec, and one for every case that a requirement is
    about, such as the limit, a failing tool, each answer of an approval, and a final answer that doesn't fit its
    format. For a workflow, write one for every path from the start to the end and for every way a loop can end.
  - Run the old code on every scenario with the scripted model of `scripts/record_langchain.py`, and keep the
    record. This costs nothing. Hard rule 11 holds: a tool that writes, sends or costs money runs as a stand-in.
  - Read the record before you go on: `python -B <skill directory>/scripts/behavior_record.py <record>` prints one
    line per run. A run that ended as `error` because of your script, or a scenario that ran out of replies, is a
    mistake in the scenario file or in the script: fix it and run again.
  - If the user said yes to request 2 at the stop of step 2: load `references/live-runs.md` and run every example
    once on the old code with the real model, with the listener of `scripts/record_langchain.py`. Keep that record
    too. If the user said no, don't ask again.
  - If the old code can't run, because its packages are not installed and the user said no to installing them:
    skip this step. Write the scenario file anyway, for step 6.
- [ ] **4. Build the Haystack code from the approved spec.**
  - Look up every Haystack API before you use it. If the Haystack docs MCP server is connected, use its `search_haystack_docs`. If you don't have it, read
    `https://docs.haystack.deepset.ai` or the installed package
    (`python -c "import haystack; print(haystack.__file__)"`). Where the docs and the installed package differ,
    the installed package is right.
  - Put the new code next to the old code, in new modules named `<old module>_haystack.py`. Don't import from an
    old module that imports LangChain. Copy the data that the tools use together with the tools. An old module
    without LangChain, such as one with prompts or constants, is used by both.
  - Keep what callers pass in and what they get back.
  - A new module does no paid work and changes nothing when it is imported: it runs no pipeline, no embedder and
    no model at module level. Put such work into a function that takes the ChatGenerators and the embedders as
    arguments. If the old code did it at import, the new code does it at the first use. Report that as "built
    differently".
  - Copy the text of the system prompt as it is. Two entries in the Gotchas change it: `{{`, `{%` or `{#` in the
    text, and a template of old LangChain. Copy the tools as they are.
  - For a `StateGraph` and for every `Pipeline`, follow the rules in `references/graphs.md`.
  - Pick the ChatGenerator with `references/chat-models.md` and carry over every model parameter.
  - If the new code needs a package that is not installed, such as the package of a ChatGenerator, ask the user
    before you install it.
- [ ] **5. Handle what has no direct match.** If the spec has rewrites from `references/gaps.md`, build them as the
  user approved them. If something the old code does is in no reference file, or a reference file lists it under
  "Not covered", don't invent a replacement. Leave it out, and list it in the report under "Not built" with the
  reason.
- [ ] **6. Check that it runs, and compare it with the old code.**
  - Import the new modules and build the agent, with the keys of the providers set to dummy values, see hard
    rule 11. An import must not call a model or an embedder.
  - Copy the tests of the tools and point the copy at the new modules. A Haystack tool is called as
    `my_tool.invoke(city="Berlin")`, not with a dict, see "Tools" in `references/concept-mapping.md`. Tests of
    parts that are gone in that form, such as the nodes of a graph, a chain or a retriever, are written again for
    the new components. Change a copied test only where Haystack calls a
    tool or reports its error differently, or where the approved spec changed the behavior. Name each such change
    in the report. If the project has no tests, there is nothing to copy.
  - Run the new code on the scenario file of step 3 with `scripts/record_haystack.py`, see
    `references/behavior-check.md`: the same scenarios as the old code, with the same tools as stand-ins. A tool
    that writes, sends or costs money runs as a stand-in in all of them. Read the record: these runs find most
    mistakes. For an approval that edits the arguments, check which arguments the stand-in got.
  - If the project has tests, also keep the runs of the examples and of the limit as a test file next to the
    tests, written with `MockChatGenerator` alone, see "Trying the agent without a model" in
    `references/concept-mapping.md`. If it has none, leave no file.
  - Compare the record of the new code with the record of the old code:
    `python -B <skill directory>/scripts/compare_runs.py <record of the old code> <record of the new code>`. It
    prints one status per behavior: `same`, `different` or `not compared`. Both sides are measured this way. Don't
    work out from the code what the old side sends. If step 3 could not run the old code, there is nothing to
    compare with: say so in the report.
  - If step 3 recorded the old code on the real model: run the new code on the replies of that record, and compare
    the two records the same way. This costs nothing.
  - Compare the model ID and the model parameters by reading both sides. A scripted run doesn't show them.
  - If a check fails or a comparison shows a difference: fix the new code and run the checks again. Don't change
    the spec, a scenario or a record to make a check pass. A difference may stay only if the approved spec or a
    reference file says so, or if Haystack gives you no way to remove it. Name every difference that stays in the
    report.
  - If the user said yes to request 3 at the stop of step 2: load `references/live-runs.md` and run every example
    of the spec once on the new code, the way that file says: one at a time, with a time limit and a log, and
    within the estimate you gave. Read each result against its `Expected:` line. If the user said no: don't ask
    again, and write under "Checked" that no example ran on a model with the new code.
- [ ] **7. Report and update the spec.** Load `references/report.md`. It has the format of the report, and says
  which status a requirement gets and how to fill the table "Compared with the old code". The report is your last
  message.
  - If the build changed a technical decision, for example because a model was not available, write the new value
    into the spec.
  - A requirement that you could not build stays in the spec as it is. List it in the report and ask the user
    whether the requirement should change.
  - Leave the labels as they are. They show where each statement came from. Tell the user that they point to the
    old code. A `Location:` that names an old module gets the new module, if the thing now lives there.
  - If you changed the spec in this step, run the command with `--final` from step 2 again, and fix the spec until
    it reports no error.

## Gotchas

Each of these goes wrong without an error when the code is built, or looks the same in both frameworks and is not.
The place named says what to do.

- A plain function in `tools=[...]` fails only at the first run: "Tools" in `references/concept-mapping.md`. For
  LangChain's `Tool(name=..., func=..., description=...)`: "A tool with one text input" in
  `references/legacy-langchain.md`.
- `recursion_limit` and `max_agent_steps` don't count the same thing, and Haystack raises nothing at its limit:
  "Limits" in `references/concept-mapping.md`.
- Haystack has one switch for every failed tool call, and it doesn't convert tool arguments: "Tools" in
  `references/concept-mapping.md`. For an `AgentExecutor`: "Agents" in `references/legacy-langchain.md`.
- `StructuredOutputHook` only reads the final answer, and `result["structured_output"]` can be `None` or missing:
  "Structured output" in `references/concept-mapping.md`.
- Approval has no pause and resume in Haystack: "Human approval" in `references/concept-mapping.md`.
- The system prompt is a Jinja2 template, so `{{`, `{%` or `{#` in the text break the run: "The agent" in
  `references/concept-mapping.md`.
- A template of old LangChain can't be copied as it is: "Prompts" in `references/legacy-langchain.md`.
- `InMemoryBM25Retriever`, the default embedding models and the splitters don't behave like LangChain's:
  `references/document-search.md`.
- A pipeline has no shared state, a loop can stop after its first round without an error, and a plain function
  can't be a step: the rules under "A fixed order of model calls becomes a `Pipeline`" in `references/graphs.md`.
- `ToolInvoker`, `OpenAIGenerator`, `AsyncPipeline` and `Agent(confirmation_strategies=...)` are gone in
  Haystack 3: "Haystack APIs that are gone" in `references/concept-mapping.md`.
- Building an `Agent` doesn't check the API key or the tools. Mistakes show up at the first model call, so run the
  agent with a scripted model first.
