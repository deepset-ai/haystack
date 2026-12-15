---
name: langchain-to-haystack
description: >-
  Migrates LangChain or LangGraph code to Haystack. Use when the user asks to migrate, port, convert or rewrite
  LangChain or LangGraph code to Haystack, or to replace LangChain with Haystack. Covers agents (`create_agent`,
  `create_react_agent`, `AgentExecutor`), graphs and workflows built with `StateGraph`, and chains (`LLMChain`,
  LCEL chains written with `|`, `RetrievalQA`). Old LangChain 0.x code with memory classes is covered too. First
  writes a short spec of what the code does and waits for the user's approval. Then builds the Haystack `Agent`
  or `Pipeline` from the approved spec and reports what was built and what was not.
license: Apache-2.0
metadata:
  author: deepset
  version: "0.1"
---

## Overview

Moves LangChain or LangGraph code to Haystack 3 in two parts. First, you write down what the code does today in a
spec, and the user approves it. Then you build the Haystack code from that spec.

- Where this file says "the agent", it means the agent or the workflow that you migrate.
- Paths that start with `references/` or `scripts/` are relative to this skill's directory. In a command,
  `<skill directory>` stands for its path.
- In a command, `python` means the Python of the project's existing environment, for example `.venv/bin/python`.
  In a uv project, use `uv run --no-sync python`, and only if that environment is already set up. Don't use a
  plain `uv run python`: it can write the lock file of the project and change its environment. A plain `python`
  on the PATH can be another one, with other packages.

## Hard rules

1. **No code before approval.** Until the user has approved the spec, create and edit no file in the repository
   except the spec.
2. **Keep the behavior, not the shape.** Build what the spec says with the means Haystack has. Don't copy the
   structure of the old framework.
3. **Describe the code as it behaves**, not as it was meant. If you can't find something out, write an open question.
   Never guess.
4. **Never write a Haystack API from memory.** Look it up first, see step 3.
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
| `references/concept-mapping.md` | in step 1, once you know the code is covered. For code that becomes an `Agent`, read all of it: it says which behavior of LangChain you have to write down, and later how to build it. For code that becomes only a `Pipeline`, read the parts that its list of contents marks "always". |
| `references/graphs.md` | in step 1, when the code builds a `StateGraph`: it says how to read the graph, and later how to build the `Agent` or the `Pipeline`. Also when old chains become a `Pipeline`: then read only "A fixed order of model calls becomes a `Pipeline`". |
| `references/legacy-langchain.md` | in step 1, when the code uses a chain (`LLMChain`, `SequentialChain`, `prompt \| model \| parser`), `RetrievalQA`, `AgentExecutor`, `initialize_agent` or a memory class. Go by what the code uses, not by the installed version. |
| `references/document-search.md` | in step 1, when the code searches documents: a retriever, a vector store, embeddings, a text splitter or a document loader |
| `references/gaps.md` | in step 1, when the code uses a `checkpointer`, `interrupt`, `Command`, `Send`, a subgraph, `graph.stream` or `agent.stream` |
| `references/spec-format.md` | in step 2, before you write the spec |
| `references/spec-examples/deep-research-agent.md` | in step 2, as the pattern for the spec of an agent written from code. Its labels start at the folder that its `source` field names. Yours start at the root of the repository. |
| `references/spec-examples/ticket-triage.md` | in step 2, as the pattern for the spec of a workflow. It was not written from code, so it has no labels. Yours needs them. |
| the other files in `references/spec-examples/` | in step 2, only to see one case: `deep-research-researcher.md` is the spec of a sub-agent, `it-helpdesk-agent.md` has an entry of every type, `plain-language-editor.md` is the smallest spec |
| `references/chat-models.md` | after the stop of step 2, if the user allows the model check, and in step 3, when you pick the ChatGenerator for a model |
| `references/live-runs.md` | in step 5, only if the user said yes to model calls |

If you start at step 3 or later, for example in a new session after the user approved the spec, first load the
files that the table names for step 1.

## Workflow

Copy the six step titles as a checklist, and check each one off when it is done.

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
    it. Step 2 already needs it: the checker for the spec needs PyYAML and jsonschema, and both come with Haystack.
    First see what the install would change, with `pip install --dry-run haystack-ai` or
    `uv pip install --dry-run haystack-ai`. If it would replace a package that the old code uses, such as `openai`,
    the old code would stop working: don't install into this environment, and ask the user for an environment of
    its own for the new code.
  - Once it is installed, look at `haystack.__version__`. The reference files were checked with Haystack 3.6. Next
    to old LangChain packages you may get an older one, because they need another version of the `openai` package
    than Haystack 3.6. If so, tell the user, ask whether the new code should get an environment of its own, and
    wait for the answer. With an environment of its own, use its Python for the checker and for the new code, and
    the Python of the project for the old code. Where a reference file names an API that came later, it says in
    which version.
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
- [ ] **2. Write the spec and stop.** Load `references/spec-format.md` and the pattern spec that the table above
  names for an agent or for a workflow.
  - Write one spec per agent, workflow or index, as `<name>.md` next to its code. An agent gets `type: agent`, a
    fixed order of model calls gets `type: workflow`, and the part that fills a vector store gets `type: index`.
    A sub-agent gets a spec of its own. Name the spec after what the code does, in lowercase with hyphens, such as
    `weather-agent`. Set `source` in the header to the file or the folder of the old code.
  - For a workflow, the order of the steps, the conditions and the loops go under "Execution logic", and the
    requirements read "The workflow must ...".
  - End every requirement, every tool entry, every decision and the `Expected:` line of every example with
    `[source: path:line]` or `[inferred]`. A tool entry gets its label at the end of its sentence, before the
    `Type:` line. Paths start at the root of the repository and use forward slashes.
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
      `references/legacy-langchain.md` has more: tool arguments that are not valid JSON and the limit text in the
      memory. For a search, `references/document-search.md` has them: passages that are cut at other places, and
      a search that returns other documents;
    - `references/gaps.md` says to ask the user about something the code uses;
    - the code does something that looks unintended.

    As the default, take the one that the reference file names. If it names none, take what is closest to what the
    old code does in a normal run. A question may say what Haystack can and can't do, because the user needs that
    to decide. A limit that converts one to one needs no question.

    A question does not replace the requirement. What the old code does today is a requirement, and the question
    stands next to it, as R3 and Q1 below.
  - Example: the prompt at `app/prompts.py:5` says "Look up the order first and never promise a refund.", and the
    code sets nothing for tool errors. The spec gets:

    ```markdown
    - **R1** The agent must look up an order before it answers a question about it. [source: app/prompts.py:5]
    - **R2** The agent must not promise a refund. [source: app/prompts.py:5]
    - **R3** If a tool fails, the agent must stop with the error of the tool. [inferred]
    - **Q1** Today a failing tool stops the run, and a tool call with a missing argument goes back to the model.
      Haystack has one setting for both. Should both stop the run, or should both go back to the model? Default:
      both go back to the model.
    ```
  - Run `python -B <skill directory>/scripts/check_spec.py --from-code --root <repository root> <spec>`, and fix
    the spec until it reports no error.
  - **Stop.** Give the user:
    - the path of the spec, a summary of five lines, the statements you marked `[inferred]`, and the open
      questions;
    - what you will not build: everything the old code uses that a reference file lists under "Not covered", or
      that no reference file has. If the program can't run from its entry point without such a part, say so
      plainly: the migration then leaves no program that runs;
    - two requests that cost money, each for a yes or a no:
      1. May you check with one small call per model that the models of the old code still answer? Old projects
         often name a model that its provider has retired.
      2. May you run the examples of the spec on the real model once the new code is built? Give one line per
         example with what it needs: the number of model calls, as a range if a loop or the model decides it, and
         every other paid call, such as a web search, an embedding model or a hook that calls the model, see "One
         process per example, with a log" in `references/live-runs.md`. An index that has to be built is one more
         line.

    Ask the user to answer the questions and to approve the spec. Then wait.
  - When the user answers: write the answers into the spec, delete the answered questions, and change what the
    user wants changed. Every answer also goes into the report.
    - An answer changes a decision: write the new value, say in a "Why:" sentence that the user chose it, and keep
      the label that points to the old value.
    - An answer changes a requirement or another statement of the spec, such as a line under "Inputs and outputs":
      rewrite it to what the user chose and keep its label. One answer can touch several statements: rewrite each
      of them.
    - An answer confirms what the spec already says: only delete the question.
    - An answer settles something that the spec doesn't say yet: add it as a requirement or a decision, with the
      label of the code that the question was about, or `[inferred]` if there is none.
  - If the user said yes to the model check: do it now, before you build anything, see "Is the model still there?"
    in `references/chat-models.md`. A model that is gone becomes a new open question, and you stop again.
  - Run `python -B <skill directory>/scripts/check_spec.py --from-code --final --root <repository root> <spec>`
    and fix what it reports. A question that the user did not answer stays in the spec: don't answer it yourself.
    When no question is left, delete the heading "Open questions" too.
  - Answers alone are not an approval. If a question is still open, or the user has not said that the spec is
    approved, show what you changed, ask again, and wait. Go to step 3 only when the user has approved the spec and
    the command reports no error.
- [ ] **3. Build the Haystack code from the approved spec.**
  - Look up every Haystack API before you use it. If you have the Haystack docs MCP server, use its
    `search_haystack_docs` tool. Its name may have the name of the server in front. If you don't have it, read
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
- [ ] **4. Handle what has no direct match.** If the spec has rewrites from `references/gaps.md`, build them as the
  user approved them. If something the old code does is in no reference file, or a reference file lists it under
  "Not covered", don't invent a replacement. Leave it out, and list it in the report under "Not built" with the
  reason.
- [ ] **5. Check that it runs.**
  - Import the new modules and build the agent, with the keys of the providers set to dummy values, see hard
    rule 11. An import must not call a model or an embedder.
  - Copy the tests of the tools and point the copy at the new modules. A Haystack tool is called as
    `my_tool.invoke(city="Berlin")`, not with a dict, see "Tools" in `references/concept-mapping.md`. Tests of
    parts that are gone in that form, such as the nodes of a graph, a chain or a retriever, are written again for
    the new components. Change a copied test only where Haystack calls a
    tool or reports its error differently, or where the approved spec changed the behavior. Name each such change
    in the report. If the project has no tests, there is nothing to copy.
  - Run the new agent with a scripted fake model, see "Trying the agent without a model" in
    `references/concept-mapping.md`. Try at least: a normal run, the limit, a failing tool, and each answer of an
    approval. A tool that writes, sends or costs money runs as a stand-in in all of them. For an approval that
    edits the arguments, check which arguments the stand-in got. For a workflow, try every path from the start to
    the end, and every way a loop can end. These runs find most mistakes. If the project has tests, keep them as
    a test file next to the tests. If it has none, leave no file and describe the runs in the report.
  - Compare what can be compared without a model: the name, description and parameters of every tool as the model
    gets them, the model ID, and every message of every model call when the old and the new code run on the same
    scripted replies. The scripted LangChain model keeps the tools and the messages it gets, and the Haystack one
    the messages, see "Trying the old agent without a model" and "Trying the agent without a model" in
    `references/concept-mapping.md`. Measure both sides. Don't work out from the code what the old side sends.
  - If a check fails or a comparison shows a difference: fix the new code and run the checks again. Don't change
    the spec to make a check pass. A difference may stay only if the approved spec or a reference file says so, or
    if Haystack gives you no way to remove it. Name every difference that stays in the report.
  - If the user said yes to model calls at the stop of step 2: load `references/live-runs.md` and run every
    example of the spec once, the way that file says: one at a time, with a time limit and a log, and within the
    estimate you gave. Read each result against its `Expected:` line. If the user said no: don't ask again, and
    write under "Checked" that no example ran on a model.
  - This version of the skill does not compare the old and the new agent on a model. Say so in the report.
- [ ] **6. Report and update the spec.** Use the format below.
  - Give every requirement one status. "built": the new code does what the requirement says. "built differently":
    it does, but in a way that a caller or a user can notice, such as another error class, another text or no
    second call. "not built": it doesn't.
  - A requirement that is a rule of a prompt is "built" when the same prompt reaches the model. Say that it was
    not run on a model. A requirement that you rewrote to the user's answer is "built" too, with a note on what the
    old code did.
  - Any other statement of the spec that you built differently or not at all gets a row in the same table.
  - The reference files say in many places what to name in the report. Go through the ones you loaded once more,
    for example with `grep -n -i report <skill directory>/references/<file>`, and put in every point that fits
    this code.
  - If the build changed a technical decision, for example because a model was not available, write the new value
    into the spec.
  - A requirement that you could not build stays in the spec as it is. List it in the report and ask the user
    whether the requirement should change.
  - Leave the labels as they are. They show where each statement came from. Tell the user that they point to the
    old code. A `Location:` that names an old module gets the new module, if the thing now lives there.
  - If you changed the spec in this step, run the command with `--final` from step 2 again, and fix the spec until
    it reports no error.

## Gotchas

- A plain function in `tools=[...]` passes when the `Agent` is built and fails at the first run. Put `@tool` from
  `haystack.tools` on every tool function. A tool made with LangChain's `Tool(name=..., func=..., description=...)`
  needs more, see "A tool with one text input" in `references/legacy-langchain.md`.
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
  LangChain's `BM25Retriever` does neither, see "A search by words" in `references/document-search.md`.
- The embedders of the two libraries have different default models, and the splitters cut at other places, see
  `references/document-search.md`. Always pass the embedding model of the old code.
- A pipeline has no shared state. In a loop, carry the state as one `dict` through a `BranchJoiner`. If a component
  in a loop gets a value straight from a component outside the loop, the loop stops after the first round without
  an error, see rule 5 under "A fixed order of model calls becomes a `Pipeline`" in `references/graphs.md`.
- A plain function can't be a step of a pipeline. Write a class with `@component` and a `run` method.
- Building an `Agent` doesn't check the API key or the tools. Mistakes show up at the first model call, so run the
  agent with a scripted fake model.
- Don't write `ToolInvoker`, `OpenAIGenerator`, `AsyncPipeline` or `Agent(confirmation_strategies=...)`. Haystack 3
  doesn't have them, see "Haystack APIs that are gone" in `references/concept-mapping.md`.

## Output format

Give the report as your last message. Write it to a file only if the user asks. Keep the headings and their order.
Under a heading with nothing to report, write "None". With more than one spec, write "Requirements" and "Technical
decisions" once per spec.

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
- <differences that belong to no requirement, such as other defaults, other log lines or another error class>
- <requirements you have to decide on, and anything else the user has to do>
```
