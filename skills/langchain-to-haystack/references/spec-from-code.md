# Writing the spec from the code

Use this in step 2, next to `spec-format.md` and the pattern spec. `spec-format.md` says what a spec looks like. This
file says how the old code becomes one, when to write an open question, and what to do with the answers of the
user.

## The file

- Write one spec per agent, workflow or index, as `<name>.md` next to its code. An agent gets `type: agent`, a
  fixed order of model calls gets `type: workflow`, and the part that fills a vector store gets `type: index`.
  A sub-agent gets a spec of its own. Name the spec after what the code does, in lowercase with hyphens, such as
  `weather-agent`. Set `source` in the header to the file or the folder of the old code.
- A requirement reads "The agent must ...", "When ..., the agent must ..." or "If ..., the agent must ...". The
  checker refuses another form.
- For a workflow, the order of the steps, the conditions and the loops go under "Execution logic", and the
  requirements read "The workflow must ...".
- End every requirement, every tool entry, every decision and the `Expected:` line of every example with
  `[source: path:line]` or `[inferred]`. A tool entry gets its label at the end of its sentence, before the
  `Type:` line. Paths start at the root of the repository and use forward slashes.
- The pattern specs differ from yours in their labels. The labels of `spec-examples/deep-research-agent.md` start at
  the folder that its `source` field names. Yours start at the root of the repository.
  `spec-examples/ticket-triage.md` was not written from code, so it has no labels. Yours needs them.

## From code to statements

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

## Open questions

Write an open question, with a default, when:

- you can't find something out;
- something can't be carried over as it is. The usual cases are in `concept-mapping.md`: tool errors, which
  Haystack can't keep apart the way LangChain does; tool arguments, which Haystack doesn't check before a tool
  runs; what the model reads about a tool; a reply with no text and no tool call; a limit whose count starts again
  after an approval; and a text that names the old limit. For old LangChain, `legacy-langchain.md` has more: tool
  arguments that are not valid JSON and the limit text in the memory. For a search, `document-search.md` has them:
  passages that are cut at other places, and a search that returns other documents;
- `gaps.md` says to ask the user about something the code uses;
- the code does something that looks unintended.

As the default, take the one that the reference file names. If it names none, take what is closest to what the old
code does in a normal run. A question may say what Haystack can and can't do, because the user needs that to
decide. A limit that converts one to one needs no question.

A question does not replace the requirement. What the old code does today is a requirement, and the question
stands next to it, as R3 and Q1 below.

Example: the prompt at `app/prompts.py:5` says "Look up the order first and never promise a refund.", and the code
sets nothing for tool errors. The spec gets:

```markdown
- **R1** The agent must look up an order before it answers a question about it. [source: app/prompts.py:5]
- **R2** The agent must not promise a refund. [source: app/prompts.py:5]
- **R3** If a tool fails, the agent must stop with the error of the tool. [inferred]
- **Q1** Today a failing tool stops the run, and a tool call with a missing argument goes back to the model.
  Haystack has one setting for both. Should both stop the run, or should both go back to the model? Default:
  both go back to the model.
```

## When the user answers

Write the answers into the spec, delete the answered questions, and change what the user wants changed. Every
answer also goes into the report.

- An answer changes a decision: write the new value, say in a "Why:" sentence that the user chose it, and keep
  the label that points to the old value.
- An answer changes a requirement or another statement of the spec, such as a line under "Inputs and outputs":
  rewrite it to what the user chose and keep its label. One answer can touch several statements: rewrite each
  of them.
- An answer confirms what the spec already says: only delete the question.
- An answer settles something that the spec doesn't say yet: add it as a requirement or a decision, with the
  label of the code that the question was about, or `[inferred]` if there is none. Put it at the end of its
  list, with the next number: the checker wants the numbers in order.
- A question that the user did not answer stays in the spec: don't answer it yourself. When no question is left,
  delete the heading "Open questions" too.
