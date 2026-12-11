# Agent or pipeline: what the old code becomes

Use this in step 1, after you have found where the agent is built.

## What you can find

The last column says whether this version of the skill can migrate that kind of code.

| In the old code | It becomes | Covered by this version of the skill |
|---|---|---|
| `create_agent(...)` from `langchain.agents` | one Haystack `Agent` | Yes |
| `create_react_agent(...)` from `langgraph.prebuilt` | one Haystack `Agent` | Yes |
| A tool of one agent that calls another agent | two `Agent`s; the first one gets the second one as a tool | Yes |
| A `StateGraph` with a model node, a tool node and an edge back to the model | one Haystack `Agent` | Yes, see `graphs.md` |
| A `StateGraph` whose nodes call models in a fixed order, with conditions between them | a Haystack `Pipeline` | Yes, see `graphs.md` |
| One chain with one model call: `LLMChain`, or `prompt \| model \| parser` | a `ChatPromptBuilder` and a ChatGenerator, called one after the other | Yes, see `legacy-langchain.md` |
| `RetrievalQA`, or several chains that run one after the other | a Haystack `Pipeline` | Yes, see `legacy-langchain.md` |
| `AgentExecutor`, `initialize_agent` | one Haystack `Agent` | Yes, see `legacy-langchain.md` |
| Code of another framework | | No |

If the code is in a row with "No", stop after step 1. Tell the user what you found and where, and that this version
of the skill does not cover it.

## How to tell them apart

- Look at how the object that gets `.invoke(...)` is made. `create_agent` and `create_react_agent` return a finished
  agent. A graph that is built by hand goes through `StateGraph(...)`, `.add_node(...)`, `.add_edge(...)` and
  `.compile()`.
- An agent decides at run time which tool it calls next. If the order of the model calls is written in the code, it is
  a workflow, even when the code calls it an agent.
- A graph can be both: a fixed order of steps, where one step is a loop of a model and its tools. That becomes a
  `Pipeline` with an `Agent` as one of its components.
- Don't go by file names or class names. Read the code that runs.

## What stays plain Python

The code around the agent is not part of the agent: the command line, an API route, a loop over inputs, the code that
reads the result. Keep it as it is, and change only the lines that build and call the agent.

One exception: a loop around the agent that answers its interrupts is part of the old approval. It goes away, see
"Human approval" in `concept-mapping.md`.

## The spec

- An agent gets a spec with `type: agent`.
- A fixed order of model calls gets a spec with `type: workflow`. Its "Execution logic" section holds the order, the
  conditions and the loops. `spec-examples/ticket-triage.md` is the pattern.
- An agent that is a tool of another agent gets a spec of its own. The first spec has an entry of the type `agent`
  whose `Location:` is the file name of the second spec.
