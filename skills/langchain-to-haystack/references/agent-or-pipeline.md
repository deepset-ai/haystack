# Agent or pipeline: what the old code becomes

Use this in step 1, after you have found where the agent is built.

## What you can find

| In the old code | It becomes | Covered |
|---|---|---|
| `create_agent(...)` from `langchain.agents` | one Haystack `Agent` | Yes |
| `create_react_agent(...)` from `langgraph.prebuilt` | one Haystack `Agent` | Yes |
| A tool of one agent that calls another agent | two `Agent`s; the first one gets the second one as a tool | Yes |
| A `StateGraph` with a model node, a tool node and an edge back to the model | one Haystack `Agent` | Not yet |
| A `StateGraph` whose nodes call models in a fixed order, with conditions between them | a Haystack `Pipeline` | Not yet |
| A chain: `LLMChain`, or `prompt \| model \| parser` | a Haystack `Pipeline` | Not yet |
| `AgentExecutor`, `initialize_agent` | one Haystack `Agent` | Not yet |

If the code is in a row with "Not yet", stop after step 1. Tell the user what you found and where, and that this
version of the skill does not cover it.

## How to tell them apart

- Look at how the object that gets `.invoke(...)` is made. `create_agent` and `create_react_agent` return a finished
  agent. A graph that is built by hand goes through `StateGraph(...)`, `.add_node(...)`, `.add_edge(...)` and
  `.compile()`.
- An agent decides at run time which tool it calls next. If the order of the model calls is written in the code, it is
  a workflow, even when the code calls it an agent.
- Don't go by file names or class names. Read the code that runs.

## What stays plain Python

The code around the agent is not part of the agent: the command line, an API route, a loop over inputs, the code that
reads the result. Keep it as it is, and change only the lines that build and call the agent.

One exception: a loop around the agent that answers its interrupts is part of the old approval. It goes away, see
"Human approval" in `concept-mapping.md`.

## The spec

- An agent gets a spec with `type: agent`.
- An agent that is a tool of another agent gets a spec of its own. The first spec has an entry of the type `agent`
  whose `Location:` is the file name of the second spec.
