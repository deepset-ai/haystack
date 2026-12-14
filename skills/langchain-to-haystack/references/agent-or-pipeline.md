# Agent or pipeline: what the old code becomes

Use this in step 1, after you have found where the agent is built.

## What you can find

| In the old code | It becomes | Read |
|---|---|---|
| `create_agent(...)` from `langchain.agents` | one Haystack `Agent` | `concept-mapping.md` |
| `create_react_agent(...)` from `langgraph.prebuilt` | one Haystack `Agent` | `concept-mapping.md` |
| A tool of one agent that calls another agent (a sub-agent) | two `Agent`s; the first one gets the second one as a tool | `concept-mapping.md` |
| A `StateGraph` with a model node, a tool node and an edge back to the model | one Haystack `Agent` | `graphs.md` |
| A `StateGraph` whose nodes call models in a fixed order, with conditions between them | a Haystack `Pipeline` | `graphs.md` |
| One chain with one model call: `LLMChain`, or `prompt \| model \| parser` | a `ChatPromptBuilder` and a ChatGenerator, called one after the other | `legacy-langchain.md` |
| `RetrievalQA`, or several chains that run one after the other | a Haystack `Pipeline` | `legacy-langchain.md` |
| `AgentExecutor`, `initialize_agent` | one Haystack `Agent` | `legacy-langchain.md` |
| The code that loads, splits and embeds documents and fills a vector store | a Haystack `Pipeline` for the index | `document-search.md` |

A sub-agent gets a spec of its own. The spec of the first agent has an entry of the type `agent` whose `Location:`
is the file name of the second spec.

Anything else is not covered by this version of the skill: code of another framework, or a project without
LangChain or LangGraph code. Stop. Tell the user what you found and where, and that it is not covered.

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
reads the result. Leave it in the old files as it is. If such code is in the module that builds the agent, copy it
into `<old module>_haystack.py` too, and change there only the lines that build and call the agent. A caller in
another module stays as it is: say in the report under "Left for you" which of its lines the user has to change.

One exception: a loop around the agent that answers its interrupts is part of the old approval. It goes away, see
"Human approval" in `concept-mapping.md`.
