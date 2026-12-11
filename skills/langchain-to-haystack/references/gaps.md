# Things with no direct match

Load this when the inventory found one of the things below. Each entry says what it does in LangGraph, what to build
in Haystack, what changes, and what to ask the user. Checked against Haystack 3.6 and LangGraph 1.3.

Every entry here changes behavior. So for each one that the old code uses: write the old behavior into the spec, add
an open question with the rewrite below as its default, and list it in the report as "built differently".

If the old code uses something that is neither here nor in `concept-mapping.md`, don't invent a replacement. List it
in the report under "Not built".

## A saved conversation: `checkpointer` and `thread_id`

- **In LangGraph:** the graph stores its state under a `thread_id`. The next call with the same `thread_id` goes on
  with the old messages.
- **In Haystack:** nothing is stored. The caller keeps the messages and passes them in again.

```python
from haystack.dataclasses import ChatMessage, ChatRole

first = agent.run(messages=[ChatMessage.from_user("My name is Ada.")])
history = [message for message in first["messages"] if message.role != ChatRole.SYSTEM]
second = agent.run(messages=[*history, ChatMessage.from_user("What is my name?")])
```

- **What changes:** the caller owns the history. Leave the system message out, as above. The agent adds it on every
  run, so the model would get it twice.
- **Ask the user:** where the history should live between two calls: in memory, as with `InMemorySaver`, or in a
  store of their own. A database that the old checkpointer wrote to is not read by this.

A checkpointer that is only there because an approval needs it has nothing to carry over, see "Human approval" in
`concept-mapping.md`.

## A pause in the middle: `interrupt()`, `interrupt_before`, `interrupt_after`

- **In LangGraph:** the run stops at that point and returns. A later call with `Command(resume=...)` goes on from
  there, also in another process, because the checkpointer has the state.
- **In Haystack:** a run can't stop and go on later.
  - **An approval before a tool:** `ConfirmationHook`, see `concept-mapping.md`. It asks inside the run.
  - **A question to the user between two steps of a workflow:** cut the pipeline in two at that point. A function
    runs the first pipeline, asks, and runs the second one with the answer.
- **What changes:** the caller has to stay alive while it waits for the answer.
- **Ask the user:** whether waiting inside one call is fine. If the answer can come hours later or in another
  process, report the pause as "not built".

## A node that picks the next node: `Command(goto=..., update=...)`

- **In LangGraph:** a node returns where to go next, together with its changes to the state.
- **In Haystack:** a component with one output per target. It fills only the output of the target it picks.

```python
from haystack import component


@component
class Decide:
    @component.output_types(billing=str, technical=str)
    def run(self, ticket: str) -> dict[str, str]:
        return {"billing": ticket} if "invoice" in ticket else {"technical": ticket}
```

- **What changes:** nothing for the caller. The targets have to be known when the pipeline is built.

## One call per item of a list: `Send`

- **In LangGraph:** a condition returns one `Send` per item, and the target node runs once per item, at the same
  time.
- **In Haystack:** a pipeline has a fixed set of components, so it can't add runs for a list. Put the loop inside one
  component that holds the ChatGenerator.

```python
from haystack import component
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat.types import ChatGenerator
from haystack.dataclasses import ChatMessage


@component
class SummarizeEach:
    def __init__(self, chat_generator: ChatGenerator) -> None:
        self.chat_generator = chat_generator
        self.prompt_builder = ChatPromptBuilder(template=[ChatMessage.from_user("Summarize: {{ text }}")])

    @component.output_types(summaries=list[str])
    def run(self, texts: list[str]) -> dict[str, list[str]]:
        summaries = []
        for text in texts:
            prompt = self.prompt_builder.run(text=text)["prompt"]
            summaries.append(self.chat_generator.run(messages=prompt)["replies"][0].text)
        return {"summaries": summaries}
```

- **What changes:** the items run one after the other, so the run takes longer. The order of the results is the order
  of the list.
- **Ask the user:** whether one after the other is fine.

## A graph inside a graph: a subgraph as a node

- **In LangGraph:** a compiled graph is added as a node of another graph.
- **In Haystack:** if the inner graph is a loop of a model and its tools, it is an `Agent`, and an `Agent` can be a
  component of a pipeline. If it is a fixed order of steps, add its components to the same pipeline, or wrap a
  pipeline of its own in a `SuperComponent`. Look it up.
- **What changes:** nothing for the caller.

## Results while the graph runs: `graph.stream(...)`

- **In LangGraph:** `stream_mode` picks what comes out: the state after each node, the changes of each node, or the
  text of the model as it is written.
- **In Haystack:** `streaming_callback=...` on a ChatGenerator or an `Agent` gives the text as it is written. There
  is no match for the state after each node.
- **Ask the user:** what the caller does with the stream. If it only shows the text, the callback is enough. If it
  reads the state after each node, report it as "not built".

## Looking into or changing a stored run: `get_state`, `update_state`, `get_state_history`

- **In LangGraph:** the caller reads or changes the stored state of a thread, also from an earlier point.
- **In Haystack:** no match. Report it as "not built".
