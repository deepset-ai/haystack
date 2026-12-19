# Things with no direct match

Load this when the inventory found one of these. Read only the entries that the old code uses. Checked against
Haystack 3.6 and LangGraph 1.3.

- A saved conversation: `checkpointer` and `thread_id`
- A pause in the middle: `interrupt()`, `interrupt_before`, `interrupt_after`, `Command(resume=...)`
- A node that picks the next node: `Command(goto=..., update=...)`
- One call per item of a list: `Send`
- A graph inside a graph: a subgraph as a node
- Results while the graph runs: `graph.stream(...)`
- Looking into or changing a stored run: `get_state`, `update_state`, `get_state_history`

For each entry that the old code uses, write the old behavior into the spec. Then:

- If the entry has "Ask the user": add an open question with the "In Haystack" part as its default. In the report
  the requirement is "built differently".
- If the entry says "nothing for the caller": add no question. In the report the requirement is "built".
- If the entry says "not built" for the case you have, or the user's answer leads there: build nothing for it. In
  the report the requirement is "not built", and the thing also goes under "Not built".

## A saved conversation: `checkpointer` and `thread_id`

- **First find out what it is for.** Follow where the `thread_id` comes from. If every call gets a new one and no
  code reads the stored state, nothing is carried over: write no requirement, add no question, and say in the
  report that the checkpointer was not needed. The rewrite below is for a conversation, which is a list of
  messages. If the stored state of a graph holds other fields that a later call reads, they have no rewrite:
  report them as "not built".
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
  - **An approval before a tool:** `ConfirmationHook`, see "Human approval" in `concept-mapping.md`. It asks
    inside the run.
  - **A question to the user between two steps of a workflow:** cut the pipeline in two at that point. A function
    runs the first pipeline, asks, and runs the second one with the answer.
- **What changes:** the caller has to stay alive while it waits for the answer.
- **Ask the user:** whether waiting inside one call is fine. If the answer can come hours later or in another
  process, report the pause as "not built".

## A node that picks the next node: `Command(goto=..., update=...)`

This has a match and changes nothing for the caller. Build it as a condition, see rule 4 under "A fixed order of
model calls becomes a `Pipeline`" in `graphs.md`.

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
            summaries.append(self.chat_generator.run(messages=prompt)["replies"][0].text or "")
        return {"summaries": summaries}
```

- **What changes:** the items run one after the other, so the run takes longer. The order of the results is the order
  of the list.
- **Ask the user:** whether one after the other is fine.

## A graph inside a graph: a subgraph as a node

- **In LangGraph:** a compiled graph is added as a node of another graph.
- **In Haystack:** if the inner graph is a loop of a model and its tools, it is an `Agent`, and an `Agent` can be a
  component of a pipeline. If it is a fixed order of steps, add its components to the same pipeline. Wrap a
  pipeline of its own in a `SuperComponent` only if the inner graph is used in more than one place. Look it up.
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
