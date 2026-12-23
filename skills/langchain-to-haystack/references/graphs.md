# Hand-written graphs: from a `StateGraph` to Haystack

Use this when the old code builds its graph with `StateGraph(...)`. The part "A fixed order of model calls becomes
a `Pipeline`" is also for old chains that become a `Pipeline`.

## Contents

- Read the graph first: what to write down in step 1
- A loop of a model and its tools becomes one `Agent`
- A fixed order of model calls becomes a `Pipeline`
  - The rules: nodes, conditions, loops, structured output, the state, the entry point
  - Example: a ticket triage with a loop
  - Running the pipeline: run data, the result, prompt variables, `ConditionalRouter`, the run limit, errors
  - Checking it in step 6: without a model, and the old tests

## Read the graph first

In step 1, write down with `file:line`:

- every node (`add_node`): does it call a model, with or without tools, and which fields of the state does it read
  and write?
- every edge (`add_edge`) and every condition (`add_conditional_edges`, or a node that returns `Command(goto=...)`)
- the state class: its fields, and which of them have a reducer, such as `Annotated[list[str], operator.add]`
- every path from `START` to `END`, and every loop with the condition that ends it
- how the graph is called: the first state, and the `config` (`recursion_limit`, `thread_id`)
- what `compile(...)` gets: a `checkpointer`, `interrupt_before`, `interrupt_after`

If the code sets no `recursion_limit`, the limit comes from the installed LangGraph: 25 graph steps with
LangGraph 1.0.2, and 10,007 with LangGraph 1.3. "Limits" in `concept-mapping.md` says how to find it. If the loops
of the workflow end by their own condition before that number, the limit is only a guard: leave it out of the spec.
If a loop can reach it, the run ends with `GraphRecursionError` there: write that into the spec as `[inferred]`.

Then decide with `agent-or-pipeline.md`: a loop of a model and its tools becomes an `Agent`, a fixed order of model
calls becomes a `Pipeline`. For `checkpointer`, `interrupt`, `Send`, a subgraph or `graph.stream`, load `gaps.md`.

## A loop of a model and its tools becomes one `Agent`

You can tell it by these parts: a node that calls a model with `bind_tools(...)`, a `ToolNode`, a condition that goes
to the tools when the last message has tool calls (`tools_condition` or a function of your own), and an edge from the
tools back to the model. The four parts together are one Haystack `Agent`. Build it with `concept-mapping.md`.

| In the graph | In Haystack |
|---|---|
| the model node with `bind_tools(TOOLS)`, the `ToolNode(TOOLS)` and the edges between them | `Agent(chat_generator=..., tools=[...])` |
| `SystemMessage(PROMPT)` that the model node puts in front of the messages | `system_prompt=PROMPT` |
| `recursion_limit` | `max_agent_steps`. A round is two graph steps, see "Limits" in `concept-mapping.md`. |
| a state field that counts tool calls or steps | `result["tool_call_counts"]`, a `dict` from tool name to count, and `result["step_count"]` |
| a state field that a tool fills | `state_schema` on the `Agent` and `outputs_to_state` on the tool. Look them up. |
| the final state that `graph.invoke(...)` returns | a `dict` that you build with the keys the callers read |
| a node that runs once before or after the loop | plain Python before or after `agent.run(...)` |

- `result["messages"]` starts with the system message. The final state of the graph doesn't have it, because the
  model node only adds it for the call. Leave it out of what you return, if the callers read the messages.
- The messages are `ChatMessage` objects. `.text` is `None` on a message that only has tool calls, where LangChain
  gives an empty text.
- With plain functions in `bind_tools([...])`, the model reads other descriptions of the tools than in Haystack, see
  "Tools" in `concept-mapping.md`.

## A fixed order of model calls becomes a `Pipeline`

### The rules

1. **A node that calls a model** becomes a `ChatPromptBuilder` and a ChatGenerator, connected with
   `prompt -> messages`. A `ChatPromptBuilder` changes the text a little: a template with `{% message %}` blocks
   strips the spaces and newlines at both ends of every message and fails on an empty one, a template that is a
   list of messages drops one newline at the end of each, and both read `{{` in the text as a variable. A
   difference in spaces and newlines at the ends of a message may stay: name it in the report. Build the list of
   `ChatMessage` objects in a component of your own only if the approved spec says that the model has to get
   exactly the old text.
2. **A node that calls no model** becomes a class with `@component` and a `run` method. A plain function can't be
   added to a pipeline.
3. **There is no shared state.** Values travel along connections, from an output of one component to an input of
   another.
4. **A condition** becomes a component that fills only one of its outputs. Only what is connected to that output
   runs. `ConditionalRouter` does the same with conditions written as templates. A node that returns
   `Command(goto=..., update=...)` is a condition too: one output per target, and its changes to the state go into
   the output it fills. Every target has to be known when the pipeline is built.
5. **In a loop, the state travels as one `dict` through a `BranchJoiner`.** The reason: a component runs again only
   when all its inputs are there again, and a value from a component outside the loop is used up by the first run.
   If you connect such values directly, the loop stops after the first round without an error, and the result is
   empty. The only sign is a warning in the log: "Cannot run pipeline - the pipeline appears to be blocked."
6. **Structured output** (`model.with_structured_output(Model)` in the old code): pass the schema to the
   ChatGenerator, and read the answer in a component with `Model.model_validate_json(...)`. If the answer doesn't
   fit, or the reply has no text, that call fails and the run stops with an error, as the old graph does.
7. **Nodes that differ only in their prompt** become one prompt builder and one ChatGenerator, with the prompt as a
   value of the state.
8. **A field with a reducer,** such as a list that every node appends to, becomes a key of the state `dict` that the
   components append to.
9. **The entry point** stays a function with the old name and arguments. It calls `pipeline.run(...)` and returns a
   `dict` with the same keys as the final state of the old graph.

### Example: a ticket triage with a loop

A ticket is classified. The category `other` ends with a fixed text. Every other category gets a draft and a
review, and a rejected draft is written again while attempts are left. The prompts, the constants and the pydantic
models `Classification` and `Review` are left out. Where the rules are in the code:

- rule 4: `SortTicket` and `DecideAfterReview` each fill one of their two outputs
- rule 5: `loop_state` gets the state from `sort.state` and from `decide.again`
- rule 6: `response_format` on `classify_llm` and `review_llm`, and `model_validate_json` in the two components
- rule 7: one `draft_prompt` and one `draft_llm`, with the prompt of the category in `state.system_prompt`
- rule 8: `log`, a list in the state that both components add to
- rule 9: `triage`, which returns only the keys of the old final state

```python
from typing import Any

from haystack import Pipeline, component
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.joiners import BranchJoiner
from haystack.dataclasses import ChatMessage

DRAFT_TEMPLATE = """{% message role="system" %}{{ state.system_prompt }}{% endmessage %}
{% message role="user" %}{{ state.ticket }}{% endmessage %}
{% if state.feedback %}
{% message role="assistant" %}{{ state.draft }}{% endmessage %}
{% message role="user" %}Write the reply again and fix this: {{ state.feedback }}{% endmessage %}
{% endif %}"""
REVIEW_TEMPLATE = [ChatMessage.from_system(REVIEW_PROMPT), ChatMessage.from_user("{{ replies[0].text }}")]


@component
class SortTicket:
    """Starts the loop for a ticket with a category, or ends with a fixed text."""

    @component.output_types(state=dict, escalated=dict)
    def run(self, ticket: str, replies: list[ChatMessage]) -> dict[str, Any]:
        result = Classification.model_validate_json(replies[0].text)
        state = {"ticket": ticket, "category": result.category, "attempts": 0, "log": [f"classify: {result.category}"]}
        if result.category == "other":
            return {"escalated": {**state, "draft": ESCALATION_TEXT}}
        return {"state": {**state, "system_prompt": PROMPTS[result.category], "draft": "", "feedback": ""}}


@component
class DecideAfterReview:
    """Ends with the draft, or sends the state around the loop again while attempts are left."""

    @component.output_types(done=dict, again=dict)
    def run(self, state: dict, drafts: list[ChatMessage], verdicts: list[ChatMessage]) -> dict[str, Any]:
        verdict = Review.model_validate_json(verdicts[0].text)
        state = {
            **state,
            "draft": drafts[0].text or "",
            "attempts": state["attempts"] + 1,
            "feedback": verdict.feedback,
            "log": [*state["log"], "review: ok" if verdict.ok else "review: rejected"],
        }
        return {"done": state} if verdict.ok or state["attempts"] >= MAX_ATTEMPTS else {"again": state}


def build_pipeline() -> Pipeline:
    pipeline = Pipeline()
    pipeline.add_component(
        "classify_prompt",
        ChatPromptBuilder(template=[ChatMessage.from_system(CLASSIFY_PROMPT), ChatMessage.from_user("{{ ticket }}")]),
    )
    pipeline.add_component(
        "classify_llm", OpenAIChatGenerator(model=MODEL, generation_kwargs={"response_format": Classification})
    )
    pipeline.add_component("sort", SortTicket())
    pipeline.add_component("loop_state", BranchJoiner(dict))
    pipeline.add_component("draft_prompt", ChatPromptBuilder(template=DRAFT_TEMPLATE))
    pipeline.add_component("draft_llm", OpenAIChatGenerator(model=MODEL))
    pipeline.add_component("review_prompt", ChatPromptBuilder(template=REVIEW_TEMPLATE))
    pipeline.add_component(
        "review_llm", OpenAIChatGenerator(model=MODEL, generation_kwargs={"response_format": Review})
    )
    pipeline.add_component("decide", DecideAfterReview())
    pipeline.connect("classify_prompt.prompt", "classify_llm.messages")
    pipeline.connect("classify_llm.replies", "sort.replies")
    pipeline.connect("sort.state", "loop_state.value")  # the state enters the loop
    pipeline.connect("decide.again", "loop_state.value")  # and comes back for the next round
    pipeline.connect("loop_state.value", "draft_prompt.state")
    pipeline.connect("loop_state.value", "decide.state")
    pipeline.connect("draft_prompt.prompt", "draft_llm.messages")
    pipeline.connect("draft_llm.replies", "review_prompt.replies")
    pipeline.connect("review_prompt.prompt", "review_llm.messages")
    pipeline.connect("draft_llm.replies", "decide.drafts")
    pipeline.connect("review_llm.replies", "decide.verdicts")
    return pipeline


def triage(ticket: str) -> dict[str, Any]:
    result = build_pipeline().run({"classify_prompt": {"ticket": ticket}, "sort": {"ticket": ticket}})
    state = result["sort"]["escalated"] if "sort" in result else result["decide"]["done"]
    # The prompt travels in the state (rule 7). The old final state doesn't have it, so the result doesn't either.
    return {key: value for key, value in state.items() if key != "system_prompt"}
```

### Running the pipeline

- **Run data:** `pipeline.run({"component": {"input": value}})`. A value from the run data stays for every round of
  a loop. A value from another component doesn't, see rule 5.
- **The result** holds the outputs that nothing is connected to, by component. In the example that is either
  `sort.escalated` or `decide.done`. Pass `include_outputs_from={"name"}` to also get the outputs of a component in
  the middle.
- **A variable of a prompt builder** takes any value. `{{ replies[0].text }}` reads the text of a reply, and
  writes the word "None" for a reply without text: write `{{ replies[0].text or "" }}` where the old code gives an
  empty text. `{{ state.ticket }}` reads a key of a `dict`.
- **`ConditionalRouter`:** a route has `condition`, `output`, `output_name` and `output_type`. If no route fits, the
  run fails. An output that is not text needs `"output_passthrough": True` in the route, or it arrives as text.
- **The limit:** `max_runs_per_component` is 100 by default. A component that would run more often raises
  `PipelineMaxComponentRuns`. This is a guard against mistakes. The loop itself should end by its own condition, as
  `DecideAfterReview` does.
- **Errors:** an error inside a component arrives as `PipelineRuntimeError`, with the first error as its cause. The
  old code raised that first error itself. If a caller or a test catches it, catch `PipelineRuntimeError` in the
  entry point and raise its cause: `raise error.__cause__ from None`. If not, name the new error class in the
  report.
### Checking it in step 6

- **Try it without a model:** build the pipeline with `recorder.generator()` of `scripts/record_haystack.py` in
  place of every ChatGenerator, and run every path from the start to the end, and every way a loop can end. A
  function that takes the generators as arguments makes this easy. The generators of one recorder share the
  replies in the order of the calls. A pipeline has no exit reason and no last message: end every run with
  `recorder.finish(answer)`, with what the caller reads from the result.
- **Compare it with the old code:** the old code ran on the same scenarios in step 3, with `recorder.model()` of
  `scripts/record_langchain.py` in the place of every model, see `behavior-check.md`. For a node with
  `with_structured_output`, see "Trying the old agent without a model" in `concept-mapping.md`.
  `compare_runs.py` then compares every message of every model call, and the final result.
- **The old tests** of nodes and of functions that pick the next node have nothing to run against. Write them again
  for the new components.
