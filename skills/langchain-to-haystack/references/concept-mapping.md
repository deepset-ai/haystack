# Concept mapping: LangChain and LangGraph to Haystack

Written for agents built with `create_agent` or `create_react_agent`. Graphs and old LangChain use it too:
`graphs.md` and `legacy-langchain.md` say which parts. APIs change, so look up each one in the installed version
before you use it.

Each part says two things: what the old code does, which you write into the spec, and how to build it in Haystack.

## Contents

"Always" marks the parts for every migration, also one that builds no `Agent`. Read the others when the old code
uses that feature.

- At a glance: one row per LangChain or LangGraph API, with the part to read
- The agent: build it, call it, read the result; the system prompt as a template
- Tools: `@tool`, what the model reads about a tool, tool errors, tool arguments
- Structured output
- Human approval
- Limits: from `recursion_limit` to `max_agent_steps`
- Tool call limits
- Scripted runs that are safe (always): stand-ins for tools, dummy keys, `.env` files, modules that work at
  import
- Trying the agent without a model (always): `MockChatGenerator`, for step 6
- Trying the old agent without a model (always): the scripted model of this skill, for steps 1 and 3
- MCP
- Sub-agents
- Not covered
- Haystack APIs that are gone (always)

## At a glance

| LangChain or LangGraph | Haystack | See |
|---|---|---|
| `create_agent(model, tools, system_prompt=...)`, `create_react_agent(...)` | `Agent(chat_generator=..., tools=[...], system_prompt=...)` | The agent |
| `agent.invoke({"messages": [...]})` | `agent.run(messages=[...])` | The agent |
| `HumanMessage(...)`, `{"role": "user", "content": ...}` | `ChatMessage.from_user(...)` | The agent |
| `@tool`, or a plain function in `tools=[...]` | `@tool` from `haystack.tools` | Tools |
| `ChatOpenAI(...)`, `"openai:gpt-..."`, `init_chat_model(...)` | a ChatGenerator | `chat-models.md` |
| `response_format=Model`, `result["structured_response"]` | `StructuredOutputHook`, `result["structured_output"]` | Structured output |
| `HumanInTheLoopMiddleware`, `Command(resume=...)` | `ConfirmationHook` | Human approval |
| `recursion_limit`, `GraphRecursionError` | `max_agent_steps`, `result["exit_reason"]` | Limits |
| `ModelCallLimitMiddleware` | `max_agent_steps` | Limits |
| `ToolCallLimitMiddleware` | `ToolBudgetHook` | Tool call limits |
| `SummarizationMiddleware` | `CompactionHook` with `SummarizationCompactor` from `haystack.hooks.compaction` | look it up |
| `ModelFallbackMiddleware` | `FallbackChatGenerator` from `haystack.components.generators.chat` | look it up |
| `MultiServerMCPClient`, `load_mcp_tools` | `MCPToolset` | MCP |
| A tool that calls another agent | `AgentTool` | Sub-agents |
| A tool that searches documents with a retriever or a vector store | the same tool, with the search built in Haystack | `document-search.md` |
| `checkpointer=...` with a `thread_id`, to remember a conversation | the caller keeps the messages | `gaps.md` |
| `agent.stream(...)` | `streaming_callback=...` gives the text as it is written; the stream modes have no match | `gaps.md` |
| Any other middleware, `context_schema`, a custom `state_schema`, `interrupt()` or `Command` inside a tool | no entry here | Not covered |

## The agent

```python
# before
from langchain.agents import create_agent

agent = create_agent(model=f"openai:{MODEL_NAME}", tools=[get_weather], system_prompt=SYSTEM_PROMPT)
result = agent.invoke({"messages": [{"role": "user", "content": question}]})
answer = result["messages"][-1].text
```

```python
# after
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

agent = Agent(
    chat_generator=OpenAIChatGenerator(model=MODEL_NAME), tools=[get_weather], system_prompt=SYSTEM_PROMPT
)
result = agent.run(messages=[ChatMessage.from_user(question)])
answer = result["last_message"].text or ""
```

- `result` also has `messages`, `step_count`, `tool_call_counts`, `token_usage` and `exit_reason`.
- `result["last_message"].text` is `None` when the last message is not a text answer.
- The system prompt is a Jinja2 template in Haystack. Plain text and single braces such as `{"ok": true}` work as
  they are. If the text has `{{`, `{%` or `{#` in it, put it between `{% raw %}` and `{% endraw %}`, or the run fails
  with "Missing required input variables". Spaces and newlines at both ends of the prompt are dropped. The prompt
  still counts as the same prompt. Name the difference in the report.
- The agent keeps nothing between two runs. Each run gets the messages you pass.
- A reply with no text and no tool call ends a LangChain run with an empty answer. A Haystack agent that has tools
  calls the model again, up to the limit. Write what the old code does into the spec, and add an open question
  whether asking again is fine. That is the default, because Haystack has no setting for the old behavior.
- Haystack logs a warning at the step limit, and an error for every tool error that goes back to the model. On a
  command line these lines show up next to the output. Name this in the report.

## Tools

```python
from haystack.tools import tool


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: Name of the city, for example "Berlin".
    """
    return lookup(city)
```

To build it: put `@tool` on the function and change nothing else.

- LangChain takes a plain function as a tool. Haystack doesn't: a plain function is accepted when the agent is built,
  and the run then fails with "Items in the tools list must be Tool or Toolset instances".
- The name of the tool is the name of the function, as in LangChain.
- The docstring becomes the description that the model sees, as it is stored. What LangChain sends depends on how
  the tool reaches the model:
  - With `create_agent`, or with `@tool` on the function, it sends the whole docstring. Haystack's description then
    only differs in spaces and newlines: at the end, and with some versions in the indentation of the later lines.
    Compare the two in step 6, leave these differences and name them in the report. Don't add `description=...`
    or `Annotated[...]` to such a tool: the model would then read less than today.
  - With plain functions in `model.bind_tools([...])`, it sends only the first paragraph of the docstring, and each
    line under `Args:` as the description of that argument. Haystack sends the whole docstring, and the arguments
    have no description. Add an open question whether the tools should be changed so that the model reads the same
    as today. The default is to move the tools as they are. To keep the old texts, pass `description=...` to `@tool`
    and describe each argument with `Annotated[type, "text"]`.
- In tests, call a tool as `get_weather.invoke(city="Berlin")`. LangChain's `get_weather.invoke({"city": "Berlin"})`
  doesn't work. `invoke` wraps an error of the function in `ToolInvocationError` from `haystack.tools.errors`, so a
  copied test that expects the error of the function has to expect that one. `get_weather.function(...)` calls the
  function directly. `get_weather.parameters["properties"]` has what LangChain has in `get_weather.args`.

What to write into the spec, and what differs:

| Case | LangChain | Haystack, by default | Haystack with `raise_on_tool_invocation_failure=True` |
|---|---|---|---|
| The tool raises while it runs | the run stops with that error | the model gets the error and goes on | the run stops with `ToolInvocationError` |
| The model leaves out an argument | the model gets the error and goes on | the model gets the error and goes on | the run stops with `ToolInvocationError` |
| The model sends an argument that the tool doesn't have | the argument is dropped and the tool runs | the model gets the error and goes on | the run stops with `ToolInvocationError` |
| The model sends an argument of the wrong type, or a value that the type doesn't allow, such as `"kelvin"` for a `Literal` | the model gets the error and goes on | the tool runs with it. If the tool then raises, the first row holds. | the tool runs with it. If the tool then raises, the first row holds. |
| The model names a tool that doesn't exist | the model gets the error and goes on | the model gets the error and goes on | the run stops with `ToolNotFoundException` |
| The model sends arguments that are not valid JSON | the tool call is dropped, and the run ends with the text of that reply | the tool call is dropped with a warning in the log. A reply that then has no text is asked again, see "The agent". | the same as by default |

The column "LangChain" is for `create_agent` and `create_react_agent`. An `AgentExecutor` differs, see "Agents" in
`legacy-langchain.md`. The last row was measured with OpenAI models on both sides. `ToolInvocationError` comes from
`haystack.tools.errors`, and `ToolNotFoundException` from `haystack.components.agents.tool_calling`. With
`tools_strict=True` the second and the third row don't come up, see "Structured output".

- **Tool errors:** Haystack has one switch where LangChain makes a difference, so you can't keep what LangChain
  does. Write what the old code does as requirements, and add an open question that asks which of the two the user
  wants. As the default, take the setting that keeps what the old code does with a bad argument, because that is
  the failed call that happens most. For `create_agent` and `create_react_agent` that is the default of Haystack,
  `raise_on_tool_invocation_failure=False`: every failed call goes back to the model. A tool that raises then no
  longer stops the run. Say so in the question, and if a tool writes something, say also that the model may call it
  again after an error.
- **Tool arguments:** LangChain checks and converts the arguments before the tool runs: `"24.5"` becomes `24.5`, and
  `42` becomes `42.0` for a `float`. Haystack passes on what the model sent, so a wrong value reaches the code of the
  tool. A tool that writes something may then write it before it fails. Add an open question that asks whether the
  tools should check their arguments themselves. The default is to leave the tools as they are.
- **Typed tool arguments:** LangChain also turns an argument into the type that the tool names for it: the function
  gets a `date`, a member of an `Enum`, or a Pydantic model with its defaults. The function of a tool made with
  `@tool` or `Tool(...)` in Haystack gets what the model sent, a text or a `dict`, and has to convert it itself if it
  needs the object. A record writes such a value of the old side the way a model can send it, see "The old side" in
  `behavior-check.md`. Three differences in "tool calls and their arguments" then come from LangChain, not from the
  new code: a time that the model sent with `Z` ends in `+00:00` on the old side, a `Decimal` that the model sent
  as a number is a text on the old side, and a Pydantic model has its defaults on the old side only. Name them in
  the report.

## Structured output

```python
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.hooks.structured_output import StructuredOutputHook

agent = Agent(
    chat_generator=OpenAIChatGenerator(
        model=MODEL_NAME, generation_kwargs={"response_format": ExpenseDecision}, tools_strict=True
    ),
    tools=tools,
    state_schema={"structured_output": {"type": dict}},
    hooks={"on_exit": [StructuredOutputHook(schema=ExpenseDecision, max_retries=0)]},
)
result = agent.run(messages=messages)
data = result.get("structured_output")
if data is None:
    raise ValueError("The final answer does not fit the format.")
decision = ExpenseDecision(**data)
```

- `StructuredOutputHook` needs Haystack 3.5 or later.
- The hook only reads the final answer. The model also has to be told the format, so pass the schema to the
  ChatGenerator as well: `response_format` for `OpenAIChatGenerator`, `text_format` for
  `OpenAIResponsesChatGenerator`. For another ChatGenerator, look it up.
- With `response_format` and tools, `OpenAIChatGenerator` needs `tools_strict=True`. Without it the first model call
  fails with "is not strict". Building the agent doesn't show this.
- `tools_strict=True` changes how the tools go to the model. Every argument is sent as required, also one with a
  default, and no other argument is allowed. `tool_spec` doesn't show this form. LangChain sends the tools in the
  same form when the agent has a `response_format`, measured with `create_agent` and `ChatOpenAI`, and
  a scripted run doesn't show it either. So the two sides still match. But the model now sends a value for every
  argument, a default of the function is never used, and a missing or an extra argument doesn't come up.
- LangChain returns an instance of the model in `result["structured_response"]`. Haystack returns a `dict` in
  `result["structured_output"]`. Build the instance yourself if the callers expect one.
- The value is `None` when the answer doesn't fit the format. It is also `None` when the run ended with the exit
  reason `"length"` or `"content_filter"`: the reply of the model was cut off or filtered, so there is nothing to
  read. The key is missing when the run ended at the step limit. So read it with `result.get(...)`.
- If the answer doesn't fit, the hook asks the model again, twice by default, and a retry counts toward
  `max_agent_steps`. What LangChain does depends on how it gets the answer. When the provider returns the format
  itself, as OpenAI does for current models, it doesn't ask again: `max_retries=0` keeps that. When it gets the
  answer through a tool call, it asks again. A scripted fake model always gets the second way, so a scripted run
  doesn't show which one the real model gets. Read in the installed package which way LangChain takes for the
  model of the old code. If you can't tell, add an open question.
- `OpenAIChatGenerator` sends the format as strict. LangChain may not. Name this in the report.

## Human approval

```python
from typing import Any

from haystack.components.agents import Agent
from haystack.hooks.human_in_the_loop import (
    AlwaysAskPolicy,
    BlockingConfirmationStrategy,
    ConfirmationHook,
    ConfirmationUIResult,
)
from haystack.hooks.human_in_the_loop.types import ConfirmationUI


class FixedAnswer(ConfirmationUI):
    """Answers every request the same way. Use a class like this where no person sits at a console."""

    def __init__(
        self, action: str, feedback: str | None = None, new_tool_params: dict[str, Any] | None = None
    ) -> None:
        if action == "modify" and new_tool_params is None:
            raise ValueError("The action 'modify' needs the new arguments of the tool call.")
        self.action = action
        self.feedback = feedback
        self.new_tool_params = new_tool_params

    def get_user_confirmation(
        self, tool_name: str, tool_description: str, tool_params: dict[str, Any]
    ) -> ConfirmationUIResult:
        print(f"Approval requested: {tool_name} with {tool_params}")
        return ConfirmationUIResult(
            action=self.action, feedback=self.feedback, new_tool_params=self.new_tool_params
        )


def build_agent(
    action: str, feedback: str | None = None, new_tool_params: dict[str, Any] | None = None
) -> Agent:
    approval = ConfirmationHook(
        confirmation_strategies={
            "submit_expense": BlockingConfirmationStrategy(
                confirmation_policy=AlwaysAskPolicy(),
                confirmation_ui=FixedAnswer(action, feedback, new_tool_params),
            )
        }
    )
    return Agent(chat_generator=chat_generator, tools=tools, hooks={"before_tool": [approval]})
```

- This is built differently, so say it in the report. LangChain stops the run, hands an interrupt to the caller and
  goes on after `Command(resume=...)`. Haystack asks inside the run and waits there. There is no second call.
- The loop in the old code that answers the interrupts goes away. What it printed moves into the class that answers.
- The class gets its answer when it is made, not per run. If each run has its own answer, build the agent per run, as
  above. An `agent` object at module level then becomes a function.
- `SimpleConsoleUI()` from `haystack.hooks.human_in_the_loop` asks a person at the console. `RichConsoleUI()` does
  the same with the `rich` package, which does not come with Haystack: use it only if the project already has
  `rich`.
- A checkpointer and a `thread_id` that were only there for the approval are not needed.
- The actions are `"confirm"`, `"reject"` and `"modify"`. LangChain calls them `approve`, `reject` and `edit`. The
  reason that comes with a rejection goes into `feedback`.
- **An edit needs its arguments.** In LangChain an `edit` carries the new arguments in `edited_action["args"]`.
  Pass them on as `new_tool_params`. They replace the arguments of the call, in both libraries: give all of them,
  not only the changed one. If `"modify"` comes without `new_tool_params`, Haystack runs the tool with the
  arguments that the model sent, as if the user had confirmed. The class above refuses that.
- After an edit, the model reads other things in the two libraries. In LangChain the old call stays in the
  messages, and the result of the tool starts with a note that a person replaced the call. In Haystack the call in
  the messages has the new arguments, and a user message in front of it says that the user changed them. The
  result of the tool has no note. Change the text of that message with `modify_template=...` on the strategy. Name
  the difference in the report.
- After a rejection the model gets "Tool execution for '<tool>' was rejected by the user. With user feedback:
  <feedback>" as the result of the tool. The wording in LangChain differs. Change it with `reject_template=...` and
  `user_feedback_template=...` on the strategy.
- `description_prefix` has no match.
- For a server, where the answer comes in over a connection, look up "human in the loop" in the docs.

## Limits

What to write into the spec: the number of model calls that the old limit allows.

- `recursion_limit` counts graph steps. A model call is one graph step, and running its tool calls is one more.
  One model call with its tool calls is a round. So with two graph steps per round, a limit of 10 allows 5 model
  calls.
- A middleware that adds a node adds a graph step per round. With `HumanInTheLoopMiddleware` a round has three
  graph steps.
- After `Command(resume=...)` the count starts again, so each part of a run has its own limit. In Haystack an
  approval doesn't split the run. Ask the user in the spec which limit the whole run should get.
- If the old code sets no limit, the limit comes from the installed packages, and it is not the same in every
  version. Don't take it from this file: find it in the environment of the old code.

  | Installed | `create_agent` | A graph that sets no limit |
  |---|---|---|
  | LangChain 1.0.3 with LangGraph 1.0.2 | sets none, so the limit of the graph holds | 25 graph steps |
  | LangChain 1.5.3 with LangGraph 1.3.0, LangChain 1.6.0 with LangGraph 1.3.3 | sets 9,999 graph steps | 10,007 graph steps |

  `grep -n recursion_limit <site-packages>/langchain/agents/factory.py` shows what `create_agent` sets, and
  `grep -rn LANGGRAPH_DEFAULT_RECURSION_LIMIT <site-packages>/langgraph` shows the limit of a graph, next to the
  environment variable that changes it. For an agent, one scripted run shows the limit that holds: a tool
  function with a parameter `config: RunnableConfig` gets it as `config["recursion_limit"]`.
- A limit of 25 graph steps stops an agent of `create_agent` at its 13th model call, whose tool calls no longer
  run. That is a limit like one that the code sets: write the number of model calls into the spec as `[inferred]`.
  A limit in the thousands is no limit in practice: 9,999 graph steps are about 5,000 model calls. Write that into
  the spec as `[inferred]`, and add an open question which limit the new agent should get. The default is to leave
  `max_agent_steps` unset, which is 100.
- Measure the number of model calls, don't only work it out: it can be off by one at the edges, and a middleware
  changes it. Run the old agent with the scripted model and a scenario that always calls a tool, see "Trying the
  old agent without a model", and count the model calls until it stops. The scenario for the limit in step 3 is
  that run, and the comparison of step 6 then shows whether the new agent stops after the same number. Only a
  limit in the thousands is read and not measured.
- A text that names the old limit, such as an error message with the number of graph steps in it, no longer fits
  when the limit is a number of model calls. Add an open question about the new text.
- These bullets are for `recursion_limit`. For `ModelCallLimitMiddleware`, read in the installed package what it
  counts and what it does at its limit, and write that into the spec.

How to build it: `max_agent_steps` counts rounds, so it gets the number of model calls from the spec.

```python
class AgentStepLimitError(RuntimeError):
    """The agent used all its model calls without a final answer."""


result = agent.run(messages=messages)
if result["exit_reason"] == "max_agent_steps":
    raise AgentStepLimitError("The agent did not finish within its limit.")
```

- At the limit LangGraph raises `GraphRecursionError`. Haystack raises nothing. It logs a warning and returns, and
  the last message is not a final answer. Raise an error of your own, as above. A caller that catches
  `GraphRecursionError` has to catch the new one.
- The tools of the last model call still run before the agent stops.
- `on_exit` hooks don't run at the limit, so `structured_output` is missing from the result.
- `exit_reason` has more values. `"text"` is a normal answer. `"length"` and `"content_filter"` mean that the reply
  of the model was cut off or filtered: the last message is then no full answer either. Find out what the old
  code does in that case, and write it into the spec.

## Tool call limits

`ToolBudgetHook` needs Haystack 3.6 or later. It is experimental: it gives an `ExperimentalWarning` when it is
built, and it can change in a later release. Say so in the report.

```python
from haystack.components.agents import Agent
from haystack.hooks.budget import ToolBudgetHook

agent = Agent(
    chat_generator=chat_generator, tools=tools, hooks={"before_tool": [ToolBudgetHook(budgets={"search": 5})]}
)
```

| `ToolCallLimitMiddleware` | `ToolBudgetHook` |
|---|---|
| `tool_name="search", run_limit=5` | `budgets={"search": 5}`. Both let five calls run in one run and block the later ones. If one reply asks for more calls than are left, the first ones run. |
| no `tool_name`: one limit for the calls of all tools together | no match. `budgets={"*": 5}` gives every tool five calls of its own. |
| `thread_limit=...`, which counts over all runs of a thread | no match. The hook counts per run. |
| `exit_behavior="continue"`, the default: the model gets an error for the blocked call and goes on | the same, with another text |
| `exit_behavior="error"`, which raises `ToolCallLimitExceededError`, and `"end"`, which stops with a fixed answer | no match |

- For a blocked call the model reads "Tool call limit exceeded. Do not call 'search' again." in LangChain, and "Tool
  budget for 'search' is used up (5/5). Continue with the results you already have." in Haystack. Name this in the
  report.
- For a row with "no match", write what the old code does into the spec, and add an open question with what the
  hook can do as its default.

## Scripted runs that are safe

A scripted model replaces only the model. Everything else in a run is real: the tools, the embedders, a hook or a
sub-agent with a model of its own, and the code that a module runs when it is imported. So before every scripted
run, of the old code and of the new code:

1. **Set the keys of the providers to dummy values** in the environment of the run, for example
   `OPENAI_API_KEY=dummy`. A call that slips through then fails and costs nothing.
2. **Keep `.env` files out of the run.** `load_dotenv()` does not replace a variable that is already set, but it
   adds every other one of the file: the key of a second provider or of a search service, or the variables that
   turn on tracing, such as `LANGSMITH_TRACING` with its key. A tool then reaches its service with a real key,
   and the run is sent to the tracing service. Called without a path, `load_dotenv()` looks for a `.env` file in
   the folder of the code and in every folder above it, so it also finds one outside the repository.
   - Set `PYTHON_DOTENV_DISABLED=1` in the environment of the run, before the first import of the project.
     python-dotenv then loads nothing. Checked with version 1.2.4.
   - An older python-dotenv doesn't know the variable. If
     `grep -c PYTHON_DOTENV_DISABLED <site-packages>/dotenv/main.py` prints 0, also put
     `import dotenv; dotenv.load_dotenv = lambda *args, **kwargs: False` before that import.
   - Code that reads a `.env` file in another way, such as a settings class with `env_file=".env"`, still reads
     it. Give the variables that it reads dummy values in the environment: they come before the file.
3. **Give every tool that writes, sends or costs money a stand-in.** That is a tool that changes data, sends a
   message, calls a paid service or reaches a system of the user. Take them from the inventory of step 1. A tool
   that only reads data inside the project can run as it is. If you can't tell, use a stand-in.
4. **Script every other model too:** the ChatGenerator of a hook, of a sub-agent and of a tool that calls a model,
   and every embedder, see "Trying the search without an embedding model" in `document-search.md`.
5. **Look at what a module does at import** before you import it. If it builds an index, calls a model or
   connects to a service there, replace what it calls before the import, as below.

For the runs of the behavior check, `recorder.stand_in(tool)` makes the stand-in on both sides, see
`behavior-check.md`. For a test that stays in the project, make it by hand:

```python
import dataclasses
import functools
from typing import Any
from unittest.mock import patch

got: list[dict[str, Any]] = []


def stand_in(**arguments: Any) -> str:
    got.append(arguments)
    return "Expense EXP-1 submitted."


# Haystack: the same tool with another function
safe_tool = dataclasses.replace(submit_expense, function=stand_in, async_function=None)

# LangChain: a tool made with @tool or with Tool(...)
safe_old_tool = old_submit_expense.model_copy(update={"func": stand_in, "coroutine": None})

# LangChain: a plain function that the old code passes in tools=[...]
safe_old_function = functools.wraps(old_submit_expense_function)(lambda **arguments: stand_in(**arguments))

# an old module that embeds its documents when it is imported
with patch("langchain_openai.OpenAIEmbeddings", FakeEmbeddings):
    import handbook_qa
```

- The model reads the same about a stand-in as about the real tool: its name, its description and its parameters
  stay. The records of the two sides show it: `compare_runs.py` compares what the model gets for every tool.
- A tool can have a second function for async runs: `async_function` in Haystack, `coroutine` in LangChain. An
  async run takes that one. So set it to `None`, as above, or `run_async` and `ainvoke` still run the real tool.
- For a `ComponentTool`, make a plain `Tool` with its `name`, `description` and `parameters` and the stand-in as
  its function. `dataclasses.replace` doesn't take a `ComponentTool`, and a copy of it with another function still
  warms up the real component before a call.
- `got` has the arguments of every call. Use it to check what the tool would have got, for example after an
  approval that edits them.
- Give the stand-in the same result on both sides, so that the messages of the old and the new run can be
  compared.
- Replace a class where the module takes it from: `patch("langchain_openai.OpenAIEmbeddings", ...)` for
  `from langchain_openai import OpenAIEmbeddings`.
- Say in the report which tools ran as stand-ins. No check has run their real code.

## Trying the agent without a model

`MockChatGenerator` answers with what you script. It costs nothing and needs no key.

```python
from haystack.components.agents import Agent
from haystack.components.generators.chat import MockChatGenerator
from haystack.dataclasses import ChatMessage, ToolCall

scripted = MockChatGenerator(
    responses=[
        ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name="get_weather", arguments={"city": "Berlin"})]),
        ChatMessage.from_assistant("It is cloudy in Berlin."),
    ]
)
agent = Agent(chat_generator=scripted, tools=[get_weather], system_prompt=SYSTEM_PROMPT, max_agent_steps=5)
result = agent.run(messages=[ChatMessage.from_user("What is the weather in Berlin?")])
tool_results = [message.tool_call_result.result for message in result["messages"] if message.tool_call_result]
```

- Build the agent the same way as the real one, only with this generator. A function that takes the generator as an
  argument makes that easy.
- To reach the limit, script more tool calls than the limit allows. A list in `responses=[...]` starts again at
  its first reply when it is used up.
- `get_weather.tool_spec` is what the model gets for a tool: its name, description and parameters.
- `MockChatGenerator(response_fn=reply)` calls `reply(messages)` for every model call and answers with what it
  returns, a text or a `ChatMessage`. Use it when a reply depends on the messages.
- For the comparison with the old code, `scripts/record_haystack.py` gives such a generator. It keeps the messages
  and the tools of every call, see `behavior-check.md`.

## Trying the old agent without a model

Use this in step 1 to see what the old agent does in a case that the code doesn't show, and in step 3 to record the
old code for the comparison, see `behavior-check.md`. LangChain's own fake models can't be used with tools, so this
skill brings one, in `scripts/record_langchain.py`:

```python
import sys

sys.path.insert(0, "<skill directory>/scripts")
from langchain.agents import create_agent
from record_langchain import LangChainRecorder

recorder = LangChainRecorder("scripted")
agent = create_agent(recorder.model(), tools=[recorder.watch(get_weather)], system_prompt=SYSTEM_PROMPT)

call = {"name": "get_weather", "arguments": {"city": "Berlin"}}
scenario = {
    "name": "limit",
    "input": "What is the weather in Berlin?",
    "replies": [{"tool_calls": [call]}] * 30,
}
with recorder.run(scenario) as run:
    result = agent.invoke({"messages": [("user", scenario["input"])]}, config={"recursion_limit": 10})
    recorder.finish(result["messages"][-1])
print(len(run.model_calls), run.to_dict()["exit"], run.to_dict()["exit_detail"])
```

- Build the old agent again with `recorder.model()` and the same other arguments, in a throwaway script. Before the
  user has approved the spec, write the script to the temporary folder of the system, not into the repository.
  Start it from the root of the repository with `python -B`, so that Python leaves no `__pycache__` folder there.
  Keep it in that folder for step 3, which needs nearly the same script, or delete it after the run. A script in
  another folder doesn't find the modules of the project: put `import sys; sys.path.insert(0, ".")` at its top.
- If the old module builds its agent when it is imported, that agent already holds the real model. Import the
  module, build the agent again with the scripted model and the same other arguments, and put it in the place of
  the old one, for example `module.agent = create_agent(model=recorder.model(), ...)`. For a graph whose nodes
  read a model from the module, replace that model with one that has the same tools bound:
  `module.model_with_tools = recorder.model().bind_tools(module.tools)`. Leave the old files as they are.
- A scenario is a dict with the keys of the scenario file, see `behavior-check.md`. The replies are handed out in
  order and never twice: when the code asks for one more, the run stops with a `ScriptUsedUpError`. To measure a
  limit, script more tool calls than the limit allows.
- `run.model_calls` has every model call: its `messages`, its `tools` as the model got them, and its `reply`.
  `len(run.model_calls)` is the number of model calls. Take what the old side sends from there. Don't convert the
  tool functions yourself: `create_agent` wraps a plain function before it binds it, and the model then reads
  another description than for the bare function.
- An exception inside the `with` block ends the run and is not passed on. Read how the run ended from
  `run.to_dict()`: `exit` is `finished`, `limit` or `error`, and `exit_detail` has the exception.
- For a node that calls `model.with_structured_output(Route)`, make the recorder with
  `structured_output_tools=["Route"]` and script the answer of that call as `{"structured": {...}}`. This works
  from LangChain 0.3 on. With an older version the scripted model doesn't help: put a stand-in with an `invoke`
  method that returns the object in the place of that model.
- An old agent reads a tool call in another form, see the table under "The old side" in `behavior-check.md`.
- The scripted model stands in for the model class. So it doesn't show what the class itself does with a reply of
  the provider, for example with tool arguments that are not valid JSON. For such a case, use the tables in this
  file and in `legacy-langchain.md`, or read the installed package.

## MCP

```python
# pip install mcp-haystack
from haystack_integrations.tools.mcp import MCPToolset, StreamableHttpServerInfo

toolset = MCPToolset(server_info=StreamableHttpServerInfo(url="https://example.com/mcp"), tool_names=["search"])
agent = Agent(chat_generator=chat_generator, tools=[toolset])
```

Use `StdioServerInfo(command=..., args=[...])` for a server that is started as a local process.

## Sub-agents

```python
from haystack.tools import AgentTool

research = AgentTool(agent=researcher, name="research", description="Research one question on the web.")
agent = Agent(chat_generator=chat_generator, tools=[research])
```

## Not covered

When the old code uses one of these, don't build a replacement of your own. List it in the report under "Not built":

- middleware that is not in the table under "At a glance", and functions with `@before_model`, `@after_model`,
  `@wrap_model_call` or `@wrap_tool_call`
- `context_schema` or a custom `state_schema` passed to `create_agent`, and `interrupt()` or `Command` inside a
  tool

## Haystack APIs that are gone

They are in older examples and in what you remember. Haystack 3 doesn't have them:

| Gone | Use |
|---|---|
| `ToolInvoker` | `Agent(tools=...)`. The agent runs the tools itself. |
| `OpenAIGenerator` and the other generators that are not chat generators | the ChatGenerators |
| `AsyncPipeline` | `Pipeline.run_async` |
| `Agent(confirmation_strategies=...)` | `ConfirmationHook`, see "Human approval" |
| `system_prompt` or `user_prompt` as arguments of `Agent.run` | set them when you build the `Agent` |
| `break_point` and `snapshot` as arguments of `Agent.run` | no replacement on the agent |

The last two rows give no error. `Agent.run` takes any keyword argument and ignores the ones it doesn't know, so
a `system_prompt=...` there changes nothing, and nothing tells you. Search the new code for these arguments.
