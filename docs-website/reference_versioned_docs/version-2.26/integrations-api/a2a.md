---
title: "A2A"
id: integrations-a2a
description: "A2A integration for Haystack"
slug: "/integrations-a2a"
---


## haystack_integrations.tools.a2a.a2a_tool

### A2AInputRequest

A question from a remote agent whose task waits for input.

**Parameters:**

- **text** (<code>str</code>) – The question as text.
- **schema** (<code>dict\[str, Any\] | None</code>) – JSON Schema of the expected answer, when the agent uses the Structured Input extension.
- **validation_error** (<code>dict\[str, Any\] | None</code>) – Why the previous answer was rejected, when the agent reports it.
- **task_id** (<code>str</code>) – The remote task that waits for the answer.
- **context_id** (<code>str | None</code>) – The remote conversation the task belongs to.

### A2ATool

Bases: <code>Tool</code>

A Tool that sends messages to a remote agent over the A2A (Agent2Agent) protocol.

The LLM sees two parameters: `message`, and an optional `task_id` to answer a question that the remote agent
asked in an earlier call. A call without `task_id` starts a new request. When the remote agent asks a question,
the tool result shows it together with the `task_id` to pass when answering.

The tool keeps the remote conversation and the requests waiting for an answer in the Agent's State, under
`state_key`. Add `state_schema()` to the Agent's `state_schema`. To continue in a later run, pass the State
value back, as with `messages`.

The check on `task_id` guards against mistakes and is not an access control: without an `input_handler`, an
argument supplied by the LLM can replace the value Haystack reads from State. The remote agent must authorize
access to its tasks.

### Usage example

```python
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from haystack_integrations.tools.a2a import A2ATool

travel = A2ATool(
    name="travel_planner",
    url="https://travel.example.com",
    headers={"X-API-Key": Secret.from_env_var("TRAVEL_API_KEY")},
)
agent = Agent(chat_generator=OpenAIChatGenerator(), tools=[travel], state_schema=travel.state_schema())

result = agent.run(messages=[ChatMessage.from_user("Book the cheapest flight to JFK on Dec 3")])
# The remote agent asks "Window or aisle seat?"; the Agent passes the question on

result = agent.run(
    messages=[*result["messages"], ChatMessage.from_user("Aisle")],
    a2a_travel_planner=result["a2a_travel_planner"],
)
```

#### __init__

```python
__init__(
    name: str,
    url: str,
    *,
    description: str | None = None,
    headers: dict[str, str | Secret] | None = None,
    input_handler: InputHandler | None = None,
    connection_timeout: float = 30.0,
    invocation_timeout: float = 300.0,
    eager_connect: bool = False
) -> None
```

Create the tool.

**Parameters:**

- **name** (<code>str</code>) – Name of the tool as the LLM sees it. Letters, digits, `_` and `-`, at most 64 characters.
- **url** (<code>str</code>) – Base URL of the remote agent, or the full URL of its Agent Card when the URL path ends with
  `.json`. Only an Agent Card URL can have a query string.
- **description** (<code>str | None</code>) – Description for the LLM. If not set, the Agent Card's description and skills are used once
  the card is loaded.
- **headers** (<code>dict\[str, str | Secret\] | None</code>) – HTTP headers sent with every request, for example credentials. Use `Secret` for sensitive
  values. Headers are sent only to the origin of `url`: when they are set, interfaces on other origins in the
  Agent Card are not used.
- **input_handler** (<code>InputHandler | None</code>) – Function that answers questions from the remote agent within the same call, for example
  by asking the user. It receives an `A2AInputRequest` and the `hook_context` of the current Agent run, and
  returns the answer: a string, a JSON value for a request with a schema, or `None` to cancel the remote
  task. A JSON value returned for a question without a schema is sent as a data part. The handler can be
  async; with the sync `Agent.run()` it then runs on a temporary event loop, so it can't use objects bound
  to another loop. To serialize the tool, it must be an importable function whose module is on Haystack's
  deserialization allowlist. Without a handler, questions go to the LLM. With a handler, the Agent runs
  the calls of all tools that use State one at a time, and the remote task is cancelled after 20 questions
  in one call.
- **connection_timeout** (<code>float</code>) – Seconds allowed for connecting to the remote agent and for loading its Agent Card.
- **invocation_timeout** (<code>float</code>) – Seconds allowed for one exchange with the remote agent, from sending a message
  until the task finishes or asks a question. The remote task is cancelled when the time runs out. Time spent
  in `input_handler` is not counted.
- **eager_connect** (<code>bool</code>) – If True, load the Agent Card when the tool is created. If False, load it in `warm_up()`
  or on the first call.

**Raises:**

- <code>ValueError</code> – If `name` or `url` is invalid, or a timeout is not positive.
- <code>A2AConnectionError</code> – If `eager_connect` is True and the Agent Card can't be loaded or names no usable
  interface.

#### state_schema

```python
state_schema() -> dict[str, Any]
```

Return the State schema entry this tool needs.

**Returns:**

- <code>dict\[str, Any\]</code> – `{state_key: {"type": dict}}`, to merge into the Agent's `state_schema`.

#### warm_up

```python
warm_up() -> None
```

Load the Agent Card unless it is already loaded.

**Raises:**

- <code>A2AConnectionError</code> – If the card can't be loaded or names no usable interface.

#### warm_up_async

```python
warm_up_async() -> None
```

Load the Agent Card unless it is already loaded.

**Raises:**

- <code>A2AConnectionError</code> – If the card can't be loaded or names no usable interface.

#### invoke

```python
invoke(**kwargs: Any) -> Any
```

Call the remote agent.

**Parameters:**

- **kwargs** (<code>Any</code>) – The tool arguments.

**Returns:**

- <code>Any</code> – The tool result.

**Raises:**

- <code>A2AInvocationError</code> – If the remote agent can't be reached or doesn't reply with valid A2A data, or if
  `input_handler` fails.

#### invoke_async

```python
invoke_async(**kwargs: Any) -> Any
```

Call the remote agent.

**Parameters:**

- **kwargs** (<code>Any</code>) – The tool arguments.

**Returns:**

- <code>Any</code> – The tool result.

**Raises:**

- <code>A2AInvocationError</code> – If the remote agent can't be reached or doesn't reply with valid A2A data, or if
  `input_handler` fails.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serialize the tool to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – Dictionary with the tool type and every init parameter.

#### from_dict

```python
from_dict(data: dict[str, Any]) -> A2ATool
```

Deserialize the tool from a dictionary.

The Agent Card is loaded only if `eager_connect` is True.

**Parameters:**

- **data** (<code>dict\[str, Any\]</code>) – Dictionary created by `to_dict()`.

**Returns:**

- <code>A2ATool</code> – The tool.

## haystack_integrations.tools.a2a.a2a_toolset

### A2AToolset

Bases: <code>Toolset</code>

A Toolset with one `A2ATool` for each remote A2A agent.

### Usage example

```python
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.utils import Secret
from haystack_integrations.tools.a2a import A2AToolset

remote = A2AToolset(
    agents={"travel_planner": "https://travel.example.com", "weather": "https://weather.example.com"},
    headers={"travel_planner": {"X-API-Key": Secret.from_env_var("TRAVEL_API_KEY")}},
)
agent = Agent(chat_generator=OpenAIChatGenerator(), tools=remote, state_schema=remote.state_schema())
```

#### __init__

```python
__init__(
    agents: dict[str, str],
    *,
    headers: dict[str, dict[str, str | Secret]] | None = None,
    input_handler: InputHandler | None = None,
    connection_timeout: float = 30.0,
    invocation_timeout: float = 300.0,
    eager_connect: bool = False
) -> None
```

Create the toolset.

**Parameters:**

- **agents** (<code>dict\[str, str\]</code>) – Tool names mapped to the URLs of the remote agents. See `A2ATool` for the URL format.
- **headers** (<code>dict\[str, dict\[str, str | Secret\]\] | None</code>) – Tool names mapped to the HTTP headers sent to that agent only.
- **input_handler** (<code>InputHandler | None</code>) – Function that answers questions from any of the remote agents. See `A2ATool`.
- **connection_timeout** (<code>float</code>) – Seconds allowed for connecting to a remote agent and for loading its Agent Card.
- **invocation_timeout** (<code>float</code>) – Seconds allowed for one exchange with a remote agent.
- **eager_connect** (<code>bool</code>) – If True, load all Agent Cards when the toolset is created.

**Raises:**

- <code>ValueError</code> – If `agents` is empty, `headers` names an unknown agent, two names map to the same State
  key, or `A2ATool` rejects a name, URL or timeout.
- <code>A2AConnectionError</code> – If `eager_connect` is True and an Agent Card can't be loaded or names no usable
  interface.

#### state_schema

```python
state_schema() -> dict[str, Any]
```

Return the State schema entries of all tools.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary to merge into the Agent's `state_schema`.

#### warm_up

```python
warm_up() -> None
```

Load the Agent Cards that are not loaded yet, concurrently.

**Raises:**

- <code>A2AConnectionError</code> – If a card can't be loaded or names no usable interface.

#### warm_up_async

```python
warm_up_async() -> None
```

Load the Agent Cards that are not loaded yet, concurrently.

**Raises:**

- <code>A2AConnectionError</code> – If a card can't be loaded or names no usable interface.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serialize the toolset to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – Dictionary with the toolset type and every init parameter.

#### from_dict

```python
from_dict(data: dict[str, Any]) -> A2AToolset
```

Deserialize the toolset from a dictionary.

The Agent Cards are loaded only if `eager_connect` is True.

**Parameters:**

- **data** (<code>dict\[str, Any\]</code>) – Dictionary created by `to_dict()`.

**Returns:**

- <code>A2AToolset</code> – The toolset.

## haystack_integrations.tools.a2a.errors

### A2AError

Bases: <code>Exception</code>

Base class for errors raised by the A2A integration.

### A2AConnectionError

Bases: <code>A2AError</code>

Raised when the Agent Card of a remote agent can't be loaded or names no usable interface.

### A2AInvocationError

Bases: <code>ToolInvocationError</code>, <code>A2AError</code>

Raised when a call to a remote A2A agent fails.
