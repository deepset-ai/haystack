# The behavior check: compare the new code with the old code

Use this in step 3, when you record how the old code behaves, and in step 6, when you compare the new code with
that record. Three scripts of this skill do the work: `scripts/record_langchain.py` writes down what the old code
does, `scripts/record_haystack.py` what the new code does, and `scripts/compare_runs.py` compares the two.

## Contents

- How it works: scenarios, records, and the two kinds of runs
- The scenario file
- The old side: run the old code on the scripted replies
- The new side: run the new code on the same replies
- Compare the two records: the statuses
- Differences you will see
- The old code on the real model, and its replay
- What the check can't show
- What goes into the report

## How it works

- A **scenario** is one run to try: an input, the replies of the model in order, and the results that stand-in
  tools give back. Both sides run the same scenarios, so the model says the same on both sides.
- A **record** is what one side did in these runs: the messages and the tools of every model call, every call of a
  tool function with the arguments that the model can send and with its result, how the run ended, the structured
  output and the final answer.
- `compare_runs.py` reads the record of the old side and the record of the new side, and prints one status per
  behavior: `same`, `different` or `not compared`.

There are two kinds of runs:

| Runs | Old side | New side | Cost |
|---|---|---|---|
| scripted | a scripted model answers from the scenario file | a scripted ChatGenerator answers from the same file | none |
| on the model, then a replay | the real model answers, and a listener writes it down | runs on the replies that the old side got | the model calls of the old side |

Keep the scenario file, your two scripts, the records and the logs in one folder in the temporary folder of the
system, not in the repository. They hold inputs, replies and results of tools, which can be data of the user. Tell
the user the path. Hard rule 11 holds for every scripted run: follow "Scripted runs that are safe" in
`concept-mapping.md`.

## The scenario file

One JSON file per spec:

```json
{
  "format": 1,
  "scenarios": [
    {
      "name": "E1",
      "input": "What is the weather in Berlin?",
      "replies": [
        {"tool_calls": [{"name": "get_weather", "arguments": {"city": "Berlin"}}]},
        {"text": "It is cloudy in Berlin."}
      ],
      "tool_results": {"get_weather": ["Cloudy, 12 degrees"]}
    },
    {
      "name": "failing-tool",
      "input": "What is the weather in Atlantis?",
      "replies": [
        {"tool_calls": [{"name": "get_weather", "arguments": {"city": "Atlantis"}}]},
        {"text": "I could not get the weather."}
      ],
      "tool_results": {"get_weather": [{"raises": "The service is down.", "type": "ValueError"}]}
    }
  ]
}
```

- **Which scenarios:** one per example of the spec, named like the example (`E1`, `E2`). Then one for every case
  that a requirement of the spec is about: the limit, a failing tool, a tool call with a wrong argument, each answer
  of an approval, a final answer that doesn't fit its format. For a workflow, one for every path from the start to
  the end and for every way a loop can end.
- **`input`** is handed to your scripts as it is. Use a text, or an object if the code takes more than a question.
- **`replies`** are what the model says, one per model call, in order. A reply has a `text`, `tool_calls`, or both.
  For an example of the spec, write the tool calls and the answer that its `Expected:` line describes.
- **To reach the limit,** script more tool calls than the limit allows.
- **A reply with no text and no tool call** is `{"text": ""}`.
- **A model call that fails** is the reply `{"raises": "The provider is down.", "type": "ConnectionError"}`.
- **A `structured` reply** is the final answer of code with a structured output:
  `{"structured": {"city": "Berlin", "degrees": 12}}`. Each side gets it in the form that its framework expects.
- **`tool_results`** has what the stand-in tools give back, by the name of the tool and in the order of its calls.
  `{"raises": "...", "type": "ValueError"}` makes the stand-in fail with that built-in exception, and without `type`
  with a `RuntimeError`. Take the class that the code of the tool raises: LangChain treats some classes
  differently. For a class that is not built in, such as `ToolException`, give the recorder the class under that
  name: `LangChainRecorder("scripted", error_classes={"ToolException": ToolException})`. On the new side, give
  `HaystackRecorder` the class that the new tool raises, under the same name. A name that a recorder doesn't know
  raises a `RuntimeError`.
- **Code that calls no model,** such as the part that fills an index, gets a scenario with `"replies": []`.
- **`extra`** is free data for your scripts, for example `{"answers": ["approve", "reject"]}` for an approval.
- The replies and the results are handed out in order and never twice. If the code asks for more than the scenario
  has, the run stops there and `compare_runs.py` names the scenario. Either the scenario is too short, or one side
  makes a call that the other side doesn't make. Find out which.
- If two tool calls of one reply go to the same tool, their results go to the calls in the order in which the
  framework runs them. Give both the same result, or put the calls into two replies.
- Two cases can't be scripted, because the model class itself handles them: a reply that is cut off or filtered,
  and tool arguments that are not valid JSON. Read in the installed packages what each side does then, and say in
  the report that it was not run.

## The old side

Write a script that builds the old code with the scripted model and runs every scenario:

```python
# record_old.py: runs the scenarios on the old code. Start it from the root of the repository.
import os
import sys

os.environ["OPENAI_API_KEY"] = "dummy"
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
sys.path.insert(0, ".")
sys.path.insert(0, "<skill directory>/scripts")

from behavior_record import load_scenarios
from langchain.agents import create_agent
from record_langchain import LangChainRecorder

from weather_agent import SYSTEM_PROMPT, get_time, get_weather

recorder = LangChainRecorder("scripted")
tools = [recorder.stand_in(get_weather), recorder.watch(get_time)]
agent = create_agent(recorder.model(), tools=tools, system_prompt=SYSTEM_PROMPT)

for scenario in load_scenarios(sys.argv[1]):
    with recorder.run(scenario):
        result = agent.invoke({"messages": [("user", scenario["input"])]})
        recorder.finish(result["messages"][-1])
recorder.write(sys.argv[2])
```

Run it with the Python of the old code:
`python -B <folder>/record_old.py <folder>/scenarios.json <folder>/old-scripted.json`.

- **Call the code the way the project does.** If the callers go through a function of the project, such as
  `ask(question)`, call that function in your script, not the agent. Put the agent that you built with the
  scripted model in the place of the one that the function uses, for example `weather_agent.agent = agent`. Then
  the limit, the handling of errors and what the caller gets back are part of the record. Do the same on the new
  side.
- **The model:** `recorder.model()` answers with the replies of the scenario and writes down the messages and the
  tools of every call. Build the old code again with it and with the same other arguments. For a module that builds
  its agent when it is imported, and for a graph whose nodes read a model from the module, see "Trying the old
  agent without a model" in `concept-mapping.md`. For a chain, see "Trying an old chain without a model" in
  `legacy-langchain.md`. If the code has several models, call `recorder.model()` for each: they share the replies
  in the order in which the code calls them.
- **The keys and the `.env` file:** the two lines at the top are rules 1 and 2 of "Scripted runs that are safe"
  in `concept-mapping.md`. They stand before the first import of the project.
- **The tools:** wrap every tool, because the record only has the calls of wrapped tools.
  `recorder.stand_in(tool)` doesn't run the tool and answers from `tool_results`: use it for every tool that
  writes, sends, costs money or reaches a service. `recorder.watch(tool)` runs the tool as it is: use it for a tool
  that only reads data inside the project. In a scripted run, a scenario that has `tool_results` for a watched
  tool makes it answer from them like a stand-in. So one scenario can make a tool fail that runs as it is in the
  others. The model reads the same about both as about the tool itself. Both take a function, a tool made with
  `@tool`, `StructuredTool` or `Tool(...)`, and an instance of a tool class, such as the tools of LangChain's
  library.
- **The arguments of a tool call** go into the record as the function got them, but only the ones that the model
  can send. What LangChain adds to a call is left out on purpose: the ID of the tool call, the state of the graph,
  a `ToolRuntime`, a configuration. The new side leaves out what Haystack adds. LangChain turns an argument into
  the type that the tool names for it, so the function can get a `date` where the model sent a text. The record
  writes such a value the way a model can send it: a date or a time as ISO text, a member of an `Enum` by its
  value, and a `Decimal`, a UUID or a path as its text.
- **A tool that pauses the run with `interrupt()`** runs again from its start after the resume. The record has
  that call once, when it ran to its end, and not the pause. A call that is never resumed is not in the record.
- **A tool with `response_format="content_and_artifact"`,** as `langchain-mcp-adapters` makes them for the tools
  of an MCP server: an entry of `tool_results` is the content, which is what the model reads, and the artifact is
  `None`. To set both, write the entry as `{"content": "...", "artifact": ...}`.
- **The run:** what the code does inside `with recorder.run(scenario):` goes into the record. An exception ends the
  run as `error`, or as `limit` if it is the `GraphRecursionError` of LangGraph, and the next scenario runs. If
  the code raises an error of its own at its limit, name the class:
  `LangChainRecorder("scripted", limit_errors=(StepLimitError,))`. If the code is to go on after an error, as a
  conversation does with its next question, catch the error inside the block.
- **Read the record after the run:** `python -B <skill directory>/scripts/behavior_record.py <folder>/old-scripted.json`
  prints one line per run, with how it ended. A mistake in your script ends a run as `error` too, and a scenario
  that is too short shows as "ran out".
- **The end:** `recorder.finish(...)` is the last line of the block. Pass what the caller of the old code reads as
  the answer: a text, or the message that holds it. For a run with several questions, pass the list of the
  answers. An answer that LangChain gives at its limit, such as "Agent stopped due to max iterations.", counts as
  `limit`. If the code tells its caller in another way that it stopped at the limit, say so yourself:
  `recorder.finish(answer, exit="limit", detail="...")`.
- **Structured output:** name the format when you make the recorder, for `response_format=Forecast` as for
  `model.with_structured_output(Forecast)`: `LangChainRecorder("scripted", structured_output_tools=["Forecast"])`.
  LangChain hands the format to a scripted model as one more tool, and a `structured` reply becomes a call to it.
  End such a run with `recorder.finish(None, structured_output=result.get("structured_response"))`, in every
  scenario, also when the value is `None`. `with_structured_output` works with the scripted model from
  LangChain 0.3 on. With an older version, put a stand-in with an `invoke` method in the place of that model.
- **Structured output, when the real model gets the format from the provider:** a scripted model gets the format
  as a tool, and LangChain then asks again after an answer that doesn't fit. The real model may never take that
  way, see "Structured output" in `concept-mapping.md`. If it doesn't, build the agent of your script with
  `response_format=ProviderStrategy(schema=Forecast)` from `langchain.agents.structured_output`, and leave
  `structured_output_tools` out. A `structured` reply then reaches the agent as JSON text, as from the provider,
  and an answer that doesn't fit stops the run. Measured with LangChain 1.5. Say in the report which way you
  recorded.
- **Approval:** your script gives the answers, as the caller of the old code does. Take them from
  `scenario["extra"]`.

An old agent reads a tool call in another form. Tell the recorder which one:

| The old code uses | Make the recorder with |
|---|---|
| `create_agent`, `create_react_agent` from `langgraph.prebuilt`, `create_tool_calling_agent`, `create_openai_tools_agent`, `model.bind_tools(...)` | nothing more: `form="tool_calls"` is the default |
| `create_openai_functions_agent`, `initialize_agent(..., agent=AgentType.OPENAI_FUNCTIONS)` | `form="function_call"`. A reply then has one tool call. |
| an agent that reads its actions from the text of the model: `create_react_agent` from `langchain.agents`, or an `AgentType` without "OPENAI" in its name | `form=write`, where `write` is a function of yours. It gets every reply as `{"text": ..., "tool_calls": [...]}` and returns the text that the model would write, in the format that the prompt of the agent asks for. |

## The new side

Write the same script for the new code:

```python
# record_new.py: runs the same scenarios on the new code. Start it from the root of the repository.
import os
import sys

os.environ["OPENAI_API_KEY"] = "dummy"
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "False"
sys.path.insert(0, ".")
sys.path.insert(0, "<skill directory>/scripts")

from behavior_record import load_scenarios
from haystack.dataclasses import ChatMessage
from record_haystack import HaystackRecorder

from weather_agent_haystack import build_agent, get_time, get_weather

recorder = HaystackRecorder("scripted")
agent = build_agent(recorder.generator())
tools = [recorder.stand_in(get_weather), recorder.watch(get_time)]

for scenario in load_scenarios(sys.argv[1]):
    with recorder.run(scenario):
        result = agent.run(messages=[ChatMessage.from_user(scenario["input"])], tools=tools)
        recorder.finish_agent(result)
recorder.write(sys.argv[2])
```

Run it with the Python of the new code:
`python -B <folder>/record_new.py <folder>/scenarios.json <folder>/new-scripted.json`.

- **The model:** `recorder.generator()` is a `MockChatGenerator` that answers from the scenario. Build the new code
  the same way as the real one, only with this generator. For a `Pipeline` or a sub-agent, call
  `recorder.generator()` for every ChatGenerator: they share the replies in the order of the calls.
- **The tools:** wrap the same tools the same way as on the old side. A tool is a stand-in on both sides or on
  none. `Agent.run` takes the wrapped tools as `tools=...`, so the agent itself stays as you built it.
- **A stand-in runs no code of the tool.** It is a plain `Tool` with the name, the description and the parameters
  of the tool. So a `ComponentTool` doesn't warm up its component, and nothing connects to a service. A watched
  tool runs as it is, with the `State` and the values that Haystack takes from the state.
- **When the two tools give back another kind of value,** one entry of `tool_results` can't serve both sides. The
  old tool may give back a text, and the new one an object that `outputs_to_string` turns into that text. Then
  make the stand-in of the new side with `recorder.stand_in(tool, as_text=True)`: an entry is then the text that
  the model reads, and the stand-in hands it over as it is. It skips the `outputs_to_string` of the tool and
  writes nothing into the state for `outputs_to_state`. Say in the report that no run has shown how the new tool
  makes its text.
- **Call the code the way the project does,** as on the old side. If the callers go through a function of the new
  module, call that function, and put the scripted parts into the agent that it uses:
  `module.agent.chat_generator = recorder.generator()` and `module.agent.tools = [recorder.stand_in(...), ...]`.
  End the run with `recorder.finish(answer)` then. If that function raises an error of its own at the limit,
  name the class: `HaystackRecorder("scripted", limit_errors=(StepLimitError,))`. The run then ends as `limit`,
  as the run of the old code does at its limit.
- **The end:** `recorder.finish_agent(result)` reads the exit reason and the last message from what `Agent.run`
  gave back. For an agent with a structured output, call
  `recorder.finish_agent(result, structured_output_key="structured_output")`. For a `Pipeline`, or when the caller
  reads something else than the last message, call `recorder.finish(answer)` or
  `recorder.finish(answer, structured_output=value)`. For a workflow that returns several fields, pass the text
  that a person reads as the answer and the whole result as `structured_output`, on both sides.
- Pass the same thing as the answer on both sides: what the caller reads. If the old script passes `None`, because
  the caller only reads the structured output, the new script passes `None` too.

## Compare the two records

```
python -B <skill directory>/scripts/compare_runs.py <folder>/old-scripted.json <folder>/new-scripted.json
```

The script needs no package, so any Python runs it. It gives one status per behavior and scenario, and then a
summary over all scenarios:

```
E1: system prompt: different (model calls 1 and 2; only spaces or line breaks at the start or the end differ)
    old: "You are a weather assistant.\n"
    new: "You are a weather assistant."
E1: tool calls and their arguments: different (after model call 1; `get_weather`, argument days)
    old: 2.0
    new: 2
E1: structured output: not compared (neither run has a structured output)
E1: same: tool names, tool descriptions, tool parameters, messages of each model call, number of model calls

E2: different as in E1: system prompt, tool calls and their arguments

Summary
system prompt: different (in all 3 scenarios)
tool names: same
```

| Behavior | What is compared |
|---|---|
| system prompt | the text of the system messages at the start of every model call |
| tool names, tool descriptions, tool parameters | what the model gets for every tool, in every model call |
| messages of each model call | the role, the text, the tool calls and the tool results of every message after the system prompt |
| number of model calls | how often each side called the model |
| tool calls and their arguments | which wrapped tool ran after which model call, with which arguments of the model, and whether it failed |
| exit reason | `finished`, `limit` or `error`. The line also has what each framework itself says. |
| structured output | the value, for runs that have one |
| final answer | the text that your scripts passed as the answer |

- `different` names every place where the two sides differ, with both values. The same difference in several
  model calls is named once, with the calls. `--json` prints every value in full.
- `not compared` names the reason. A behavior is also not compared when a record doesn't have it.
- A finding that an earlier scenario has is printed once. The later scenario says "as in" and the name of the
  earlier one.
- The script evens out only how things are written: the IDs of tool calls, the order of the keys of an object,
  and the order of the tool calls of one reply. It never decides that a difference is fine. `2` and `2.0` are
  different, and so are two texts that differ in a space at the end.
- "A scenario ran out" at the end of the output means that a side asked for more replies or more results of a tool
  than the scenario has. The end of that run is then not compared.
- "What the function of a tool gave back differs" lists the calls whose function gave back another value, or
  failed with another error, on the two sides. It is not counted as a difference: the tools of the two frameworks
  give back other kinds of values for the same text. What the model read of a result is compared under "messages
  of each model call". Read the list, and name an entry in the report if the new code uses that value in another
  place, such as the state.
- The exit code is 0 if nothing differs, 1 if something differs, a scenario is in only one record or a scenario
  ran out, and 2 if a record can't be used. It is no pass or fail: a difference that may stay keeps it at 1.

When a status is `different`: read both values, find the cause in the new code, fix it, run the new side again and
compare again. Don't change a scenario or a record to get `same`. If you have to change the scenario file, run both
sides again.

## Differences you will see

These come from the two frameworks, not from a mistake of yours. The part named has the reason, and what to do
with the difference.

| The line says | See |
|---|---|
| system prompt: only spaces or line breaks at the start or the end differ | "The agent" in `concept-mapping.md` |
| tool descriptions: the same words with other spaces and line breaks | "Tools" in `concept-mapping.md` |
| tool calls and their arguments: `2.0` on the old side and `2` on the new one, or a number that arrives as text | "Tool arguments" under "Tools" in `concept-mapping.md` |
| tool calls and their arguments: a time that ends in `+00:00` on the old side and in `Z` on the new one, a `Decimal` that is a text on the old side only, or a Pydantic model with its defaults on the old side only | "Typed tool arguments" under "Tools" in `concept-mapping.md` |
| a missing, a wrong or an extra argument: only one side has a call of the tool, or its tool message is an error | the table of cases under "Tools" in `concept-mapping.md` |
| after a failing tool: another number of model calls and another exit reason | "Tool errors" under "Tools" in `concept-mapping.md`. For an `AgentExecutor`, "Agents" in `legacy-langchain.md`. |
| a reply with no text and no tool call: the new side has one more model call | "The agent" in `concept-mapping.md` |
| a final answer that doesn't fit its format: another number of model calls, another exit reason | "Structured output" in `concept-mapping.md`, and the provider way under "The old side" above |
| at the limit: another number of model calls, or a final answer on one side only | "Limits" in `concept-mapping.md`. For an `AgentExecutor`, "Agents" in `legacy-langchain.md`. |

Two differences stand in no other file:

- **The text of a tool message after a failed call.** Each framework writes the error for the model in its own
  words. Name it in the report. For arguments that the function of a tool doesn't take, the text of a stand-in
  of the new side ends with "missing a required argument: 'city'", where the tool itself says
  "get_weather() missing 1 required positional argument: 'city'": a stand-in never calls the function.
- **An agent that reads its actions from the text of the model has no tools on the old side.** They stand in its
  prompt. Say in the report that the tools and the messages of such an agent can't be compared.

Every other difference is yours to explain. A difference may stay only if the approved spec or a reference file
says so, or if Haystack gives you no way to remove it.

## The old code on the real model, and its replay

Do this only if the user said yes to it at the stop of step 2. It shows what the scripted runs can't: what the old
code does with the replies of the real model, in the form in which the real model class gets and gives them.

**The old side.** Change the script of the old side in three places:

```python
recorder = LangChainRecorder("model")
tools = [recorder.watch(get_weather), recorder.watch(get_time)]
agent = create_agent(MODEL, tools=tools, system_prompt=SYSTEM_PROMPT)

scenario = scenarios[sys.argv[2]]
with recorder.run(scenario):
    request = {"messages": [("user", scenario["input"])]}
    result = agent.invoke(request, config={"callbacks": [recorder.listener()]})
    recorder.finish(result["messages"][-1])
recorder.write(sys.argv[3], add=True)
```

- The code keeps its real model. `recorder.listener()` only listens: pass it where the code is called. Old chains
  take it as `chain.run(..., callbacks=[recorder.listener()])`.
- The tools run for real, so there is no stand-in. In a run on the model, a watched tool always runs, also in a
  scenario that has `tool_results` for it. `recorder.watch(tool)` writes down which calls reached the function of
  a tool, and which of them failed with which exception. The replay needs that: a call that the user rejected, or
  that LangChain refused for its arguments, then gets no result, and a failed call fails again with the same
  class and message. If you can't put the watched tools into the old code without changing how it is built,
  leave the tools as they are. The replay then takes every tool message as the result of a call that ran, and a
  message that LangChain marks as an error as a call that failed with that text.
- A tool that writes or sends something does so in this run. Say that in the estimate at the stop of step 2, or
  leave that example out.
- Run one example per process, with a time limit and a log, the way `live-runs.md` says. `add=True` keeps the runs
  that the file already has for the other examples.
- This run takes only the name and the input from a scenario. The replies come from the model.

**The new side.** Run the new code on the replies of that record:

```python
import json

from behavior_record import load_scenarios, replay_scenarios

recorder = HaystackRecorder("replay")
with open(sys.argv[2], encoding="utf-8") as record:
    scenarios = replay_scenarios(load_scenarios(sys.argv[1]), json.load(record))
tools = [recorder.stand_in(get_weather), recorder.stand_in(get_time)]
```

The rest of the script is the same as for the scripted runs. Every tool is a stand-in here. Then compare:
`python -B <skill directory>/scripts/compare_runs.py <folder>/old-model.json <folder>/new-replay.json`.

- A stand-in of a replay hands the model the text that the model of the old code read as the result of that tool
  call, as it is. It skips the `outputs_to_string` of the new tool and writes nothing into the state for
  `outputs_to_state`: the record has the text of the old tool, not the kind of value that the new tool gives back.
  So the replay shows what the new code does with the same conversation, not how the new tool makes its text.
- The results stand in the order in which the model asked for the calls, also when the calls of one reply ran
  side by side on the old side.
- If a later part of the new code reads what a tool writes into the state, a stand-in can't serve it. For a tool
  that only reads data inside the project, use `recorder.watch(tool)`: in a replay, a watched tool always runs.
  For any other tool, say in the report that this part was not replayed.
- A call that failed on the old side fails in the replay with the same message. If its class is not built in,
  it fails as a `RuntimeError`, unless you give the recorder a class for the name:
  `HaystackRecorder("replay", error_classes={"ToolException": WeatherError})`.
- `messages of each model call: same` means: with the same replies, the new code sends the model the same
  conversation at every call. Then the model has the same to go on as with the old code.
- "A scenario ran out" on the new side means that the new code asks the model once more than the old code did, for
  example after a tool that failed.
- The tools are not compared here. A real model class can send them in another form than a scripted run shows.
  Compare them on the scripted runs.

## What the check can't show

- **What the real model answers to the new code.** The replay gives the new code the replies that the old code got.
  Only the run of the examples on the model, see `live-runs.md`, shows one real answer per example.
- **The form in which a real model class sends the tools and the format of the answer,** such as the strict form of
  OpenAI. See "Structured output" in `concept-mapping.md`.
- **The model ID and the model parameters.** A scripted model has none. Compare them by reading the code of
  both sides: the model ID and every argument that the old code gives its model class, next to the arguments of
  the new ChatGenerator.
- **A reply that is cut off or filtered, and tool arguments that are not valid JSON.** The model class handles
  them, and a scripted model stands in for the model class.
- **What the caller prints or logs.** Only the answer that your scripts pass is compared.
- **The real code of a tool that ran as a stand-in,** and an embedder or a search, see `document-search.md`. In a
  replay this includes how the new tool turns its result into text and what it writes into the state.
- **Model calls that run side by side.** Their order can change from run to run. Script such a case so that the
  order doesn't matter, or name the difference in the order in the report.
- **Parts of a message that are not text.** An image or a file is written down as `[image]` or `[file]`.

## What goes into the report

- The table "Compared with the old code": one row per behavior, with the status from the summary of
  `compare_runs.py` for the scripted runs and for the replay, and a note for every `different` and every
  `not compared`. In the note of a `different`, say in how many scenarios it differs and name them: one
  scenario that shows an approved difference turns the whole row to `different`.
- The names of the scenarios, which tools ran as stand-ins, and the folder with the records.
- For every difference that stays: what differs, why, and which statement of the spec or which reference file
  allows it.
- If the old code was not run at all: say so, and write `not compared` in every row.
