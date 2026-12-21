# Running the examples on a real model

Use this for the two runs on a real model, each only if the user said yes to it at the stop of step 2: the run of
the old code in step 3, and the run of the new code in step 6. A run on a real model costs money and can hang, so it
gets limits, a log and a stop rule. The run of the old code was tried with a scripted model in the place of the
real one.

## Contents

- What the user agreed to: the estimate is the limit of what you may spend
- Limits for every run: a time limit per request and per example, one example at a time
- One process per example, with a log: the two scripts, and how to count model calls and tokens
- The old code on the model: the script for the run in step 3, and which model it runs with
- When to stop
- What goes into the report

## What the user agreed to

At the stop of step 2 you gave an estimate for every example, see `SKILL.md`. That estimate is the limit of what
you may spend, for each of the two runs on its own:

- Before the first run, count again. The scripted runs of step 3 show how many model calls each example makes with
  the old code, and the ones of step 6 with the code you built. If an example now needs more than you told the
  user, ask again before you run it.
- Hold every run to the estimate while it runs, not only after it. For an `Agent`, the script below lowers its step
  limit to the top of the estimate, for the check only. If the run stops there, the example needs more model calls
  than you told the user: stop after that example and tell the user. A `Pipeline` has no such limit: count its
  model calls after the run, and if they are more than the estimate, stop after that example and tell the user.
- Run every example once per side. Don't run the old code a second time to get a better record.

## Limits for every run

- **A time limit per request, and no retries.** The check should fail fast and not wait. Don't change the code you
  built for this: the old code set no timeout, so the new code sets none either. Build the agent or the pipeline
  as for the scripted runs of step 6, with a function that takes the ChatGenerator, and pass it one with the same
  model and other arguments as the built code, plus the limits. For `OpenAIChatGenerator` and the OpenAI
  embedders, these are `timeout=60` and `max_retries=0`. For another ChatGenerator, look up its arguments for the
  timeout and the retries. Do the same for the embedders, and for every hook with a ChatGenerator of its own.
  If the code sets a timeout for a request itself, that one holds, in the old code as in the code you built from
  it: don't lower it for the check. A model that thinks for a long time can need it.
- **A time limit for the whole example.** A request limit doesn't bound a loop with many calls. Run every example
  as a process of its own and stop it after a fixed time, as in the script below. Take the most model calls the
  estimate allows, those of hooks included, times the time limit of one request: 60 seconds, or the timeout that
  the code sets itself. A code that waits up to 300 seconds for a request needs 300 seconds per model call here,
  or the limit of the example stops a run that the code would have finished. Add the time that the tools can
  take, or a slow tool stops a run that would have finished: for every tool call that reaches a service, the
  time limit of that call, or 30 seconds if it has none. Take at least 120 seconds.
- **One example at a time,** the cheapest one first. Read its result before you start the next one.

## One process per example, with a log

Write a small script that runs one example and prints what it used, and a second one that starts it with a time
limit and a log. Keep both and the log together outside the repository, in a folder in the temporary folder of
the system.

```python
# run_example.py: runs one example of the spec with the new code and prints what it used
import sys
import time

sys.path.insert(0, ".")  # the root of the repository, where run_live.py is started

from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

from weather_agent_haystack import MODEL_NAME, build_agent

EXAMPLES = {"E1": "What is the weather in Berlin?", "E2": "How warm is it in Madrid in Fahrenheit?"}
MOST_CALLS = {"E1": 2, "E2": 4}  # the top of the estimate the user agreed to

example = sys.argv[1]
agent = build_agent(OpenAIChatGenerator(model=MODEL_NAME, timeout=60, max_retries=0))
built_limit = agent.max_agent_steps
agent.max_agent_steps = min(built_limit, MOST_CALLS[example])

started = time.monotonic()
result = agent.run(messages=[ChatMessage.from_user(EXAMPLES[example])])
print(f"{example}: {time.monotonic() - started:.1f} s, {result['step_count']} model calls, {result['token_usage']}")
if result["exit_reason"] == "max_agent_steps" and agent.max_agent_steps < built_limit:
    print(f"{example}: stopped at the top of the estimate, {agent.max_agent_steps} model calls")
print(result["last_message"].text)
```

```python
# run_live.py: starts run_example.py for one example, writes everything to a log, and stops it after a time limit
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
example, limit = sys.argv[1], int(sys.argv[2])
started = time.monotonic()
with open(here / "live-run.log", "a", encoding="utf-8") as log:
    try:
        done = subprocess.run(
            [sys.executable, "-B", "-u", str(here / "run_example.py"), example],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=limit,
        )
        log.write(f"{example}: exit status {done.returncode} after {time.monotonic() - started:.0f} s\n")
    except subprocess.TimeoutExpired:
        log.write(f"{example}: stopped after {limit} s without a result\n")
```

- Start `run_live.py` from the root of the repository, for example `python -B /tmp/live-check/run_live.py E1 120`.
  `run_example.py` then finds the modules of the project, and `-B` keeps Python from leaving a `__pycache__`
  folder in the repository.
- `-u` makes Python write every line at once, so the log shows how far a run came when it hangs.
- The step limit of the check only goes down, never up. If the example is meant to reach the limit of the built
  code, the top of its estimate is that limit, and the script leaves it as it is.
- For an `Agent`, the number of model calls is `result["step_count"]` and the tokens are in
  `result["token_usage"]`. Both count only the agent's own ChatGenerator. A hook with a ChatGenerator of its own
  makes calls they leave out: a `BackupAnswerHook` one when the run ends at the step limit, the lower limit of the
  check too, and a `CompactionHook` with a `SummarizationCompactor` one or more each time it summarizes. Count
  these calls in the estimate as a line of their own. With a `BackupAnswerHook`, put one backup call into the
  estimate of every example, also of one that should not reach the limit: the lower limit of the check can set
  the hook off, and the user has to have agreed to that call before the run. After the run, add one call if a
  `BackupAnswerHook` is there and `exit_reason` is `"max_agent_steps"`. Say in the report that the summary calls
  and the tokens of all these calls are not counted.
- For a `Pipeline`, every reply has its tokens in `reply.meta["usage"]`. Pass `include_outputs_from={...}` with the
  names of all ChatGenerators to get their replies, and count one model call per reply. A ChatGenerator in a loop
  only shows its last reply this way: count its runs in the component that ends the loop.
- An embedder returns its tokens in `meta["usage"]` of its result. Building an index is one paid run of its own:
  do it once, and say so in the estimate.

## The old code on the model

In step 3, the same rules hold for the old code: one process per example, a time limit for the whole example, a
log, the cheapest example first. Start it with a copy of `run_live.py` from above that names this script in the
place of `run_example.py`. Keep it in the folder with the scenario file:

```python
# record_old_example.py: runs one example on the old code with its real model, and adds the run to the record
import sys
from pathlib import Path

sys.path.insert(0, ".")  # the root of the repository, where run_live.py is started
sys.path.insert(0, "<skill directory>/scripts")

from behavior_record import load_scenarios
from record_langchain import LangChainRecorder

from weather_agent import agent

here = Path(__file__).resolve().parent
example = sys.argv[1]
scenarios = {scenario["name"]: scenario for scenario in load_scenarios(here / "scenarios.json")}
recorder = LangChainRecorder("model")

with recorder.run(scenarios[example]) as run:
    request = {"messages": [("user", scenarios[example]["input"])]}
    result = agent.invoke(request, config={"callbacks": [recorder.listener()]})
    recorder.finish(result["messages"][-1])
print(f"{example}: {len(run.model_calls)} model calls, exit {run.to_dict()['exit']} {run.to_dict()['exit_detail']}")
recorder.write(here / "old-model.json", add=True)
```

- The old code runs as it is, with its real model and its real keys. `recorder.listener()` only listens. For the
  tools, and for the replay on the new code, see "The old code on the real model, and its replay" in
  `behavior-check.md`.
- Don't change the old code for this run, and don't lower its limit. Count the model calls after the run, from the
  line that the script prints. If they are more than the estimate, stop after that example and tell the user. The
  time limit of the example is what stops a run that loops.
- If the old code sets no timeout, a request can hang until the time limit of the example. Don't add one to the
  old code. If it sets one, count the time limit of the example with it, see "Limits for every run".
- An exception of the old code doesn't stop the script: the run ends as `error` and the line names the exception.
  Read it before you start the next example.

### Which model the old code runs with

The old code runs with the model that its files name. If that model is gone, see "Is the model still there?" in
`chat-models.md`, it runs with the model that the approved spec names. Give it that model in the first of these
ways that works, and change no file of the old code:

1. **The code already reads the model ID from outside:** an environment variable, an argument of the function
   that your script calls, or a setting that the caller passes. Set it there, in your script only.
2. **Your script builds the old code again,** the way the script of the scripted runs does: with the same model
   class, the same other arguments, and the model ID of the spec. It puts what it built in the place of the old
   one, for example `module.agent = create_agent(model=ChatOpenAI(model=MODEL_OF_THE_SPEC), ...)`.
3. **Neither works.** The model class of the old code is too old for the model, the provider refuses a parameter
   that this class always sends, or the provider answers that the model doesn't exist. The outcome then has a
   name: **no run of the old code on a model.** Stop at the first such answer. Don't try a third model, another
   model class or a newer package, and don't change the old code: each of these compares something else than the
   old code.

What follows from each way:

- With way 1 or 2 and the model of the spec, the record shows the old code on a model that it was not written
  for. Say so in the report, with both model IDs.
- With "no run of the old code on a model", there is no replay. In the table "Compared with the old code", every
  row of the column "On the replies of the real model" is `not compared`, with the reason. The scripted runs and
  the run of the new code on the model are not touched by this.

## When to stop

Stop at the first of these, don't run the example again, and don't start the next one:

- the status 429 or 503 from the provider, or an error about a quota or a rate limit. With no retries these show
  up at once, for OpenAI as `RateLimitError` or `InternalServerError`.
- the provider says that the model doesn't exist, or refuses a parameter. See "Is the model still there?" and "A
  parameter that the model refuses" in `chat-models.md`, and ask the user.
- the time limit of the example
- more model calls than the estimate, or a stop at the top of the estimate
- an error of the new code. Fix it with scripted runs first, see step 6 of `SKILL.md`, and ask the user before you
  run the example on the model again.

Tell the user what happened, with the last lines of the log.

## What goes into the report

Under "Checked", one line per example that ran with the new code: whether the result fits its `Expected:` line,
the time, the number of model calls and the tokens. One more line for the run of the old code: which examples ran,
and the number of model calls of each. Add the path of the log, the limits you set, and every example that did not run,
with the reason. The limits belong to the check only: say that the code you built sets no timeout and no number of
retries of its own, if the old code set none.

Under "Compared with the old code", the line "The old code on a model" says which model the old code ran with:
its own, the model of the spec in the place of one that is gone, or "no run of the old code on a model" with the
reason, see "Which model the old code runs with".
