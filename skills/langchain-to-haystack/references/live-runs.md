# Running the examples on a real model

Use this in step 5, and only if the user said yes to model calls at the stop of step 2. A run on a real model costs
money and can hang, so it gets limits, a log and a stop rule. Checked against Haystack 3.6.

## What the user agreed to

At the stop of step 2 you gave an estimate for every example, see `SKILL.md`. That estimate is the limit of what
you may spend:

- Before the first run, count again with the code you built. The scripted runs of step 5 show how many model calls
  each example makes. If an example now needs more than you told the user, ask again before you run it.
- Hold every run to the estimate while it runs, not only after it. For an `Agent`, the script below lowers its step
  limit to the top of the estimate, for the check only. If the run stops there, the example needs more model calls
  than you told the user: stop after that example and tell the user. A `Pipeline` has no such limit: count its
  model calls after the run, and if they are more than the estimate, stop after that example and tell the user.
- Run only the new code. This version of the skill does not run the old code on a model.

## Limits for every run

- **A time limit per request, and no retries.** The check should fail fast and not wait. Don't change the code you
  built for this: the old code set no timeout, so the new code sets none either. Build the agent or the pipeline
  as for the scripted runs of step 5, with a function that takes the ChatGenerator, and pass it one with the same
  model and other arguments as the built code, plus the limits. For `OpenAIChatGenerator` and the OpenAI
  embedders, these are `timeout=60` and `max_retries=0`. For another ChatGenerator, look up its arguments for the
  timeout and the retries. Do the same for the embedders, and for every hook with a ChatGenerator of its own.
- **A time limit for the whole example.** A request limit doesn't bound a loop with many calls. Run every example
  as a process of its own and stop it after a fixed time, as in the script below. Take the most model calls the
  estimate allows, those of hooks included, times 60 seconds, the time limit of one request. Add the time that the
  tools can take, or a slow tool stops a run that would have finished: for every tool call that reaches a
  service, the time limit of that call, or 30 seconds if it has none. Take at least 120 seconds.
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

from weather_agent_haystack import build_agent

EXAMPLES = {"E1": "What is the weather in Berlin?", "E2": "How warm is it in Madrid in Fahrenheit?"}
MOST_CALLS = {"E1": 2, "E2": 4}  # the top of the estimate the user agreed to

example = sys.argv[1]
agent = build_agent(OpenAIChatGenerator(model="gpt-5.4-mini", timeout=60, max_retries=0))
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

## When to stop

Stop at the first of these, don't run the example again, and don't start the next one:

- the status 429 or 503 from the provider, or an error about a quota or a rate limit. With no retries these show
  up at once, for OpenAI as `RateLimitError` or `InternalServerError`.
- the provider says that the model doesn't exist, or refuses a parameter. See "Is the model still there?" and "A
  parameter that the model refuses" in `chat-models.md`, and ask the user.
- the time limit of the example
- more model calls than the estimate, or a stop at the top of the estimate
- an error of the new code. Fix it with scripted runs first, see step 5 of `SKILL.md`, and ask the user before you
  run the example on the model again.

Tell the user what happened, with the last lines of the log.

## What goes into the report

Under "Checked", one line per example that ran: whether the result fits its `Expected:` line, the time, the number
of model calls and the tokens. Add the path of the log, the limits you set, and every example that did not run,
with the reason. The limits belong to the check only: say that the code you built sets no timeout and no number of
retries of its own, if the old code set none.
