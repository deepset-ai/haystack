# Running the examples on a real model

Use this in step 5, and only if the user said yes to model calls at the stop of step 2. A run on a real model costs
money and can hang, so it gets limits, a log and a stop rule. Checked against Haystack 3.6.

## What the user agreed to

At the stop of step 2 you gave an estimate for every example, see `SKILL.md`. That estimate is the limit of what
you may spend:

- Before the first run, count again with the code you built. The scripted runs of step 5 show how many model calls
  each example makes. If an example now needs more than you told the user, ask again before you run it.
- If a run makes more model calls than the estimate, stop after that example and tell the user.
- Run only the new code. This version of the skill does not run the old code on a model.

## Limits for every run

- **A time limit per request, and no retries.** The check should fail fast and not wait. Don't change the code you
  built for this: the old code set no timeout, so the new code sets none either. For `OpenAIChatGenerator` and the
  OpenAI embedders, set the environment variables `OPENAI_TIMEOUT=60` and `OPENAI_MAX_RETRIES=0` for the run. For
  another ChatGenerator, look up its arguments for the timeout and the retries, and pass a ChatGenerator with
  them to the function that builds the agent or the pipeline.
- **A time limit for the whole example.** A request limit doesn't bound a loop with many calls. Run every example
  as a process of its own and stop it after a fixed time, as in the script below. Take three times what the
  scripted run of that example took per model call, times the number of calls, and at least 120 seconds.
- **One example at a time,** the cheapest one first. Read its result before you start the next one.

## One process per example, with a log

Write a small script that runs one example and prints one line. Keep it and the log outside the repository, in the
temporary folder of the system.

```python
# run_example.py: runs one example of the spec with the new code and prints what it used
import sys
import time

from haystack.dataclasses import ChatMessage

from weather_agent_haystack import agent

EXAMPLES = {"E1": "What is the weather in Berlin?", "E2": "How warm is it in Madrid in Fahrenheit?"}

started = time.monotonic()
result = agent.run(messages=[ChatMessage.from_user(EXAMPLES[sys.argv[1]])])
print(f"{sys.argv[1]}: {time.monotonic() - started:.1f} s, {result['step_count']} model calls, {result['token_usage']}")
print(result["last_message"].text)
```

```python
# run_live.py: starts run_example.py for one example, writes everything to a log, and stops it after a time limit
import subprocess
import sys
import time

example, limit = sys.argv[1], int(sys.argv[2])
started = time.monotonic()
with open("live-run.log", "a", encoding="utf-8") as log:
    try:
        done = subprocess.run(
            [sys.executable, "-u", "run_example.py", example], stdout=log, stderr=subprocess.STDOUT, timeout=limit
        )
        log.write(f"{example}: exit status {done.returncode} after {time.monotonic() - started:.0f} s\n")
    except subprocess.TimeoutExpired:
        log.write(f"{example}: stopped after {limit} s without a result\n")
```

- `-u` makes Python write every line at once, so the log shows how far a run came when it hangs.
- For an `Agent`, the number of model calls is `result["step_count"]` and the tokens are in
  `result["token_usage"]`.
- For a `Pipeline`, every reply has its tokens in `reply.meta["usage"]`. Pass `include_outputs_from={...}` with the
  names of all ChatGenerators to get their replies, and count one model call per reply. A ChatGenerator in a loop
  only shows its last reply this way: count its runs in the component that ends the loop.
- An embedder returns its tokens in `meta["usage"]` of its result. Building an index is one paid run of its own:
  do it once, and say so in the estimate.

## When to stop

Stop at the first of these, don't run the example again, and don't start the next one:

- the status 429 or 503 from the provider, or an error about a quota or a rate limit. With no retries these show
  up at once, for OpenAI as `RateLimitError` or `InternalServerError`.
- the time limit of the example
- more model calls than the estimate
- an error of the new code. Fix it with scripted runs first, see step 5 of `SKILL.md`, and ask the user before you
  run the example on the model again.

Tell the user what happened, with the last lines of the log.

## What goes into the report

Under "Checked", one line per example that ran: whether the result fits its `Expected:` line, the time, the number
of model calls and the tokens. Add the path of the log, the limits you set, and every example that did not run,
with the reason. The limits belong to the check only: say that the code you built sets no timeout and no number of
retries of its own, if the old code set none.
