# The migration report

Use this in step 7. Give the report as your last message. Write it to a file only if the user asks.

## What goes into it

- Give every requirement one status. "built": the new code does what the requirement says. "built differently":
  it does, but in a way that a caller or a user can notice, such as another error class, another text or no
  second call. "not built": it doesn't.
- A requirement that is a rule of a prompt is "built" when the same prompt reaches the model. Say that it was
  not run on a model. A requirement that you rewrote to the user's answer is "built" too, with a note on what the
  old code did.
- Any other statement of the spec that you built differently or not at all gets a row in the same table.
- Fill the table "Compared with the old code" from the summary of `compare_runs.py`: one status per behavior
  for the scripted runs, and one for the replay if there was one. Every `different` and every `not compared`
  gets a note. A requirement is not "the same as before" because it is "built": only this table says what was
  compared. If the old code was not run, every row is `not compared`, with the reason.
- The reference files say in many places what to name in the report. Go through the ones you loaded once more,
  for example with `grep -n -i report <skill directory>/references/<file>`, and put in every point that fits
  this code.

## The format

Keep the headings and their order. Under a heading with nothing to report, write "None". With more than one spec,
write "Requirements" and "Technical decisions" once per spec.

```
# Migration report: <name of the agent>

## Built
- <file>: <what it holds>

## Requirements
| Requirement | Status | Note |
|---|---|---|
| R1 | built | |
| R2 | built differently | <what differs and why> |
| R3 | not built | <why, and what the user can do> |

## Technical decisions
- D1 <name>: <value> -> <how it is set in the code>

## Your answers
- <the question in a few words>: <the answer> -> <what it changed in the spec, or "confirms R4">

## Not built
- <what the old code does>: <why there is no match> -> <what the user can do>

## Checked
- <what you ran and what came out, or why you did not run it>

## Compared with the old code
| Behavior | On scripted replies | On the replies of the real model | Note |
|---|---|---|---|
| System prompt | different | different | <what differs, and why it stays> |
| Tool names | same | not compared | <the reason> |
| Tool descriptions | | | |
| Tool parameters | | | |
| Messages of each model call | | | |
| Number of model calls | | | |
| Tool calls and their arguments | | | |
| Exit reason | | | |
| Structured output | | | |
| Final answer | | | |
- Scenarios: <names>. Stand-ins: <tools>. Records: <folder>
- The old code on a model: <its own model | <model ID> in the place of <model ID>, which is gone | no run of the
  old code on a model: <reason> | the user said no>
- Model ID and model parameters: <same, or what differs>
- Not shown by this comparison: what the real model answers to the new code.

## Needs
- Packages that the project's dependency file doesn't list yet: <packages>
- Environment variables: <names>

## Left for you
- The old code, the LangChain packages, the dependency file and the README are as they were.
- The labels in the spec point to the old code.
- <differences that belong to no requirement, such as other defaults, other log lines or another error class>
- <requirements you have to decide on, and anything else the user has to do>
```
