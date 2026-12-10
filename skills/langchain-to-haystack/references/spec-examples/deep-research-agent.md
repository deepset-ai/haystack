---
spec: "0.1"
type: agent
name: deep-research-agent
summary: Researches a question on the web and writes a structured Markdown report with citations.
tags: [research, web-search, report]
source: https://github.com/deepset-ai/haystack-core-integrations/tree/0c5e5576f071b84747e42ecc312f22d758a3baa9/integrations/agent_pack/src/haystack_integrations/agent_pack/deep_research
---
# Deep research agent

## Use case

Answer a question that needs information from many web sources. People use it when a quick answer is not enough and they want a report with sources they can check.

## User scenarios

### Research a question

A person asks a question that has several sides.

- **E1**
  - Input: "How do the EU and the US regulate general-purpose AI models?"
  - Expected: the agent returns a Markdown report with a summary paragraph, sections with headings, a link to the source on every fact, and a list of the sources at the end. [source: prompts.py:87-94]

### Ask in another language

A person asks in a language other than English.

- **E2**
  - Input: "Wie wirkt sich die Arbeit im Homeoffice auf die Produktivität aus?"
  - Expected: the agent returns the report in German. [source: prompts.py:15-16, prompts.py:80]

## Requirements

- **R1** The agent must rewrite the question into a research brief of 3 to 5 sentences before the research starts. [source: prompts.py:6-12, hooks.py:46-50]
- **R2** The agent must not add limits or facts to the brief that the person did not state. [source: prompts.py:14-15]
- **R3** The agent must split the brief into sub-questions that don't overlap, at most as many as the limit allows (D5). [source: prompts.py:49-51]
- **R4** The agent must hand each sub-question to the researcher (T1) once, all of them in the same step, so that the researchers work at the same time, as many as the limit allows (D6). [source: prompts.py:52-53]
- **R5** When the summaries of the researchers are back, the agent must check with a reflection (T2) whether they cover the brief. [source: prompts.py:54]
- **R6** If a part of the brief is still not covered, the agent must do at most one more round and research only that part. [source: prompts.py:54-55]
- **R7** The agent must not research a sub-question a second time, also not in other words. [source: prompts.py:56]
- **R8** The agent must keep the summary of every researcher as a note. [source: agent.py:155]
- **R9** If a researcher returns no summary, the agent must go on without it. [source: agent.py:44-47]
- **R10** The agent must write the report only from the notes and must not add facts that are not in them. [source: prompts.py:83-84, prompts.py:89]
- **R11** The agent must open the report with a summary of one paragraph, use headings for its sections, and end it with a list of the sources. [source: prompts.py:87-88, prompts.py:94]
- **R12** The agent must put a link to the source on every sentence of the report that states a fact from the notes. [source: prompts.py:90-91]
- **R13** The agent must use only the exact URLs from the notes and must not shorten or invent a URL. [source: prompts.py:92-93]
- **R14** The agent must write the brief and the report in the language of the question. [source: prompts.py:15-16, prompts.py:80]
- **R15** The agent must tell every model today's date. [source: prompts.py:7, prompts.py:46, prompts.py:80]
- **R16** The agent must only read from the web and must not change anything there. [inferred]

## Inputs and outputs

- Input: one question as a chat message.
- Output: the report in Markdown. The brief and the notes come back together with it.

## Execution logic

1. **Write the brief**: Rewrite the question into a research brief with the brief model (D2). From here on, the brief takes the place of the question.
2. **Research**: The model splits the brief into sub-questions and hands them to the researcher (T1). This part is not fixed: the model decides on the sub-questions and on a second round.
3. **Write the report**: Write the report from the brief and the notes with the report model (D3). The report is the answer of the agent.

## Tools, data, and integrations

- **T1** Research one sub-question on the web and return a short summary with its sources. [source: agent.py:147-156]
  - Type: agent
  - Name: `research_subtopic`
  - Location: `deep-research-researcher.md`
- **T2** Write down a short reflection: what is known, what is missing, and whether to go on. [source: tools.py:107-113]
  - Type: tool
  - Name: `think_tool`

## Technical decisions

- **D1** Chat model: GPT-5.4. [source: agent.py:133]
- **D2** Brief model: GPT-5.4. [source: agent.py:134]
- **D3** Report model: GPT-5.4. [source: agent.py:137]
- **D4** Model calls per run: at most 8, not counting the brief and the report. [source: agent.py:91]
- **D5** Sub-questions: at most 5. [source: agent.py:99]
- **D6** Researchers at the same time: at most 5. [source: agent.py:98]
