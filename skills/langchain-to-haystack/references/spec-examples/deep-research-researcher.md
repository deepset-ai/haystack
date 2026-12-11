---
spec: "0.1"
type: agent
name: deep-research-researcher
summary: Researches one sub-question on the web and returns a short summary with the exact URLs of its sources.
tags: [research, web-search]
source: https://github.com/deepset-ai/haystack-core-integrations/tree/0c5e5576f071b84747e42ecc312f22d758a3baa9/integrations/agent_pack/src/haystack_integrations/agent_pack/deep_research
---
# Deep research researcher

## Use case

Find evidence for one focused question on the web and sum it up. The deep research agent uses it for each of its sub-questions.

## User scenarios

### Research a sub-question

The agent gets one sub-question.

- **E1**
  - Input: "What does the EU AI Act require from providers of general-purpose AI models?"
  - Expected: the agent returns a few short paragraphs with the full URL of the source after each finding, followed by a list "Sources:" with every URL it used. [source: prompts.py:34-37]

### Read a file that is not a web page

A search result points to a file that is neither HTML nor PDF.

- **E2**
  - Given: the best search result is a spreadsheet file.
  - Input: "How many electric cars were registered in Norway in 2025?"
  - Expected: reading the file (T2) gives the answer that it was not read, because only HTML and PDF are read. [source: tools.py:60-63]

## Requirements

- **R1** The agent must search the web (T1) before it answers. [source: prompts.py:29]
- **R2** The agent must read a full page (T2) only when a search result looks useful but says too little. [source: prompts.py:30]
- **R3** When a search is done, the agent must note what it learned and what is still missing (T3). [source: prompts.py:31]
- **R4** When the agent has enough evidence, the agent must stop using tools and write its summary. [source: prompts.py:32]
- **R5** The agent must only state what the sources support. [source: prompts.py:40]
- **R6** The agent must copy every URL exactly as the search returned it and must not shorten or invent a URL. [source: prompts.py:39]
- **R7** The agent must end its summary with a list of every URL it used. [source: prompts.py:37]
- **R8** The agent must summarize a page only with what the page says about the question, with the page summary model (D2). [source: prompts.py:73-75]
- **R9** If a page is neither HTML nor PDF, or has no text that can be read, the agent must treat it as not read. [source: tools.py:60-65]
- **R10** If a page can't be fetched, the agent must go on with the error as the answer of the tool. [source: tools.py:53-54]
- **R11** The agent must tell every model today's date. [source: prompts.py:25]
- **R12** The agent must only read from the web and must not change anything there. [inferred]

## Inputs and outputs

- Input: one sub-question as a chat message.
- Output: a summary of a few short paragraphs with the URLs of the sources, and a list of these URLs.

## Tools, data, and integrations

- **T1** Search the web and return results with their URLs. [source: agent.py:71-73, prompts.py:29]
  - Type: tool
  - Name: `web_search`
  - Secret: `TAVILY_API_KEY`
- **T2** Fetch a web page or a PDF and return a summary of the parts that matter for a question. [source: tools.py:95-104]
  - Type: tool
  - Name: `read_url`
- **T3** Write down a short reflection: what is known, what is missing, and whether to go on. [source: tools.py:107-113]
  - Type: tool
  - Name: `think_tool`

## Technical decisions

- **D1** Chat model: GPT-5.4 mini. [source: agent.py:135]
- **D2** Page summary model: GPT-5.4 mini. [source: agent.py:136]
- **D3** Model calls per run: at most 20. [source: agent.py:97]
- **D4** Results per search: 10. [source: agent.py:73]
- **D5** Text of a page that goes to the page summary model: at most 50,000 characters. [source: agent.py:100]
