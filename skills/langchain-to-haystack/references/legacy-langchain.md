# Old LangChain: chains, `AgentExecutor` and memory

Use this when the code uses chains, `RetrievalQA`, an `AgentExecutor`, `initialize_agent` or a memory class. Most
such code is on LangChain 0.x or imports from `langchain_classic`. Checked against Haystack 3.6 and LangChain 0.3.

## Contents

- Which generation the code is
- Don't upgrade LangChain first
- What each part becomes: the table that points to the sections below
- Prompts: braces, `ChatPromptTemplate`, `MessagesPlaceholder`
- A single model call: `LLMChain`, `prompt | llm | StrOutputParser()`
- Several chains in a row: `SequentialChain`
- Questions over documents: `RetrievalQA`
  - A search by words: `BM25Retriever` and `InMemoryBM25Retriever`
- Agents: `AgentExecutor`, `initialize_agent`, the limit, tool calls that go wrong
  - Function calling: one tool call per reply
  - A tool with one text input: `Tool(name=..., func=..., description=...)`
- Memory: `ConversationBufferMemory` and the other memory classes
- Trying an old chain without a model
- Tools from LangChain's library: `load_tools`
- Not covered

## Which generation the code is

| You see | It is |
|---|---|
| `from langchain import LLMChain, OpenAI`, `langchain.chat_models.ChatOpenAI`, `langchain.llms.OpenAI`, `initialize_agent(..., agent=AgentType....)`, `chain.run(...)`, `chain({...})` | LangChain 0.0.x, until January 2024 |
| `from langchain_openai import ChatOpenAI`, `langchain_core.prompts`, `hub.pull(...)`, `AgentExecutor(agent=..., tools=...)` with `create_tool_calling_agent`, `create_openai_tools_agent` or `create_react_agent`, `.invoke(...)` | LangChain 0.1 to 0.3 |
| `langchain_classic.chains`, `langchain_classic.agents`, `langchain_classic.memory` | old code that was moved to LangChain 1 without a rewrite |
| `from langchain.agents import create_agent` | LangChain 1. This is not old code: use `concept-mapping.md`. |

`create_react_agent` exists twice. The one from `langchain.agents` is old: the model writes its actions as text, and
an `AgentExecutor` runs them. The one from `langgraph.prebuilt` is the newer agent that `concept-mapping.md` covers.

## Don't upgrade LangChain first

Migrate straight from the old code. LangChain's own guide for the move to version 1 does not bring old code closer
to Haystack: it says to install `langchain-classic` and to change the imports. The chains, the `AgentExecutor` and
the memory stay as they are. Upgrading first would be a second migration with no gain.

Keep the old version installed while you work. You need it to see how the code behaves.

## What each part becomes

| Old LangChain | Haystack | See |
|---|---|---|
| `LLMChain(llm=..., prompt=...)`, `prompt \| llm \| StrOutputParser()` | a `ChatPromptBuilder` and a ChatGenerator | A single model call |
| `PromptTemplate`, `ChatPromptTemplate` | the template of a `ChatPromptBuilder` | Prompts |
| `SequentialChain`, `\|` over several model calls, or a function that calls several chains | one `Pipeline` | Several chains in a row |
| `RetrievalQA`, `RetrievalQAWithSourcesChain`, `ConversationalRetrievalChain`, `create_retrieval_chain` | a `Pipeline` with a retriever, a `ChatPromptBuilder` and a ChatGenerator | Questions over documents |
| `AgentExecutor`, `initialize_agent` | an `Agent` | Agents |
| `ConversationBufferMemory` and the other memory classes | the caller keeps the messages | Memory |
| `StrOutputParser` | `replies[0].text or ""` | A single model call |
| `JsonOutputParser`, `PydanticOutputParser` | in a chain: rule 6 under "A fixed order of model calls becomes a `Pipeline`" in `graphs.md`. In an agent: "Structured output" in `concept-mapping.md`. | |
| A model class that is not a chat model, such as `OpenAI` from `langchain.llms` | a ChatGenerator, the only kind Haystack 3 has. `chat-models.md` has no row for such a class: add an open question which chat model takes its place. | |
| `@tool` on a function | `@tool` from `haystack.tools`, see "Tools" in `concept-mapping.md` | |
| `Tool(name=..., func=..., description=...)` | a `Tool` with a schema written by hand | A tool with one text input |
| A tool from LangChain's library: `load_tools([...])`, `DuckDuckGoSearchRun`, `WikipediaAPIWrapper` | no code in the project to move | Tools from LangChain's library |
| A search by meaning: a vector store with embeddings, such as `FAISS`, `Chroma`, `OpenAIEmbeddings` | not covered in this version | Not covered |

## Prompts

Old LangChain templates and Haystack templates use braces differently.

| | Old LangChain | Haystack |
|---|---|---|
| A variable | `{question}` | `{{ question }}` |
| A brace that is meant as a brace | `{{` and `}}` | `{` and `}` |

So a template can't be copied as it is. `Answer as JSON like {{"answer": "..."}}. Question: {question}` becomes
`Answer as JSON like {"answer": "..."}. Question: {{ question }}`. Copied unchanged, it fails with
`TemplateSyntaxError`. Change only the braces, and keep every other character. A `ChatPromptBuilder` still changes
spaces and newlines at the ends of a message, see rule 1 under "A fixed order of model calls becomes a `Pipeline`"
in `graphs.md`.

A `ChatPromptTemplate` with a system and a human message becomes a list of `ChatMessage` objects. Leave out
`MessagesPlaceholder("agent_scratchpad")`: an `Agent` keeps its own messages. For
`MessagesPlaceholder("chat_history")`, see "Memory".

## A single model call

```python
# before
chain = LLMChain(llm=llm, prompt=PromptTemplate.from_template("Rewrite as a search query: {question}"))
query = chain.invoke({"question": question})["text"]
```

```python
# after
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

prompt_builder = ChatPromptBuilder(template=[ChatMessage.from_user("Rewrite as a search query: {{ question }}")])
chat_generator = OpenAIChatGenerator(model="gpt-4o-mini")

messages = prompt_builder.run(question=question)["prompt"]
query = chat_generator.run(messages=messages)["replies"][0].text or ""
```

- One model call needs no `Pipeline`: the two components are called one after the other.
- An old `PromptTemplate` is one text, and the model gets it as one user message. Keep it one user message.
- Every variable of a template is required. A missing one fails with "Missing required input variables".
- `.text` is `None` for a reply without text, where `StrOutputParser` and `["text"]` give an empty text. Write
  `or ""`, or a `.strip()` that the old code has fails on it.

## Several chains in a row

Chains that run one after the other become one `Pipeline`: a `SequentialChain`, a `|` over several model calls, or
a function that calls one chain after the other and passes the results on. Build it by the rules under "A fixed
order of model calls becomes a `Pipeline`" in `graphs.md`.

- The plain code between two chains, such as a `.strip()` or the joining of texts, becomes a small component.
- The function that the callers use stays, with its name, its arguments and the keys of its result. It calls
  `pipeline.run(...)`. Pass `include_outputs_from={...}` to read results from the middle of the pipeline.
- The spec gets `type: workflow`. Write down which text each step gets. Two steps often get different ones, for
  example the question of the user and a rewritten question.

## Questions over documents

```python
# before
qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
result = qa.invoke({"query": question})
answer, sources = result["result"], result["source_documents"]
```

```python
# after
from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

store = InMemoryDocumentStore(bm25_algorithm="BM25Okapi")
store.write_documents([Document(content=text, meta={"title": title}) for title, text in POLICIES.items()])

template = """{% message role="user" %}
Answer the question from the context.

{% for document in documents %}{{ document.content }}

{% endfor %}Question: {{ question }}
{% endmessage %}"""

pipeline = Pipeline()
pipeline.add_component("retriever", InMemoryBM25Retriever(document_store=store, top_k=2))
pipeline.add_component("prompt_builder", ChatPromptBuilder(template=template))
pipeline.add_component("llm", OpenAIChatGenerator(model="gpt-4o-mini"))
pipeline.connect("retriever.documents", "prompt_builder.documents")
pipeline.connect("prompt_builder.prompt", "llm.messages")

result = pipeline.run(
    {"retriever": {"query": question}, "prompt_builder": {"question": question}}, include_outputs_from={"retriever"}
)
answer, sources = result["llm"]["replies"][0].text or "", result["retriever"]["documents"]
```

What to write into the spec:

- how the documents are found: by words or by meaning, and how many are kept
- the prompt that the documents and the question go into. `chain_type="stuff"` puts all documents into one prompt:
  `{context}` gets the `page_content` of every document, with an empty line between two. The loop in the template
  above does that. If the code passes no prompt, LangChain uses one of its own: read it in the installed package.
- which text goes into the search and which into the prompt. They can differ, for example when a step before
  rewrites the question.
- what comes back: only the answer, or the documents too
- what happens when no document fits, and when the query is empty. Run the old search on both to see it.

What differs:

- The old result has `result` and `source_documents`. Build a `dict` with the same keys for the callers.
- The documents are Haystack `Document` objects with `content` and `meta`, where LangChain has `page_content` and
  `metadata`.

The spec gets `type: workflow`. The documents it searches are an entry of the type `data-source`.

### A search by words

LangChain's `BM25Retriever` and Haystack's `InMemoryBM25Retriever` don't return the same documents by default.

| | LangChain `BM25Retriever` | Haystack `InMemoryBM25Retriever` |
|---|---|---|
| The algorithm | `BM25Okapi` | `BM25L`, unless the store is made with `bm25_algorithm="BM25Okapi"` |
| A document that shares no word with the query | is returned when better ones are missing: there are always `k` documents | is left out by `BM25L`, so fewer than `top_k` documents come back, or none. `BM25Okapi` returns it. |
| How a text is split into words | at spaces, with capital letters and punctuation kept, unless the code passes `preprocess_func` | always in lowercase and in one Unicode form (NFC), with the pattern in `bm25_tokenization_regex` of the store |
| An empty query | returns `k` documents | fails with `ValueError` |
| Two documents with the same score | the later one comes first | the earlier one comes first |
| A word that is twice in the query | counts twice | counts once |

- Make the store with `bm25_algorithm="BM25Okapi"`, and with a `bm25_tokenization_regex` that fits the old
  `preprocess_func`, if there is one.
- The lowercase and the last three rows can't be changed with a setting. Write what the old search does into the
  spec, and add one open question for each of these differences that a query of the project can hit. The default
  is that the difference is fine. For the order of equal scores there is a second choice to offer: write the
  documents to the store in the opposite order.
- Compare the two searches without a model: run both on the examples of the spec and on the queries of the old
  tests, and name what differs in the report.

## Agents

An `AgentExecutor` becomes an `Agent`. Build it with `concept-mapping.md`.

| Old LangChain | Haystack |
|---|---|
| the system message of the prompt | `system_prompt=...`, with the braces changed as under "Prompts" |
| `max_iterations=6` | `max_agent_steps=6`. Both count model calls. |
| no `max_iterations` | `max_agent_steps=15`, the default of `AgentExecutor`. The default of Haystack is 100. |
| at the limit, the result is a text and no error. An agent that can call several tools in one reply (`create_tool_calling_agent`, `create_openai_tools_agent`) returns "Agent stopped due to max iterations.", the other kinds return "Agent stopped due to iteration limit or time limit." | `result["exit_reason"] == "max_agent_steps"`, see "Limits" in `concept-mapping.md`. Return the same text if the callers show it. |
| `early_stopping_method="generate"`: at the limit, one more model call writes a final answer. Only agents from `initialize_agent` have it. | `BackupAnswerHook` from `haystack.hooks.backup_answer` under `after_run`, in Haystack 3.6 and later. `result["last_message"]` is then that answer, and `exit_reason` stays `"max_agent_steps"`. Look it up, and report it as "built differently": the prompt of that call differs. |
| `return_intermediate_steps=True` and `result["intermediate_steps"]` | `result["messages"]` has every tool call and every tool result |
| `handle_parsing_errors=True` | no setting, see the table below |
| `result["output"]` | `result["last_message"].text or ""` |
| `verbose=True`, which prints every step of a run to the console | no setting. Say under "Inputs and outputs" of the spec what a person sees today, and add an open question whether the new code should print the steps too. The default is no. |

A tool call that goes wrong is not handled as in newer LangChain. For the spec, take this table, not the column
"LangChain" of the table under "Tools" in `concept-mapping.md`. The two Haystack columns there stay right. For the
open question about the switch, the default here is `raise_on_tool_invocation_failure=True`: with an
`AgentExecutor`, a bad argument stops the run too.

| Case | `AgentExecutor` |
|---|---|
| The tool raises while it runs | the run stops with that error |
| The model leaves out an argument, or sends one of the wrong type | the run stops with the `ValidationError` of pydantic, and the tool doesn't run |
| The model sends an argument that the tool doesn't have | the argument is dropped and the tool runs |
| The model names a tool that doesn't exist | the model gets "... is not a valid tool, try one of [...]" and goes on |
| The model sends arguments that are not valid JSON | with `handle_parsing_errors=True`, the model gets an error text and goes on, and the step is named `_Exception` in `intermediate_steps`. Without it, the run stops with `ValueError`. |
| The model replies with no text and no tool call | the run ends with an empty answer |

- This was measured with `create_tool_calling_agent` and tools with `@tool` on LangChain 0.3. A tool made with
  `Tool(...)` differs, see "A tool with one text input". For another kind of agent or an older version, measure
  it, see "Trying the old agent without a model" in `concept-mapping.md`.
- Arguments are converted before the tool runs, as in newer LangChain: `"64.5"` becomes `64.5` for a `float`.
- At the limit, the tools of the last model call still run, in both libraries.
- **An agent that writes its actions as text** (`initialize_agent` with a `ZERO_SHOT_REACT` type, or
  `create_react_agent` from `langchain.agents` with a prompt from the hub): the Haystack `Agent` calls tools through
  the provider's API instead. The part of the old prompt that explains the text format has nothing to do any more.
  Report this as "built differently", and add an open question about what stays of that prompt.

### Function calling: one tool call per reply

You can tell it by `llm.bind(functions=[...])`, `OpenAIFunctionsAgentOutputParser`, `OpenAIFunctionsAgent`,
`create_openai_functions_agent` or `AgentType.OPENAI_FUNCTIONS`. This is the older interface of OpenAI, where a
reply of the model holds at most one call.

- Haystack sends the tools through the newer interface, where one reply can hold several calls. All of them run,
  and together they count as one step. Write "at most one tool call per reply" into the spec as a requirement, and
  add an open question whether a reply may ask for several. The default is yes.
- To keep one call per reply with OpenAI, pass `generation_kwargs={"parallel_tool_calls": False}` to the
  ChatGenerator. Say in the report that only a run on the real model shows whether the model accepts it.
- The scripted model of `concept-mapping.md` needs another reply here, and on LangChain 0.0.x an `AIMessage` has no
  `tool_calls` at all:
  `AIMessage(content="", additional_kwargs={"function_call": {"name": "wikipedia", "arguments": '{"__arg1": "Adele"}'}})`.
  It needs no `bind_tools` method either.

### A tool with one text input

`Tool(name=..., func=..., description=...)` wraps a function that takes one text.

| | Old LangChain | Haystack |
|---|---|---|
| What the model reads | the name and the description as written, and one argument of the type text that is called `__arg1` | what you declare |
| The text comes under another name, or with a second argument next to it | the tool runs with the first value | a failed tool call |
| The model sends no argument | the run stops with `ToolException`, and the tool doesn't run | a failed tool call |

```python
from haystack.tools import Tool


def search(__arg1: str) -> str:
    return lookup(__arg1)


search_tool = Tool(
    name="wikipedia",
    description="Look up a song on Wikipedia.",
    parameters={"type": "object", "properties": {"__arg1": {"type": "string"}}, "required": ["__arg1"]},
    function=search,
)
```

- `@tool` can't keep the name `__arg1`: it rejects an argument that starts with an underscore. A `Tool` with a
  schema written by hand keeps it, as above.
- Add an open question: should the model read exactly what it reads today, or an argument with a real name such as
  `query`, for which `@tool` is enough? The default is exactly as today.
- Copy the description character by character. A line break with `\` inside the text leaves a run of spaces in it.
- A failed tool call goes back to the model or stops the run, by the one switch under "Tools" in
  `concept-mapping.md`.
- If `func` is a chain, such as `func=qa.run`, there is no function to move. The chain becomes a `Pipeline`, and
  the function of the tool runs that pipeline and returns the same text.

## Memory

- **In old LangChain,** `ConversationBufferMemory` keeps the questions and the final answers, and the executor puts
  them into the prompt at `MessagesPlaceholder("chat_history")`. It does not keep tool calls or tool results.
- **In Haystack,** nothing is kept. The caller keeps a list of messages and passes it in with every run.

```python
from haystack.dataclasses import ChatMessage

# The text that the old agent returns at its limit. It depends on the kind of agent, see the table under "Agents".
LIMIT_TEXT = "Agent stopped due to max iterations."
history: list[ChatMessage] = []


def ask(question: str) -> str:
    result = agent.run(messages=[*history, ChatMessage.from_user(question)])
    if result["exit_reason"] == "max_agent_steps":
        answer = LIMIT_TEXT
    else:
        answer = result["last_message"].text or ""
    history.extend([ChatMessage.from_user(question), ChatMessage.from_assistant(answer)])
    return answer
```

- This keeps what the old memory kept: the questions and the final answers. Don't store `result["messages"]` as the
  history. It also has the system message, which the agent adds again on every run, and the tool calls.
- The old memory also keeps the limit text as an answer, and the model reads it as its own answer with the next
  question. The function above does the same. This looks unintended, so add an open question whether it should
  stay.
- A question that ends with an error is not kept, in the old memory and in the function above.
- `ConversationBufferWindowMemory(k=...)` becomes a slice of the list: the last `2 * k` messages.
- `ConversationSummaryMemory` becomes a `CompactionHook` with a `SummarizationCompactor` from
  `haystack.hooks.compaction`. Look it up, and report it as "built differently".
- The old memory lives in the process and is gone when the process ends. The list above does the same. If the old
  code stores the history somewhere else, for example with a `chat_memory=...` that writes to a database, add an
  open question where it should live.

## Trying an old chain without a model

Use the `ScriptedModel` from "Trying the old agent without a model" in `concept-mapping.md`. A chain is mostly
built when its module is imported, so put the scripted model in the place of the real one:

| Old chain | Where its model sits |
|---|---|
| `LLMChain` | `chain.llm` |
| `RetrievalQA.from_chain_type(..., chain_type="stuff")` | `chain.combine_documents_chain.llm_chain.llm` |
| `prompt \| llm \| parser` | it can't be changed. Build the chain again: `module.prompt \| scripted \| StrOutputParser()`, and put it in the place of the old one. |

`model.seen` then has the messages of every model call. Compare them in step 5 with the messages that the new code
sends.

## Tools from LangChain's library

`load_tools(["wikipedia"])`, `DuckDuckGoSearchRun()` and others are tools that LangChain brings along. The project
has no code for them, so there is nothing to move, and the new code should not import LangChain.

Add an open question with these choices:

- a Haystack integration that does the same, if you find one in the docs
- a small function in the project that calls the same service or library directly. This is the default.

Read the code of the tool in the installed LangChain package. Write into the spec what the tool does, as
requirements: what it searches, how many results it takes, how long its answer can be, and what it returns when it
finds nothing. Its values, such as a number of results, become technical decisions. For the build, note what the
model reads about the tool: its name, its description and its arguments. They stay out of the spec.

## Not covered

When the old code uses one of these, don't build a replacement of your own. List it in the report under "Not built":

- a search by meaning: a vector store with embeddings, such as `FAISS` or `Chroma` with `OpenAIEmbeddings`, also
  when the code fills it at the start. A store that already holds data would have to be indexed again with
  Haystack. A chain or a tool that searches such a store is not built either. Write into the spec how the old code
  searches.
- `MapReduceDocumentsChain`, `RefineDocumentsChain` and other chains that split work over documents
- callbacks. One case has a part that can be built: where the old code reads the tokens of a run from
  `get_openai_callback()`, take them from `result["token_usage"]` of the `Agent`, which has `prompt_tokens`,
  `completion_tokens` and `total_tokens`. The cost in dollars has no match, because Haystack has no price list.
  Add an open question what a caller that reads the cost should get. The default is nothing.
