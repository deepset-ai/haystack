# Old LangChain: chains, `AgentExecutor` and memory

Use this when the code is on LangChain 0.x, or imports from `langchain_classic`. Checked against Haystack 3.6 and
LangChain 0.3.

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
| `JsonOutputParser`, `PydanticOutputParser` | "Structured output" in `concept-mapping.md` | |
| `Tool(name=..., func=..., description=...)`, `@tool` | `@tool` from `haystack.tools`, see "Tools" in `concept-mapping.md` | |
| A tool from LangChain's library: `load_tools([...])`, `DuckDuckGoSearchRun`, `WikipediaAPIWrapper` | no code in the project to move | Tools from LangChain's library |
| A vector store with embeddings: `FAISS`, `Chroma`, `OpenAIEmbeddings` | no direct match in this version | Not covered |

## Prompts

Old LangChain templates and Haystack templates use braces differently.

| | Old LangChain | Haystack |
|---|---|---|
| A variable | `{question}` | `{{ question }}` |
| A brace that is meant as a brace | `{{` and `}}` | `{` and `}` |

So a template can't be copied as it is. `Answer as JSON like {{"answer": "..."}}. Question: {question}` becomes
`Answer as JSON like {"answer": "..."}. Question: {{ question }}`. Copied unchanged, it fails with
`TemplateSyntaxError`. Change only the braces, and keep every other character.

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
- the prompt that the documents and the question go into. `chain_type="stuff"` puts all documents into one prompt.
  If the code passes no prompt, LangChain uses one of its own: read it in the installed package.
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
| How a text is split into words | at spaces, with capital letters and punctuation kept, unless the code passes `preprocess_func` | always in lowercase, with the pattern in `bm25_tokenization_regex` of the store |
| An empty query | returns `k` documents | fails with `ValueError` |
| Two documents with the same score | the later one comes first | the earlier one comes first |
| A word that is twice in the query | counts twice | counts once |

- Make the store with `bm25_algorithm="BM25Okapi"`, and with a `bm25_tokenization_regex` that fits the old
  `preprocess_func`, if there is one.
- The lowercase and the last three rows can't be changed with a setting. Write what the old search does into the
  spec, and add an open question whether the differences are fine. The default is yes.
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
| `verbose=True` | nothing. Leave it out. |

A tool call that goes wrong is not handled as in newer LangChain. For the spec, take this table, not the column
"LangChain" of the table under "Tools" in `concept-mapping.md`. The two Haystack columns there stay right.

| Case | `AgentExecutor` |
|---|---|
| The tool raises while it runs | the run stops with that error |
| The model leaves out an argument, or sends one of the wrong type | the run stops with the `ValidationError` of pydantic, and the tool doesn't run |
| The model sends an argument that the tool doesn't have | the argument is dropped and the tool runs |
| The model names a tool that doesn't exist | the model gets "... is not a valid tool, try one of [...]" and goes on |
| The model sends arguments that are not valid JSON | with `handle_parsing_errors=True`, the model gets an error text and goes on, and the step is named `_Exception` in `intermediate_steps`. Without it, the run stops with `ValueError`. |
| The model replies with no text and no tool call | the run ends with an empty answer |

- This was measured with `create_tool_calling_agent` on LangChain 0.3. For another kind of agent or an older
  version, measure it, see "Trying the old agent without a model" in `concept-mapping.md`.
- Arguments are converted before the tool runs, as in newer LangChain: `"64.5"` becomes `64.5` for a `float`.
- At the limit, the tools of the last model call still run, in both libraries.
- **An agent that writes its actions as text** (`initialize_agent` with a `ZERO_SHOT_REACT` type, or
  `create_react_agent` from `langchain.agents` with a prompt from the hub): the Haystack `Agent` calls tools through
  the provider's API instead. The part of the old prompt that explains the text format has nothing to do any more.
  Report this as "built differently", and add an open question about what stays of that prompt.

## Memory

- **In old LangChain,** `ConversationBufferMemory` keeps the questions and the final answers, and the executor puts
  them into the prompt at `MessagesPlaceholder("chat_history")`. It does not keep tool calls or tool results.
- **In Haystack,** nothing is kept. The caller keeps a list of messages and passes it in with every run.

```python
from haystack.dataclasses import ChatMessage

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
- a small function of your own with `@tool` that calls the same service or library directly

Write into the spec what the tool does and what the model reads about it: its name and its description, which you
find in the installed LangChain package.

## Not covered

When the old code uses one of these, don't build a replacement of your own. List it in the report under "Not built":

- a vector store that already holds data, such as a saved `FAISS` index or a `Chroma` folder. The documents would have
  to be indexed again with Haystack.
- `MapReduceDocumentsChain`, `RefineDocumentsChain` and other chains that split work over documents
- callbacks, such as `get_openai_callback()`. The token counts of an `Agent` are in `result["token_usage"]`.
