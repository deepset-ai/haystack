# Pull Requests That Maintainers Close

This file lists the kinds of pull requests that Haystack maintainers close without merging. Each rule comes from
PRs and issues closed by maintainers; the numbers in parentheses point to them so you can read the full reasoning.

If a planned change matches any rule below, do not open the PR. Tell the user which rule applies and why. If the
user still believes the change is needed, the next step is an issue that describes the real-world case, not a PR.

## Checks before opening a PR

Answer every question. If any answer is "no", stop.

1. **Is there a real-world report?** There is a linked issue in which a user describes hitting the problem in an
   actual pipeline or application, or a maintainer has confirmed the issue should be fixed. An issue you or the
   user wrote from reading the code, fuzzing, or comparing implementations does not count.
2. **Is the input realistic?** The reproduction uses values that a Haystack component, a supported provider's live
   API, or a documented configuration actually produces. See "Unrealistic inputs" below.
3. **Is the current behavior unintended?** No docstring, documentation page, test, release note, or earlier
   maintainer comment describes the current behavior as intended. See "How to check whether behavior is intended".
4. **Does it keep existing user code working?** The change does not alter a default value, a return value, an
   output, an auto-generated ID, or a raised exception type for existing users, unless a maintainer asked for it.
5. **Is the issue open for contributions?** The issue is not marked as handled internally, and no other open PR
   already targets it.

## Unrealistic inputs

Do not open a PR whose only motivation is an input that no Haystack component, supported provider, or real user
produces. Maintainers close these with "this hasn't happened in practice", "no concrete use case", or "only shows up
with hand-made input".

Inputs in this category include:

- `NaN`, `inf`, `-inf`, or out-of-range numbers (for example `1e400`, `expit(-1000)`) in scores, weights, or
  similarity values (#13678, #13679)
- Values of the wrong type that type hints already exclude: `True`/`False` for an `int` parameter, negative values
  for counts, `int` or NumPy values where `list[float]` is declared (#12941, #13074, #13362, #13966)
- Metadata of a different type than the field normally holds, such as a list or `int` in `mime_type` or `file_path`,
  or a string in a numeric field (#12793, #13931, #13961)
- Names or identifiers that providers do not accept, such as tool names starting with `[` (#12591)
- LLM responses that contradict what the prompt requests, such as a score other than 0 or 1 when the prompt asks for
  0 or 1 (#13977, #13978)
- Streaming chunk shapes that no live provider endpoint has been observed sending (#12610, #12615)
- Data saved by old Haystack versions in formats that are no longer produced, such as legacy breakpoint snapshots
  (#13488)
- Typing constructs that no Haystack component or state schema uses, such as `Literal` with `Enum` members (#12611,
  #13841, #13842)
- Using components in roles they are not designed for, such as Joiners wrapped in `ComponentTool` (#12949, #12950)

If a component does produce one of these inputs, fix the component that produces it, not the components that
receive it (#13679).

## Comparisons with other implementations

Do not open a PR whose motivation is that Haystack behaves differently from another document store, provider,
or framework. Other implementations are not the contract. For example, `InMemoryDocumentStore` does not need to
match `QdrantDocumentStore` (#13931, #13945, #13961, #13966).

## Generic fixes across many components

Do not open PRs that apply the same defensive fix to many components for a problem no user reported. Maintainers
have stopped accepting these:

- `from_dict()` mutating the dictionary passed to it: callers should copy the dictionary themselves (#13606)
- Supporting subclasses of `ChatMessage` content parts: subclassing them is not supported (#13605)

## How to check whether behavior is intended

Before treating behavior as a bug, search for evidence that it is intended:

- The docstring of the class or method and the matching page under `docs-website/docs/`
- Tests that assert the current behavior, including the shared document store tests in
  `haystack/testing/document_store.py`
- `git log -S "<code snippet>"` and the PR that introduced the code, including its review comments
- Earlier closed issues and PRs about the same component (`gh search issues --repo deepset-ai/haystack "<component>"`)

If any of these shows the behavior is deliberate, do not open a PR to change it.

## Settled decisions

Do not open PRs that change the following. Each item is a deliberate maintainer decision.

### Document stores and documents

- Embeddings are `list[float]`. `InMemoryDocumentStore` does not accept `int` or NumPy vectors (#13362, #13368,
  #13966, #13969).
- `InMemoryDocumentStore` range filters raise `FilterError` when a document value cannot be compared with the filter
  value. Mixed types in one metadata field are a data problem that should surface (#13931, #13948, #13962).
- `== None` in a filter matches documents where the key is missing. This is tested by
  `test_comparison_equal_with_none` (#13921, #13941).
- `InMemoryDocumentStore` is meant for prototyping. Do not add guarantees it does not document, such as a specific
  order of `get_metadata_field_unique_values` (#13578).
- A document's `id` identifies its content. Two documents with the same `id` are treated as the same document by
  embedders and joiners (#12566, #12567, #12774).
- `Document(content="")` and `Document(content=None)` produce the same auto-generated `id`. Changing this would change
  the IDs of existing documents (#13234).
- `Document.__eq__` compares values exactly, without float tolerance (#11828).
- In `embedding_retrieval`, `return_embedding` must be passed as `None` to use the value set at initialization (#12803,
  #12805, #12842).

### Preprocessors and converters

- `DocumentSplitter` and `RecursiveDocumentSplitter` contain no language-specific logic. Chinese text should use
  `ChineseDocumentSplitter` (#13860, #13960).
- Split before cleaning. `DocumentPreprocessor` keeps its current order, and split metadata does not need to match
  cleaned text (#13480, #13481).
- `DocumentCleaner(remove_repeated_substrings=True)` removes every occurrence of text repeated across pages (#13107).
- `DocumentCleaner` and `CSVDocumentCleaner` keep existing embeddings unchanged (#12731, #12732, #12733).
- `MultiFileConverter` keeps Markdown structure for `.md` files instead of using `MarkdownToDocument` (#13269).
- `CSVDocumentCleaner` follows pandas conventions for empty rows and blank lines (#12760).

### Generators, chat messages, and tools

- `OpenAIChatGenerator` targets OpenAI models. Do not add workarounds for other providers' OpenAI-compatible endpoints;
  those providers have dedicated chat generators, such as `GoogleGenAIChatGenerator` for Gemini (#13212, #13848).
- Tools are passed through the `tools` parameter as `Tool` or `Toolset` objects, not through `generation_kwargs`
  (#12832, #12833, #12838, #12889).
- `ChatRole` gets no new roles. The OpenAI `developer` role maps to `system` (#12604).
- `State.data` returns the internal dictionary by reference (#12668).
- To read state values in a tool with `**kwargs`, use the `@tool` decorator with `inputs_from_state` (#13411).

### Routers, joiners, and rankers

- Routes in `ConditionalRouter` that share an `output_name` must declare the same `output_type`. Different types are
  a configuration error (#13709).
- The coercion of string outputs when `output_type` is `str | None` in `ConditionalRouter` and `OutputAdapter` stays
  until users report real-world cases in #12617 (#12620, #12623, #12626).
- `BranchJoiner` is for branches where only one fires per run (#13284).
- `LLMRanker` fallback paths return all input documents and ignore `top_k` (#13045).

### Pipelines and serialization

- `max_runs_per_component` has no upper bound when deserializing. Pipeline definitions are treated as code (see
  `SECURITY.md`) (#12453).
- `Pipeline.connect()` lets `bool` outputs connect to `int` inputs (#13650, #13651).
- The async lifecycle fallbacks for components without async methods stay as they are, because components can create
  async clients in `warm_up()` (#12862, #12868).
- Components stay self-contained. Do not extract shared base classes or mixins across components (#12335).

### Documentation

- Do not add translations of the README or documentation (#12670).
- Do not add provider-specific setup guides or examples to core component pages. Add them to the integration page in
  `deepset-ai/haystack-integrations` instead (#12613, #12814).
- Do not expand documentation that already describes the behavior or default (#12652, #12657, #12830).

## When a change is intended but needs care

Maintainers handle some valid bugs themselves because the fix needs design work or would break users. Do not open a
PR when the issue says it is handled internally, or when the fix touches `Agent` internals or a breaking dependency
migration, unless a maintainer asked for a contribution (#12596, #12647, #12778, #13829).
