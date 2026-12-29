# Pull Requests That Maintainers Close

Maintainers close PRs of the kinds below without merging. Numbers point to closed PRs and issues with the full
reasoning. If a planned change matches any rule, do not open the PR: tell the user which rule applies. If they still
think it is needed, the next step is an issue describing the real-world case, not a PR.

## Checks before opening a PR

Stop if any answer is "no".

1. **Real-world report?** A linked issue shows a user hitting the problem in an actual pipeline, or a maintainer
   confirmed it should be fixed. Issues written from reading code, fuzzing, or comparing implementations do not count.
2. **Realistic input?** The reproduction uses values that a Haystack component, a supported provider's live API, or a
   documented configuration produces (see "Unrealistic inputs").
3. **Unintended behavior?** No docstring, docs page, test, release note, or maintainer comment describes the current
   behavior as intended. Check docstrings, `docs-website/docs/`, tests (including
   `haystack/testing/document_store.py`), `git log -S "<code>"`, and earlier issues about the component.
4. **Existing user code keeps working?** No change to a default, return value, output, auto-generated ID, or raised
   exception type, unless a maintainer asked for it. A maintainer issue listing "possible directions" or asking for
   opinions is not a request; wait until a maintainer confirms the design (#12274).
5. **Open for contributions?** The issue is not marked as handled internally, does not touch `Agent` internals or a
   breaking dependency migration, and has no other open PR (#12596, #12647, #12778, #13829).

## Unrealistic inputs

Do not open a PR whose only motivation is input that no component, supported provider, or real user produces. If a
component does produce it, fix that component, not the ones receiving it (#13679). Examples:

- `NaN`, `inf`, or out-of-range numbers in scores, weights, similarities, or metadata (#13678, #13679, #13697,
  #13935, #13936)
- Types the hints already exclude: `bool` for `int`, negative counts, `int` or NumPy where `list[float]` is declared
  (#12941, #13074, #13362, #13966)
- Metadata of another type than the field holds, such as a list in `mime_type` or a string in a numeric field
  (#12793, #13931, #13961), or fields mixing booleans and numbers (#14033, #14324, #14345)
- Dictionaries as metadata values to group by, such as equal ones with a different key order (#14173, #14174)
- MIME types with capitals or parameters, which no component passes to the routers (#13854, #13856, #14453, #14456)
- Malformed source files, such as CSVs with duplicate headers or broken quoting (#13853, #13855, #14038, #14039)
- Invalid arguments, such as an empty `weights` list or the device string `cuda:0:1` (#11451, #11452, #11519, #14223,
  #14342)
- Identifiers providers reject, such as tool names starting with `[` (#12591)
- LLM output that contradicts the prompt, such as a score other than 0 or 1 when 0 or 1 is requested (#13977, #13978)
- Streaming chunk shapes no live endpoint has been observed sending (#12610, #12615)
- Formats only old Haystack versions wrote, such as legacy breakpoint snapshots (#13488)
- Typing constructs no component uses, such as `Literal` of `Enum` members (#12611, #13841, #13842)
- Components in roles they are not designed for, such as Joiners wrapped in `ComponentTool` (#12949, #12950)

## Other rejected motivations

- **Matching another implementation.** Other document stores, providers, or frameworks are not the contract, e.g.
  `InMemoryDocumentStore` need not match Qdrant (#13931, #13945, #13961, #13966).
- **The same defensive fix across many components** for an unreported problem: `from_dict()` mutating its input
  (callers copy the dict themselves, #13606) and subclassed `ChatMessage` content parts (unsupported, #13605).
- **Security hardening** of input that `SECURITY.md` makes the application responsible for: file paths read by
  converters and `ByteStream`, URLs fetched by `LinkContentFetcher`, YAML pipeline definitions (#11505, #11671,
  #12452, #12453).
- **New components, public classes, functions, or parameters in core** without a maintainer agreeing to the design in
  the issue. A feature request is not agreement. Do not add a second way to do something already supported (#12275),
  components that duplicate existing ones or serve few users (#11031, #12142, #12511, #12707), or features with no
  shown demand (#11782).

## Settled decisions

Do not open PRs that change these.

**Document stores and documents**
- Embeddings are `list[float]`; `InMemoryDocumentStore` accepts no `int` or NumPy vectors (#13362, #13368, #13966,
  #13969).
- `InMemoryDocumentStore` range filters raise `FilterError` on values that cannot be compared (#13931, #13948, #13962).
  List or dict document values raise `TypeError`, which stays as is (#13618).
- Range filters parse date strings leniently, not only ISO 8601; keeping dates clean is up to the application (#14477,
  #14478).
- Document stores do not warn about or reject empty documents; use `DocumentCleaner` with `min_content_length` to drop
  them (#11541, #11542).
- `== None` matches documents missing the key, as `test_comparison_equal_with_none` asserts (#13921, #13941).
- `InMemoryDocumentStore` is for prototyping; add no guarantees it does not document, such as value order (#13578).
- Same `id` means same document for embedders and joiners (#12566, #12567, #12774).
- `content=""` and `content=None` keep producing the same auto-generated `id` (#13234).
- `Document.__eq__` compares exactly, without float tolerance (#11828).
- `embedding_retrieval(return_embedding=None)` is how to use the init value (#12803, #12805, #12842).

**Preprocessors and converters**
- No language-specific logic in `DocumentSplitter` or `RecursiveDocumentSplitter`; use `ChineseDocumentSplitter`
  (#13860, #13960).
- Split before cleaning; `DocumentPreprocessor` keeps its order (#13480, #13481).
- `remove_repeated_substrings=True` removes every occurrence repeated across pages (#13107).
- `DocumentCleaner` and `CSVDocumentCleaner` keep existing embeddings (#12731, #12732, #12733).
- `MultiFileConverter` keeps Markdown structure for `.md` files (#13269).
- `CSVDocumentCleaner` follows pandas conventions for empty rows and blank lines (#12760).

**Generators, chat messages, and tools**
- `OpenAIChatGenerator` targets OpenAI models; no workarounds for other providers' OpenAI-compatible endpoints, which
  have dedicated chat generators such as `GoogleGenAIChatGenerator` (#13212, #13848).
- Tools go through the `tools` parameter, not `generation_kwargs` (#12832, #12833, #12838, #12889).
- No new `ChatRole` values; OpenAI's `developer` role maps to `system` (#12604).
- `State.data` returns the internal dict by reference (#12668).
- Read state in a `**kwargs` tool with `@tool(inputs_from_state=...)` (#13411).

**Routers, joiners, and rankers**
- `ConditionalRouter` routes sharing an `output_name` must share an `output_type` (#13709).
- String coercion for `output_type=str | None` in `ConditionalRouter` and `OutputAdapter` stays until users report
  real cases in #12617 (#12620, #12623, #12626).
- `BranchJoiner` is for branches where only one fires per run (#13284).
- `LLMRanker` fallback paths return all input documents and ignore `top_k` (#13045).

**Pipelines and serialization**
- No upper bound on `max_runs_per_component` when deserializing; pipeline definitions are code (#12453).
- `Pipeline.connect()` lets `bool` outputs connect to `int` inputs (#13650, #13651).
- Async lifecycle fallbacks for sync-only components stay as they are (#12862, #12868).
- Components stay self-contained; no shared base classes or mixins across them (#12335).

**Documentation**
- No translations of the README or docs (#12670).
- No docs naming, linking, or showing examples for a specific commercial provider, gateway, or service, including
  OpenAI-compatible endpoints (#11440, #11926). Integration-specific guides go to `deepset-ai/haystack-integrations`
  (#12613, #12814).
- Do not expand docs that already describe the behavior or default (#12652, #12657, #12830).
