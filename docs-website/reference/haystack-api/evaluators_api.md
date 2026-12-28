---
title: "Evaluators"
id: evaluators-api
description: "Evaluate your pipelines or individual components."
slug: "/evaluators-api"
---


## answer_exact_match

### AnswerExactMatchEvaluator

An answer exact match evaluator class.

The evaluator that checks if the predicted answers matches any of the ground truth answers exactly.
The result is a number from 0.0 to 1.0, it represents the proportion of predicted answers
that matched one of the ground truth answers.
There can be multiple ground truth answers and multiple predicted answers as input.

Usage example:

```python
from haystack.components.evaluators import AnswerExactMatchEvaluator

evaluator = AnswerExactMatchEvaluator()
result = evaluator.run(
    ground_truth_answers=["Berlin", "Paris"],
    predicted_answers=["Berlin", "Lyon"],
)

print(result["individual_scores"])
# [1, 0]
print(result["score"])
# 0.5
```

#### run

```python
run(
    ground_truth_answers: list[str], predicted_answers: list[str]
) -> dict[str, Any]
```

Run the AnswerExactMatchEvaluator on the given inputs.

The `ground_truth_answers` and `retrieved_answers` must have the same length.

**Parameters:**

- **ground_truth_answers** (<code>list\[str\]</code>) – A list of expected answers.
- **predicted_answers** (<code>list\[str\]</code>) – A list of predicted answers.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with the following outputs:
- `individual_scores` - A list of 0s and 1s, where 1 means that the predicted answer matched one of the
  ground truth.
- `score` - A number from 0.0 to 1.0 that represents the proportion of questions where any predicted
  answer matched one of the ground truth answers.

## answer_f1

### AnswerF1Evaluator

An answer F1 evaluator class.

The evaluator computes the token-level F1 score between each predicted answer and its ground truth answer,
as defined in the SQuAD benchmark. Unlike exact match, it gives partial credit when the two answers share
some but not all of their words.
The result is a number from 0.0 to 1.0: the average F1 score over all answer pairs.

By default, both answers are normalized before comparison: they are lowercased, and punctuation, the English
articles "a", "an", and "the", and extra whitespace are removed.

Usage example:

```python
from haystack.components.evaluators import AnswerF1Evaluator

evaluator = AnswerF1Evaluator()
result = evaluator.run(
    ground_truth_answers=["Eiffel Tower", "Paris"],
    predicted_answers=["the Eiffel Tower in Paris", "Paris."],
)

print(result["individual_scores"])
# [0.6666666666666666, 1.0]
print(result["score"])
# 0.8333333333333333
```

#### __init__

```python
__init__(normalize: bool = True) -> None
```

Creates an AnswerF1Evaluator component.

**Parameters:**

- **normalize** (<code>bool</code>) – If `True`, lowercases both answers and removes punctuation, the articles "a", "an", and "the",
  and extra whitespace before splitting them into tokens.
  If `False`, the answers are only split on whitespace.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serializes the component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – Dictionary with serialized data.

#### run

```python
run(
    ground_truth_answers: list[str], predicted_answers: list[str]
) -> dict[str, Any]
```

Run the AnswerF1Evaluator on the given inputs.

The `ground_truth_answers` and `predicted_answers` must have the same length.

**Parameters:**

- **ground_truth_answers** (<code>list\[str\]</code>) – A list of expected answers.
- **predicted_answers** (<code>list\[str\]</code>) – A list of predicted answers.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with the following outputs:
- `individual_scores` - A list of F1 scores from 0.0 to 1.0, one for each pair of ground truth and
  predicted answer.
- `score` - The average of the individual scores.

## context_relevance

### ContextRelevanceEvaluator

Bases: <code>LLMEvaluator</code>

Evaluator that checks if a provided context is relevant to the question.

An LLM breaks up a context into multiple statements and checks whether each statement
is relevant for answering a question.
The score for each context is either binary score of 1 or 0, where 1 indicates that the context is relevant
to the question and 0 indicates that the context is not relevant.
The evaluator also provides the relevant statements from the context and an average score over all the provided
input questions contexts pairs.

Usage example:

```python
from haystack.components.evaluators import ContextRelevanceEvaluator

questions = ["Who created the Python language?", "Why does Java needs a JVM?", "Is C++ better than Python?"]
contexts = [
    [(
        "Python, created by Guido van Rossum in the late 1980s, is a high-level general-purpose programming "
        "language. Its design philosophy emphasizes code readability, and its language constructs aim to help "
        "programmers write clear, logical code for both small and large-scale software projects."
    )],
    [(
        "Java is a high-level, class-based, object-oriented programming language that is designed to have as few "
        "implementation dependencies as possible. The JVM has two primary functions: to allow Java programs to run"
        "on any device or operating system (known as the 'write once, run anywhere' principle), and to manage and"
        "optimize program memory."
    )],
    [(
        "C++ is a general-purpose programming language created by Bjarne Stroustrup as an extension of the C "
        "programming language."
    )],
]

evaluator = ContextRelevanceEvaluator()
result = evaluator.run(questions=questions, contexts=contexts)
print(result["score"])
# 0.67
print(result["individual_scores"])
# [1,1,0]
print(result["results"])
# [{
#   'relevant_statements': ['Python, created by Guido van Rossum in the late 1980s.'],
#   'score': 1.0,
#   'status': 'evaluated'
#  },
#  {
#   'relevant_statements': ['The JVM has two primary functions: to allow Java programs to run on any device or
#                           operating system (known as the "write once, run anywhere" principle), and to manage and
#                           optimize program memory'],
#   'score': 1.0,
#   'status': 'evaluated'
#  },
#  {
#   'relevant_statements': [],
#   'score': 0.0,
#   'status': 'evaluated'
#  }]
```

#### __init__

```python
__init__(
    examples: list[dict[str, Any]] | None = None,
    progress_bar: bool = True,
    raise_on_failure: bool = True,
    chat_generator: ChatGenerator | None = None,
    *,
    max_workers: int = 1
) -> None
```

Creates an instance of ContextRelevanceEvaluator.

If no LLM is specified using the `chat_generator` parameter, the component will use OpenAI in JSON mode.

**Parameters:**

- **examples** (<code>list\[dict\[str, Any\]\] | None</code>) – Optional few-shot examples conforming to the expected input and output format of ContextRelevanceEvaluator.
  Default examples will be used if none are provided.
  Each example must be a dictionary with keys "inputs" and "outputs".
  "inputs" must be a dictionary with keys "questions" and "contexts".
  "outputs" must be a dictionary with "relevant_statements".
  Expected format:

```python
[{
    "inputs": {
        "questions": "What is the capital of Italy?", "contexts": ["Rome is the capital of Italy."],
    },
    "outputs": {
        "relevant_statements": ["Rome is the capital of Italy."],
    },
}]
```

- **progress_bar** (<code>bool</code>) – Whether to show a progress bar during the evaluation.
  The `HAYSTACK_PROGRESS_BARS` environment variable can override this setting at run time.
- **raise_on_failure** (<code>bool</code>) – If True, the component raises an exception when the chat generator call fails or its response isn't valid
  JSON with the expected keys. If False, it logs a warning and sets the result for that input to `None`.
- **chat_generator** (<code>ChatGenerator | None</code>) – a ChatGenerator instance which represents the LLM.
  In order for the component to work, the LLM should be configured to return a JSON object. For example,
  when using the OpenAIChatGenerator, you should pass `{"response_format": {"type": "json_object"}}` in the
  `generation_kwargs`.
- **max_workers** (<code>int</code>) – Maximum number of concurrent chat generator calls in `run` and `run_async`. Must be at least 1.
  Defaults to 1, which evaluates inputs sequentially.

#### run

```python
run(**inputs: Any) -> dict[str, Any]
```

Run the LLM evaluator.

**Parameters:**

- **questions** – A list of questions.
- **contexts** – A list of lists of contexts. Each list of contexts corresponds to one question.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with the following outputs:
  - `score`: Mean context relevance score over all the provided input questions.
  - `individual_scores`: A list of context relevance scores for each input question.
  - `meta`: Reply metadata in the same order as `results`, with an empty dictionary for each input
    without reply metadata.
  - `results`: A list of dictionaries with `relevant_statements`, `score`, and `status` for each input
    context. `status` is `evaluated` for valid results and `error` for failed evaluations.

#### run_async

```python
run_async(**inputs: Any) -> dict[str, Any]
```

Run the LLM evaluator asynchronously.

**Parameters:**

- **questions** – A list of questions.
- **contexts** – A list of lists of contexts. Each list of contexts corresponds to one question.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with the following outputs:
  - `score`: Mean context relevance score over all the provided input questions.
  - `individual_scores`: A list of context relevance scores for each input question.
  - `meta`: Reply metadata in the same order as `results`, with an empty dictionary for each input
    without reply metadata.
  - `results`: A list of dictionaries with `relevant_statements`, `score`, and `status` for each input
    context. `status` is `evaluated` for valid results and `error` for failed evaluations.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serialize this component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with serialized data.

#### from_dict

```python
from_dict(data: dict[str, Any]) -> ContextRelevanceEvaluator
```

Deserialize this component from a dictionary.

**Parameters:**

- **data** (<code>dict\[str, Any\]</code>) – The dictionary representation of this component.

**Returns:**

- <code>ContextRelevanceEvaluator</code> – The deserialized component instance.

## document_map

### DocumentMAPEvaluator

A Mean Average Precision (MAP) evaluator for documents.

Evaluator that calculates the mean average precision of the retrieved documents, a metric
that measures how high retrieved documents are ranked.
Each question can have multiple ground truth documents and multiple retrieved documents.

`DocumentMAPEvaluator` doesn't normalize its inputs, the `DocumentCleaner` component
should be used to clean and normalize the documents before passing them to this evaluator.

Usage example:

```python
from haystack import Document
from haystack.components.evaluators import DocumentMAPEvaluator

evaluator = DocumentMAPEvaluator()
result = evaluator.run(
    ground_truth_documents=[
        [Document(content="France")],
        [Document(content="9th century"), Document(content="9th")],
    ],
    retrieved_documents=[
        [Document(content="France")],
        [Document(content="9th century"), Document(content="10th century"), Document(content="9th")],
    ],
)

print(result["individual_scores"])
# [1.0, 0.8333333333333333]
print(result["score"])
# 0.9166666666666666
```

#### __init__

```python
__init__(
    document_comparison_field: str = "content", *, top_k: int | None = None
) -> None
```

Create a DocumentMAPEvaluator component.

**Parameters:**

- **document_comparison_field** (<code>str</code>) – The Document field to use for comparison. Possible options:
- `"content"`: uses `doc.content`
- `"id"`: uses `doc.id`
- A `meta.` prefix followed by a key name: uses `doc.meta["<key>"]`
  (e.g. `"meta.file_id"`, `"meta.page_number"`)
  Nested keys are supported (e.g. `"meta.source.url"`).
- **top_k** (<code>int | None</code>) – If set, only the first `top_k` retrieved documents of each question are scored, which gives the
  metric at cutoff k (for example, `top_k=10` gives MAP@10). Average precision is still divided by the
  number of relevant documents, so relevant documents ranked below `top_k` count as missed.
  Must be a positive integer.
  Defaults to `None`, which scores all retrieved documents.

**Raises:**

- <code>ValueError</code> – If `top_k` is not a positive integer or `None`.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serializes the component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – Dictionary with serialized data.

#### run

```python
run(
    ground_truth_documents: list[list[Document]],
    retrieved_documents: list[list[Document]],
) -> dict[str, Any]
```

Run the DocumentMAPEvaluator on the given inputs.

All lists must have the same length.

**Parameters:**

- **ground_truth_documents** (<code>list\[list\[Document\]\]</code>) – A list of expected documents for each question.
- **retrieved_documents** (<code>list\[list\[Document\]\]</code>) – A list of retrieved documents for each question.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with the following outputs:
- `score` - The average of calculated scores.
- `individual_scores` - A list of numbers from 0.0 to 1.0 that represents how high retrieved documents
  are ranked.

## document_mrr

### DocumentMRREvaluator

Evaluator that calculates the mean reciprocal rank of the retrieved documents.

For each question, the reciprocal rank is 1 divided by the rank of the first relevant document
in the retrieved results, or 0 if no relevant document is found. MRR averages these scores
across questions.
Each question can have multiple ground truth documents and multiple retrieved documents.

`DocumentMRREvaluator` doesn't normalize its inputs, the `DocumentCleaner` component
should be used to clean and normalize the documents before passing them to this evaluator.

Usage example:

```python
from haystack import Document
from haystack.components.evaluators import DocumentMRREvaluator

evaluator = DocumentMRREvaluator()
result = evaluator.run(
    ground_truth_documents=[
        [Document(content="France")],
        [Document(content="9th century"), Document(content="9th")],
    ],
    retrieved_documents=[
        [Document(content="France")],
        [Document(content="10th century"), Document(content="9th century"), Document(content="9th")],
    ],
)
print(result["individual_scores"])
# [1.0, 0.5]
print(result["score"])
# 0.75
```

#### __init__

```python
__init__(
    document_comparison_field: str = "content", *, top_k: int | None = None
) -> None
```

Create a DocumentMRREvaluator component.

**Parameters:**

- **document_comparison_field** (<code>str</code>) – The Document field to use for comparison. Possible options:
- `"content"`: uses `doc.content`
- `"id"`: uses `doc.id`
- A `meta.` prefix followed by a key name: uses `doc.meta["<key>"]`
  (e.g. `"meta.file_id"`, `"meta.page_number"`)
  Nested keys are supported (e.g. `"meta.source.url"`).
- **top_k** (<code>int | None</code>) – If set, only the first `top_k` retrieved documents of each question are scored, which gives the
  metric at cutoff k (for example, `top_k=10` gives MRR@10). Must be a positive integer.
  Defaults to `None`, which scores all retrieved documents.

**Raises:**

- <code>ValueError</code> – If `top_k` is not a positive integer or `None`.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serializes the component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – Dictionary with serialized data.

#### run

```python
run(
    ground_truth_documents: list[list[Document]],
    retrieved_documents: list[list[Document]],
) -> dict[str, Any]
```

Run the DocumentMRREvaluator on the given inputs.

`ground_truth_documents` and `retrieved_documents` must have the same length.

**Parameters:**

- **ground_truth_documents** (<code>list\[list\[Document\]\]</code>) – A list of expected documents for each question.
- **retrieved_documents** (<code>list\[list\[Document\]\]</code>) – A list of retrieved documents for each question.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with the following outputs:
- `score` - The average of calculated scores.
- `individual_scores` - A list of numbers from 0.0 to 1.0 that represents how high the first retrieved
  document is ranked.

## document_ndcg

### DocumentNDCGEvaluator

Evaluator that calculates the normalized discounted cumulative gain (NDCG) of retrieved documents.

Each question can have multiple ground truth documents and multiple retrieved documents.
If the ground truth documents have relevance scores, the NDCG calculation uses these scores.
Otherwise, it assumes binary relevance of all ground truth documents.

Usage example:

```python
from haystack import Document
from haystack.components.evaluators import DocumentNDCGEvaluator

evaluator = DocumentNDCGEvaluator()
result = evaluator.run(
    ground_truth_documents=[[Document(content="France", score=1.0), Document(content="Paris", score=0.5)]],
    retrieved_documents=[[Document(content="France"), Document(content="Germany"), Document(content="Paris")]],
)
print(result["individual_scores"])
# [0.8869]
print(result["score"])
# 0.8869
```

#### __init__

```python
__init__(
    document_comparison_field: str = "content", *, top_k: int | None = None
) -> None
```

Create a DocumentNDCGEvaluator component.

**Parameters:**

- **document_comparison_field** (<code>str</code>) – The Document field to use for comparison. Possible options:
- `"content"`: uses `doc.content`
- `"id"`: uses `doc.id`
- A `meta.` prefix followed by a key name: uses `doc.meta["<key>"]`
  (e.g. `"meta.file_id"`, `"meta.page_number"`)
  Nested keys are supported (e.g. `"meta.source.url"`).
  Values may also be lists or dictionaries.
- **top_k** (<code>int | None</code>) – If set, only the first `top_k` retrieved documents of each question are scored, which gives the
  metric at cutoff k (for example, `top_k=10` gives NDCG@10). The ideal DCG is also cut at `top_k`,
  so a perfect ranking of the first `top_k` documents scores 1.0. Must be a positive integer.
  Defaults to `None`, which scores all retrieved documents.

**Raises:**

- <code>ValueError</code> – If `top_k` is not a positive integer or `None`.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serializes the component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – Dictionary with serialized data.

#### run

```python
run(
    ground_truth_documents: list[list[Document]],
    retrieved_documents: list[list[Document]],
) -> dict[str, Any]
```

Run the DocumentNDCGEvaluator on the given inputs.

`ground_truth_documents` and `retrieved_documents` must have the same length.
The list items within `ground_truth_documents` and `retrieved_documents` can differ in length.

**Parameters:**

- **ground_truth_documents** (<code>list\[list\[Document\]\]</code>) – Lists of expected documents, one list per question. Binary relevance is used if documents have no scores.
- **retrieved_documents** (<code>list\[list\[Document\]\]</code>) – Lists of retrieved documents, one list per question.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with the following outputs:
- `score` - The average of calculated scores.
- `individual_scores` - A list of numbers from 0.0 to 1.0 that represents the NDCG for each question.

#### validate_inputs

```python
validate_inputs(
    gt_docs: list[list[Document]], ret_docs: list[list[Document]]
) -> None
```

Validate the input parameters.

**Parameters:**

- **gt_docs** (<code>list\[list\[Document\]\]</code>) – The ground_truth_documents to validate.
- **ret_docs** (<code>list\[list\[Document\]\]</code>) – The retrieved_documents to validate.

**Raises:**

- <code>ValueError</code> – If the ground_truth_documents or the retrieved_documents are an empty list.
  If the length of ground_truth_documents and retrieved_documents differs.
  If any list of documents in ground_truth_documents contains a mix of documents with and without a score.

#### calculate_dcg

```python
calculate_dcg(gt_docs: list[Document], ret_docs: list[Document]) -> float
```

Calculate the discounted cumulative gain (DCG) of the retrieved documents.

If `top_k` is set, only the first `top_k` retrieved documents are used.

**Parameters:**

- **gt_docs** (<code>list\[Document\]</code>) – The ground truth documents.
- **ret_docs** (<code>list\[Document\]</code>) – The retrieved documents.

**Returns:**

- <code>float</code> – The discounted cumulative gain (DCG) of the retrieved
  documents based on the ground truth documents.

#### calculate_idcg

```python
calculate_idcg(gt_docs: list[Document]) -> float
```

Calculate the ideal discounted cumulative gain (IDCG) of the ground truth documents.

If `top_k` is set, only the `top_k` most relevant ground truth documents are used, matching the cutoff
applied to the retrieved documents in `calculate_dcg`.

Ground truth documents whose comparison value is missing (e.g. missing meta key) or empty
are excluded, since they can never be matched in `calculate_dcg` either. Documents that share
a comparison value are collapsed to a single relevant item, mirroring `calculate_dcg`, which
credits each relevant value at most once. Including duplicates or unmatchable documents here
would inflate the IDCG and make it impossible for NDCG to reach 1.0 for a perfect retrieval.

**Parameters:**

- **gt_docs** (<code>list\[Document\]</code>) – The ground truth documents.

**Returns:**

- <code>float</code> – The ideal discounted cumulative gain (IDCG) of the ground truth documents.

## document_recall

### RecallMode

Bases: <code>Enum</code>

Enum for the mode to use for calculating the recall score.

#### from_str

```python
from_str(string: str) -> RecallMode
```

Convert a string to a RecallMode enum.

### DocumentRecallEvaluator

Evaluator that calculates the Recall score for a list of documents.

Returns both a list of scores for each question and the average.
There can be multiple ground truth documents and multiple predicted documents as input.

Usage example:

```python
from haystack import Document
from haystack.components.evaluators import DocumentRecallEvaluator

evaluator = DocumentRecallEvaluator()
result = evaluator.run(
    ground_truth_documents=[
        [Document(content="France")],
        [Document(content="9th century"), Document(content="9th")],
    ],
    retrieved_documents=[
        [Document(content="France")],
        [Document(content="9th century"), Document(content="10th century"), Document(content="9th")],
    ],
)
print(result["individual_scores"])
# [1.0, 1.0]
print(result["score"])
# 1.0
```

#### __init__

```python
__init__(
    mode: str | RecallMode = RecallMode.SINGLE_HIT,
    document_comparison_field: str = "content",
    *,
    top_k: int | None = None
) -> None
```

Create a DocumentRecallEvaluator component.

**Parameters:**

- **mode** (<code>str | RecallMode</code>) – Mode to use for calculating the recall score.
- **document_comparison_field** (<code>str</code>) – The Document field to use for comparison. Possible options:
- `"content"`: uses `doc.content`
- `"id"`: uses `doc.id`
- A `meta.` prefix followed by a key name: uses `doc.meta["<key>"]`
  (e.g. `"meta.file_id"`, `"meta.page_number"`)
  Nested keys are supported (e.g. `"meta.source.url"`).
  Values may also be lists or dictionaries.
- **top_k** (<code>int | None</code>) – If set, only the first `top_k` retrieved documents of each question are scored, which gives the
  metric at cutoff k (for example, `top_k=5` gives Recall@5). Must be a positive integer.
  Defaults to `None`, which scores all retrieved documents.

**Raises:**

- <code>ValueError</code> – If `top_k` is not a positive integer or `None`.

#### run

```python
run(
    ground_truth_documents: list[list[Document]],
    retrieved_documents: list[list[Document]],
) -> dict[str, Any]
```

Run the DocumentRecallEvaluator on the given inputs.

`ground_truth_documents` and `retrieved_documents` must have the same length.

**Parameters:**

- **ground_truth_documents** (<code>list\[list\[Document\]\]</code>) – A list of expected documents for each question.
- **retrieved_documents** (<code>list\[list\[Document\]\]</code>) – A list of retrieved documents for each question.
  A dictionary with the following outputs:
  - `score` - The average of calculated scores.
  - `individual_scores` - A list of numbers from 0.0 to 1.0 that represents the proportion of matching
    documents retrieved. If the mode is `single_hit`, the individual scores are 0 or 1.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serializes the component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – Dictionary with serialized data.

## faithfulness

### FaithfulnessEvaluator

Bases: <code>LLMEvaluator</code>

Evaluator that checks if a generated answer can be inferred from the provided contexts.

An LLM separates the answer into multiple statements and checks whether the statement can be inferred from the
context or not. The final score for the full answer is a number from 0.0 to 1.0. It represents the proportion of
statements that can be inferred from the provided contexts.

Usage example:

```python
from haystack.components.evaluators import FaithfulnessEvaluator

questions = ["Who created the Python language?"]
contexts = [
    [(
        "Python, created by Guido van Rossum in the late 1980s, is a high-level general-purpose programming "
        "language. Its design philosophy emphasizes code readability, and its language constructs aim to help "
        "programmers write clear, logical code for both small and large-scale software projects."
    )],
]
predicted_answers = [
    "Python is a high-level general-purpose programming language that was created by George Lucas."
]
evaluator = FaithfulnessEvaluator()
result = evaluator.run(questions=questions, contexts=contexts, predicted_answers=predicted_answers)

print(result["individual_scores"])
# [0.5]
print(result["score"])
# 0.5
print(result["results"])
# [{'statements': ['Python is a high-level general-purpose programming language.',
# 'Python was created by George Lucas.'], 'statement_scores': [1, 0], 'score': 0.5,
# 'status': 'evaluated'}]
```

#### __init__

```python
__init__(
    examples: list[dict[str, Any]] | None = None,
    progress_bar: bool = True,
    raise_on_failure: bool = True,
    chat_generator: ChatGenerator | None = None,
    *,
    max_workers: int = 1
) -> None
```

Creates an instance of FaithfulnessEvaluator.

If no LLM is specified using the `chat_generator` parameter, the component will use OpenAI in JSON mode.

**Parameters:**

- **examples** (<code>list\[dict\[str, Any\]\] | None</code>) – Optional few-shot examples conforming to the expected input and output format of FaithfulnessEvaluator.
  Default examples will be used if none are provided.
  Each example must be a dictionary with keys "inputs" and "outputs".
  "inputs" must be a dictionary with keys "questions", "contexts", and "predicted_answers".
  "outputs" must be a dictionary with "statements" and "statement_scores".
  Expected format:

```python
[{
    "inputs": {
        "questions": "What is the capital of Italy?", "contexts": ["Rome is the capital of Italy."],
        "predicted_answers": "Rome is the capital of Italy with more than 4 million inhabitants.",
    },
    "outputs": {
        "statements": ["Rome is the capital of Italy.", "Rome has more than 4 million inhabitants."],
        "statement_scores": [1, 0],
    },
}]
```

- **progress_bar** (<code>bool</code>) – Whether to show a progress bar during the evaluation.
  The `HAYSTACK_PROGRESS_BARS` environment variable can override this setting at run time.
- **raise_on_failure** (<code>bool</code>) – If True, the component raises an exception when the chat generator call fails or its response isn't valid
  JSON with the expected keys, `statements` or `statement_scores` is not a list, or the numbers of
  statements and statement scores differ. If False, it logs a warning, marks the result for that input as
  `error` with a NaN score, and excludes it from the mean.
- **chat_generator** (<code>ChatGenerator | None</code>) – a ChatGenerator instance which represents the LLM.
  In order for the component to work, the LLM should be configured to return a JSON object. For example,
  when using the OpenAIChatGenerator, you should pass `{"response_format": {"type": "json_object"}}` in the
  `generation_kwargs`.
- **max_workers** (<code>int</code>) – Maximum number of concurrent chat generator calls in `run` and `run_async`. Must be at least 1.
  Defaults to 1, which evaluates inputs sequentially.

#### run

```python
run(**inputs: Any) -> dict[str, Any]
```

Run the LLM evaluator.

**Parameters:**

- **questions** – A list of questions.
- **contexts** – A nested list of contexts that correspond to the questions.
- **predicted_answers** – A list of predicted answers.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with the following outputs:
  - `score`: Mean faithfulness score over all the provided input answers.
  - `individual_scores`: A list of faithfulness scores for each input answer.
  - `meta`: Reply metadata in the same order as `results`, with an empty dictionary for each input
    without reply metadata.
  - `results`: A list of dictionaries with `statements`, `statement_scores`, `score`, and `status` for
    each input answer. `status` is `evaluated` for valid results and `error` for failed evaluations.

**Raises:**

- <code>ValueError</code> – If the received inputs are missing, are not lists, have different lengths, or are empty lists.
  If `raise_on_failure` is True, also if the chat generator call fails, its reply isn't valid JSON with the
  expected keys, `statements` or `statement_scores` is not a list, or the numbers of statements and
  statement scores differ.

#### run_async

```python
run_async(**inputs: Any) -> dict[str, Any]
```

Run the LLM evaluator asynchronously.

**Parameters:**

- **questions** – A list of questions.
- **contexts** – A nested list of contexts that correspond to the questions.
- **predicted_answers** – A list of predicted answers.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with the following outputs:
  - `score`: Mean faithfulness score over all the provided input answers.
  - `individual_scores`: A list of faithfulness scores for each input answer.
  - `meta`: Reply metadata in the same order as `results`, with an empty dictionary for each input
    without reply metadata.
  - `results`: A list of dictionaries with `statements`, `statement_scores`, `score`, and `status` for
    each input answer. `status` is `evaluated` for valid results and `error` for failed evaluations.

**Raises:**

- <code>ValueError</code> – If the received inputs are missing, are not lists, have different lengths, or are empty lists.
  If `raise_on_failure` is True, also if the chat generator call fails, its reply isn't valid JSON with the
  expected keys, `statements` or `statement_scores` is not a list, or the numbers of statements and
  statement scores differ.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serialize this component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with serialized data.

#### from_dict

```python
from_dict(data: dict[str, Any]) -> FaithfulnessEvaluator
```

Deserialize this component from a dictionary.

**Parameters:**

- **data** (<code>dict\[str, Any\]</code>) – The dictionary representation of this component.

**Returns:**

- <code>FaithfulnessEvaluator</code> – The deserialized component instance.

## llm_evaluator

### LLMEvaluator

Uses an LLM to evaluate inputs based on a prompt containing instructions and examples.

The default API requires an OpenAI API key to be provided as an environment variable "OPENAI_API_KEY".
The inputs are lists that are user-defined depending on the desired metric.
The output is a dictionary with a key `results` containing a list of evaluation results.
Each result is a dictionary with user-defined keys and values of either 0 for FALSE or 1 for TRUE respectively.

Usage example:

```python
from haystack.components.evaluators import LLMEvaluator
evaluator = LLMEvaluator(
    instructions="Is this answer problematic for children?",
    inputs=[("predicted_answers", list[str])],
    outputs=["score"],
    examples=[
        {"inputs": {"predicted_answers": "Damn, this is straight outta hell!!!"}, "outputs": {"score": 1}},
        {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}},
    ],
)
predicted_answers = [
    "Football is the most popular sport with around 4 billion followers worldwide",
    "Python language was created by Guido van Rossum.",
]
results = evaluator.run(predicted_answers=predicted_answers)
print(results)
# {'results': [{'score': 0}, {'score': 0}]}
```

#### __init__

```python
__init__(
    instructions: str,
    inputs: list[tuple[str, type[list]]],
    outputs: list[str],
    examples: list[dict[str, Any]],
    progress_bar: bool = True,
    *,
    raise_on_failure: bool = True,
    chat_generator: ChatGenerator | None = None,
    max_workers: int = 1
) -> None
```

Creates an instance of LLMEvaluator.

If no LLM is specified using the `chat_generator` parameter, the component will use OpenAI in JSON mode.

**Parameters:**

- **instructions** (<code>str</code>) – The prompt instructions to use for evaluation.
  Should be a question about the inputs that can be answered with yes or no.
- **inputs** (<code>list\[tuple\[str, type\[list\]\]\]</code>) – The inputs that the component expects as incoming connections and that it evaluates.
  Each input is a tuple of an input name and input type. Input types must be lists.
- **outputs** (<code>list\[str\]</code>) – Output names of the evaluation results. They correspond to keys in the output dictionary.
- **examples** (<code>list\[dict\[str, Any\]\]</code>) – Few-shot examples conforming to the expected input and output format as defined in the `inputs` and
  `outputs` parameters.
  Each example is a dictionary with keys "inputs" and "outputs"
  They contain the input and output as dictionaries respectively.
- **raise_on_failure** (<code>bool</code>) – If True, the component raises an exception when the chat generator call fails or its response isn't valid
  JSON with the expected keys. If False, it logs a warning and sets the result for that input to `None`.
- **progress_bar** (<code>bool</code>) – Whether to show a progress bar during the evaluation.
  The `HAYSTACK_PROGRESS_BARS` environment variable can override this setting at run time.
- **chat_generator** (<code>ChatGenerator | None</code>) – a ChatGenerator instance which represents the LLM.
  In order for the component to work, the LLM should be configured to return a JSON object. For example,
  when using the OpenAIChatGenerator, you should pass `{"response_format": {"type": "json_object"}}` in the
  `generation_kwargs`.
- **max_workers** (<code>int</code>) – Maximum number of concurrent chat generator calls in `run` and `run_async`. Must be at least 1.
  Defaults to 1, which evaluates inputs sequentially.

#### warm_up

```python
warm_up() -> None
```

Warm up the underlying chat generator.

#### warm_up_async

```python
warm_up_async() -> None
```

Warm up the underlying chat generator on the serving event loop.

#### close

```python
close() -> None
```

Release the underlying chat generator's resources.

#### close_async

```python
close_async() -> None
```

Release the underlying chat generator's async resources.

#### validate_init_parameters

```python
validate_init_parameters(
    inputs: list[tuple[str, type[list]]],
    outputs: list[str],
    examples: list[dict[str, Any]],
) -> None
```

Validate the init parameters.

**Parameters:**

- **inputs** (<code>list\[tuple\[str, type\[list\]\]\]</code>) – The inputs to validate.
- **outputs** (<code>list\[str\]</code>) – The outputs to validate.
- **examples** (<code>list\[dict\[str, Any\]\]</code>) – The examples to validate.

**Raises:**

- <code>ValueError</code> – If the inputs are not a list of tuples with a string and a type of list.
  If the outputs are not a list of strings.
  If the examples are not a list of dictionaries.
  If any example does not have keys "inputs" and "outputs" with values that are dictionaries with string keys.

#### run

```python
run(**inputs: Any) -> dict[str, Any]
```

Run the LLM evaluator.

**Parameters:**

- **inputs** (<code>Any</code>) – The input values to evaluate. The keys are the input names and the values are lists of input values.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with a `results` entry that contains a list of results.
  Each result is a dictionary containing the keys as defined in the `outputs` parameter of the LLMEvaluator
  and the evaluation results as the values. If an exception occurs for a particular input value, the result
  will be `None` for that entry.
  `meta` is a list in the same order as `results`. Each entry contains
  the chat generator's reply metadata, or an empty dictionary if the call failed or the reply had no
  metadata.

**Raises:**

- <code>ValueError</code> – If the received inputs are missing, are not lists, have different lengths, or are empty lists.
  If `raise_on_failure` is set to True, also if the output is not a valid JSON or doesn't contain the
  expected keys.

#### run_async

```python
run_async(**inputs: Any) -> dict[str, Any]
```

Run the LLM evaluator asynchronously.

Up to `max_workers` chat generator calls run concurrently, and results keep the input order.

**Parameters:**

- **inputs** (<code>Any</code>) – The input values to evaluate. The keys are the input names and the values are lists of input values.

**Returns:**

- <code>dict\[str, Any\]</code> – A dictionary with a `results` entry that contains a list of results.
  Each result is a dictionary containing the keys as defined in the `outputs` parameter of the LLMEvaluator
  and the evaluation results as the values. If an exception occurs for a particular input value, the result
  will be `None` for that entry.
  `meta` is a list in the same order as `results`. Each entry contains
  the chat generator's reply metadata, or an empty dictionary if the call failed or the reply had no
  metadata.

**Raises:**

- <code>ValueError</code> – If the received inputs are missing, are not lists, have different lengths, or are empty lists.
  If `raise_on_failure` is set to True, also if the output is not a valid JSON or doesn't contain the
  expected keys.

#### prepare_template

```python
prepare_template() -> str
```

Prepare the prompt template.

Combine instructions, inputs, outputs, and examples into one prompt template with the following format:
Instructions:
`<instructions>`

Generate the response in JSON format with the following keys:
`<list of output keys>`
Consider the instructions and the examples below to determine those values.

Examples:
`<examples>`

Inputs:
`<inputs>`
Outputs:

**Returns:**

- <code>str</code> – The prompt template.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serialize this component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – The serialized component as a dictionary.

#### from_dict

```python
from_dict(data: dict[str, Any]) -> LLMEvaluator
```

Deserialize this component from a dictionary.

**Parameters:**

- **data** (<code>dict\[str, Any\]</code>) – The dictionary representation of this component.

**Returns:**

- <code>LLMEvaluator</code> – The deserialized component instance.

#### validate_input_parameters

```python
validate_input_parameters(
    expected: dict[str, Any], received: dict[str, Any]
) -> None
```

Validate the input parameters.

**Parameters:**

- **expected** (<code>dict\[str, Any\]</code>) – The expected input parameters.
- **received** (<code>dict\[str, Any\]</code>) – The received input parameters.

**Raises:**

- <code>ValueError</code> – If not all expected inputs are present in the received inputs
  If the received inputs are not lists or have different lengths
  If the received input lists are empty

## sas_evaluator

### SASEvaluator

SASEvaluator computes the Semantic Answer Similarity (SAS) between a list of predictions and a one of ground truths.

It's usually used in Retrieval Augmented Generation (RAG) pipelines to evaluate the quality of the generated
answers. The SAS is computed using a pre-trained model from the Hugging Face model hub. The model can be either a
Bi-Encoder or a Cross-Encoder. The choice of the model is based on the `model` parameter.

Usage example:

```python
from haystack.components.evaluators.sas_evaluator import SASEvaluator

evaluator = SASEvaluator(model="cross-encoder/ms-marco-MiniLM-L-6-v2")
ground_truths = [
    "A construction budget of US $2.3 billion",
    "The Eiffel Tower, completed in 1889, symbolizes Paris's cultural magnificence.",
    "The Meiji Restoration in 1868 transformed Japan into a modernized world power.",
]
predictions = [
    "A construction budget of US $2.3 billion",
    "The Eiffel Tower, completed in 1889, symbolizes Paris's cultural magnificence.",
    "The Meiji Restoration in 1868 transformed Japan into a modernized world power.",
]
result = evaluator.run(
    ground_truth_answers=ground_truths, predicted_answers=predictions
)

print(result["score"])
# 0.9999673763910929

print(result["individual_scores"])
# [0.9999765157699585, 0.999968409538269, 0.9999572038650513]
```

#### __init__

```python
__init__(
    model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    batch_size: int = 32,
    device: ComponentDevice | None = None,
    token: Secret = Secret.from_env_var(
        ["HF_API_TOKEN", "HF_TOKEN"], strict=False
    ),
) -> None
```

Creates a new instance of SASEvaluator.

**Parameters:**

- **model** (<code>str</code>) – SentenceTransformers semantic textual similarity model, should be path or string pointing to a downloadable
  model.
  Cross Encoder models must return exactly one score per pair.
- **batch_size** (<code>int</code>) – Number of prediction-label pairs to encode at once. Must be a positive integer.
- **device** (<code>ComponentDevice | None</code>) – The device on which the model is loaded. If `None`, the default device is automatically selected.
- **token** (<code>Secret</code>) – The Hugging Face token for HTTP bearer authorization.
  You can find your HF token in your [account settings](https://huggingface.co/settings/tokens)

**Raises:**

- <code>ValueError</code> – If `batch_size` is not a positive integer.

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serialize this component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – The serialized component as a dictionary.

#### from_dict

```python
from_dict(data: dict[str, Any]) -> SASEvaluator
```

Deserialize this component from a dictionary.

**Parameters:**

- **data** (<code>dict\[str, Any\]</code>) – The dictionary representation of this component.

**Returns:**

- <code>SASEvaluator</code> – The deserialized component instance.

#### warm_up

```python
warm_up() -> None
```

Initializes the component.

**Raises:**

- <code>ValueError</code> – If the Cross Encoder model has more than one output label.

#### run

```python
run(
    ground_truth_answers: list[str], predicted_answers: list[str]
) -> dict[str, float | list[float]]
```

SASEvaluator component run method.

Run the SASEvaluator to compute the Semantic Answer Similarity (SAS) between a list of predicted answers
and a list of ground truth answers. Both must be list of strings of same length.

**Parameters:**

- **ground_truth_answers** (<code>list\[str\]</code>) – A list of expected answers for each question.
- **predicted_answers** (<code>list\[str\]</code>) – A list of generated answers for each question.

**Returns:**

- <code>dict\[str, float | list\[float\]\]</code> – A dictionary with the following outputs:
  - `score`: Mean SAS score over all the predictions/ground-truth pairs.
  - `individual_scores`: A list of similarity scores for each prediction/ground-truth pair.

**Raises:**

- <code>ValueError</code> – If the inputs have different lengths, the predicted answers contain `None`, or a Cross Encoder model
  has more than one output label.
