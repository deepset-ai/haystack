# Searching documents: loaders, splitters, embeddings, vector stores and retrievers

Use this when the old code searches documents: a retriever, a vector store, embeddings, a text splitter or a
document loader. Checked against Haystack 3.6 and LangChain 0.3, with `FAISS`, `OpenAIEmbeddings` and
`BM25Retriever`. Everything that this file names is in Haystack 3.4 and later.

## Contents

- What each part becomes
- The specs: one for the index, one for the workflow
- A search by meaning: embeddings and a vector store
- Splitting the documents
- A search by words: `BM25Retriever`, the keyword search
- Trying the search without an embedding model
- Not covered

## What each part becomes

| Old LangChain | Haystack | See |
|---|---|---|
| `TextLoader` | `TextFileToDocument` | A search by meaning |
| Another loader, such as `PyPDFLoader` or `DirectoryLoader` | a converter from `haystack.components.converters`. Look it up. The text it returns can differ: compare it on one file. | |
| `RecursiveCharacterTextSplitter` | `RecursiveDocumentSplitter` | Splitting the documents |
| `OpenAIEmbeddings` | `OpenAIDocumentEmbedder` for the documents and `OpenAITextEmbedder` for the question | A search by meaning |
| `AzureOpenAIEmbeddings` | `AzureOpenAIDocumentEmbedder` and `AzureOpenAITextEmbedder`. Look them up. | |
| Another embeddings class, such as `HuggingFaceEmbeddings` | a pair of embedders from an integration package. Look it up, and ask the user before you install it. | |
| `FAISS.from_documents(...)`, `InMemoryVectorStore`, or another store that the code fills in memory | `InMemoryDocumentStore`, filled through a `DocumentWriter` | A search by meaning |
| `vectorstore.as_retriever(search_kwargs={"k": 3})`, `vectorstore.similarity_search(question, k=3)` | `InMemoryEmbeddingRetriever(document_store=store, top_k=3)` | A search by meaning |
| `BM25Retriever` | `InMemoryBM25Retriever` | A search by words |
| A store that already holds data, or a store on a server | not covered | Not covered |

The chain around the search, such as `RetrievalQA`, is in "Questions over documents" in `legacy-langchain.md`.

## The specs: one for the index, one for the workflow

A search by meaning has two parts, and each gets a spec of its own, see "The three types" in `spec-format.md`:

- **The index** (`type: index`): how the files are loaded, split, embedded and stored. Its requirements read "The
  index must ...". Its technical decisions are the embedding model, the passage size and the passage overlap.
- **The workflow** (`type: workflow`): how a question is answered. Its technical decisions are the chat model and
  the number of passages kept. It has an entry of the type `data-source` whose `Location:` is the file name of the
  spec of the index, and a requirement that it searches with the same embedding model as the index.

The skill has no whole example of an index spec. Its requirements and decisions look like this:

```markdown
- **R1** The index must load every Markdown file of the handbook folder (T1). [source: handbook_qa.py:29-30]
- **R2** The index must cut every file into passages of the passage size (D2) that share the passage overlap (D3)
  with their neighbors. [source: handbook_qa.py:31-32]
- **R3** If a call to the embedding model fails, the index must stop the build with an error. [inferred]

- **D1** Embedding model: OpenAI text-embedding-3-small. [source: handbook_qa.py:17]
- **D2** Passage size: at most 400 characters. [source: handbook_qa.py:19]
- **D3** Passage overlap: at most 60 characters. [source: handbook_qa.py:20]
```

The input of an example of an index is a file or a folder, and `Expected:` says what is in the index afterwards.

Write down in step 1, each with `file:line`:

- which files are loaded and how, and what a caller reads from the metadata of a document, such as `source`
- the size and the overlap of the passages, and in which unit: characters or tokens
- the embedding model and its parameters, such as `dimensions`
- how close two vectors are measured, if the code sets it, and how many passages are kept
- when the index is built: at import, at the first question or by a script of its own, and whether it is built
  again in every process. If it is built at import, importing the old module calls the embedding model: see
  "Scripted runs that are safe" in `concept-mapping.md` before you import it.
- whether a caller reads the score of a passage

A search by words with documents that are written in the code needs only the workflow spec. The documents are then
an entry of the type `data-source` in it.

## A search by meaning

```python
# before
documents = []
for path in sorted(Path("handbook").glob("*.md")):
    documents.extend(TextLoader(str(path), encoding="utf-8").load())
chunks = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60).split_documents(documents)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
found = retriever.invoke(question)
```

```python
# after
from pathlib import Path

from haystack import Document, Pipeline
from haystack.components.converters import TextFileToDocument
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.embedders.types import DocumentEmbedder, TextEmbedder
from haystack.components.preprocessors import RecursiveDocumentSplitter
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore


def build_index(document_embedder: DocumentEmbedder) -> InMemoryDocumentStore:
    store = InMemoryDocumentStore(shared=False)
    indexing = Pipeline()
    indexing.add_component("converter", TextFileToDocument(encoding="utf-8", store_full_path=True))
    indexing.add_component(
        "splitter",
        RecursiveDocumentSplitter(
            split_length=400, split_overlap=60, split_unit="char", separators=["\n\n", "\n", " "]
        ),
    )
    indexing.add_component("embedder", document_embedder)
    indexing.add_component("writer", DocumentWriter(document_store=store))
    indexing.connect("converter.documents", "splitter.documents")
    indexing.connect("splitter.documents", "embedder.documents")
    indexing.connect("embedder.documents", "writer.documents")
    indexing.run({"converter": {"sources": [str(path) for path in sorted(Path("handbook").glob("*.md"))]}})
    return store


def build_search(text_embedder: TextEmbedder, store: InMemoryDocumentStore) -> Pipeline:
    search = Pipeline()
    search.add_component("embedder", text_embedder)
    search.add_component("retriever", InMemoryEmbeddingRetriever(document_store=store, top_k=3))
    search.connect("embedder.embedding", "retriever.query_embedding")
    return search


_search: Pipeline | None = None


def find(question: str) -> list[Document]:
    global _search
    if _search is None:  # the index is built at the first question, not when the module is imported
        store = build_index(
            OpenAIDocumentEmbedder(model="text-embedding-3-small", progress_bar=False, raise_on_failure=True)
        )
        _search = build_search(OpenAITextEmbedder(model="text-embedding-3-small"), store)
    return _search.run({"embedder": {"text": question}})["retriever"]["documents"]
```

Nothing here runs when the module is imported. The index is built inside a function that takes the embedder, so
a check can pass a mock embedder, and an import costs nothing. The store is made with `shared=False`, so its
documents are freed with it when the index is built again.

For a chain that answers from the passages, add a `ChatPromptBuilder` and a ChatGenerator to the second pipeline,
as in "Questions over documents" in `legacy-langchain.md`.

What differs:

| | Old LangChain | Haystack |
|---|---|---|
| The embedding model when none is named | `text-embedding-ada-002` for `OpenAIEmbeddings()` | `text-embedding-3-small` |
| How close two vectors are | `FAISS` takes the L2 distance, and a lower score is closer | `InMemoryDocumentStore` takes the dot product, or with `embedding_similarity_function="cosine"` the cosine, and a higher score is closer |
| How many passages come back when the code doesn't say | 4 | 10 |
| The metadata of a loaded file | `metadata["source"]` has the path as the code gave it | `meta["file_path"]` has only the file name, or the whole path with `store_full_path=True` |
| The encoding when the code names none | the default of the system | `utf-8-sig` |
| A file that can't be read in that encoding | `TextLoader` stops with `RuntimeError` | `TextFileToDocument` logs a warning, leaves the file out and goes on. It has no setting for this: name it in the report. |
| The index is built a second time in one process | a new index | the second write into the same store fails with `DuplicateDocumentError` |
| An embedding call fails while the index is built | the error stops the build | the error is logged and the build goes on. The documents of that call have no embedding and are never found. |

- **Always pass the embedding model of the old code**, to both embedders. The two defaults differ, and an index and
  a question that were embedded with two models don't fit.
- **The order of the passages** is the same when the vectors have the length 1, as the embedding models of OpenAI
  return them: on such vectors both libraries gave the same passages in the same order. For vectors of another
  length the settings have to fit: `distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT` is the dot product, and
  `normalize_L2=True` is `cosine`. The plain L2 distance of `FAISS` has no match then: add an open question.
- **A caller that reads the score**, such as `similarity_search_with_score` or a threshold on the score, gets
  another number with another direction. Add an open question.
- **Pass `raise_on_failure=True`** to the document embedder, as above. It keeps what the old code does when a call
  fails. The embedder still logs the error before it raises.
- **Read the name of the file** from `meta["file_path"]` where the old code reads `metadata["source"]`.
- **To build the index again** in the same process, make a new `InMemoryDocumentStore(shared=False)`, or pass
  `policy=DuplicatePolicy.OVERWRITE` from `haystack.document_stores.types` to the `DocumentWriter`. Without
  `shared=False`, a store keeps its documents in memory until the process ends, also when nothing uses it anymore,
  so a store built for every question fills the memory.
- **Pass paths as text** in the run data, as above. A `Path` object works too. But when a component fails,
  Haystack saves the state of the pipeline, and then logs "Failed to serialize" warnings for the `Path` objects.
- **A missing key** shows at the first run of an embedder, not when it is built.
- **Embedding calls cost money too.** Hard rule 7 holds for them. Use fake embeddings for every check, see below.

## Splitting the documents

| `RecursiveCharacterTextSplitter` | `RecursiveDocumentSplitter` |
|---|---|
| `chunk_size=400`, counted in characters | `split_length=400` with `split_unit="char"`. The default unit is words. |
| `chunk_overlap=60` | `split_overlap=60` |
| the separators `"\n\n"`, `"\n"`, `" "` and `""` when the code names none | pass `separators=["\n\n", "\n", " "]`. The default list has `"sentence"` in it, which needs the `nltk` package. |

The passages are not the same, and no setting makes them the same. On four files of the test, LangChain made 12
passages and Haystack 15 from the same settings:

- LangChain removes the spaces and newlines at the ends of a passage. Haystack keeps them.
- LangChain's passages all ended at the end of a paragraph and shared no text: it uses the overlap only where it
  has to cut inside a paragraph. In Haystack every two neighbors share the overlap, and a passage can start or end
  inside a word.

What to do:

- Other passages mean other search results and other answers. Write the size and the overlap into the spec of the
  index as technical decisions, and add an open question whether other passages of the same size are fine. The
  default is yes. When the user says yes, run the new splitter on the files and rewrite the requirements about
  cutting to what it does.
- A prompt that joins the passages should take `{{ document.content | trim }}`, or the newlines at the ends of the
  passages add empty lines that the old prompt didn't have.
- Name in the report how many passages each side makes from the files of the project.
- For another splitter, such as `CharacterTextSplitter` or one that counts tokens, look up the splitters in
  `haystack.components.preprocessors`. The same holds for them.

## A search by words

LangChain's `BM25Retriever` and Haystack's `InMemoryBM25Retriever` don't return the same documents by default.

| | LangChain `BM25Retriever` | Haystack `InMemoryBM25Retriever` |
|---|---|---|
| The algorithm | `BM25Okapi` | `BM25L`, unless the store is made with `bm25_algorithm="BM25Okapi"` |
| A document that shares no word with the query | is returned when better ones are missing: there are always `k` documents | is left out by `BM25L`, so fewer than `top_k` documents come back, or none. `BM25Okapi` returns it. |
| How a text is split into words | at spaces, with capital letters and punctuation kept, unless the code passes `preprocess_func` | always in lowercase and in one Unicode form (NFC), with the pattern in `bm25_tokenization_regex` of the store |
| An empty query | returns `k` documents | fails with `ValueError` |
| A query without a word, such as `"?!"` or only spaces | returns `k` documents | doesn't fail. `BM25Okapi` returns `top_k` documents, `BM25L` returns none. |
| Two documents with the same score | the later one comes first | the earlier one comes first |
| A word that is twice in the query | counts twice | counts once |

- Make the store with `bm25_algorithm="BM25Okapi"`, and with a `bm25_tokenization_regex` that fits the old
  `preprocess_func`, if there is one.
- The lowercase, the empty query, the order of equal scores and the word that is twice in the query can't be
  changed with a setting. Write what the old search does into the spec, and add one open question for each of
  these differences that a query of the project can hit. The default is that the difference is fine. For the
  order of equal scores there is a second choice to offer: write the documents to the store in the opposite order.
- Compare the two searches without a model: run both on the examples of the spec and on the queries of the old
  tests, and name what differs in the report.

## Trying the search without an embedding model

Both sides take a function that turns a text into a vector. Give both the same function, and the two searches can
be compared without a call:

```python
import hashlib
import math
import re


def fake_vector(text: str) -> list[float]:
    """A vector of the length 1 from the words of the text. Texts that share words are close."""
    vector = [0.0] * 64
    for word in re.findall(r"\w+", text.lower()):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
    length = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / length for value in vector]
```

```python
# the old side
from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [fake_vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return fake_vector(text)
```

```python
# the new side
from haystack.components.embedders import MockDocumentEmbedder, MockTextEmbedder

document_embedder = MockDocumentEmbedder(embedding_fn=fake_vector)
text_embedder = MockTextEmbedder(embedding_fn=fake_vector)
```

- Build the new pipelines with functions that take the embedders as arguments, as in the example above and as for
  the ChatGenerators. A new module builds no index when it is imported.
- In step 5, compare two things apart. First the search alone: write the passages of the old splitter into a
  Haystack store and check that both sides return the same passages in the same order for the examples of the
  spec. Then the whole: run the new pipelines with their own splitter, and name what differs.
- For the model of a chain around the search, see "Trying an old chain without a model" in `legacy-langchain.md`.
- An empty text gets a vector of zeros, so every passage is equally close to it, and the two libraries then
  return other passages. Leave the empty question out of the comparison. What the embedding model itself does with
  an empty text can't be seen without a call: add an open question.
- These vectors know words, not meaning. They show that the parts are wired right. They don't show how good the
  search is: say in the report that the search was not run on the embedding model.

## Not covered

When the old code uses one of these, don't build a replacement of your own. List it in the report under "Not built":

- a store that already holds data: a saved `FAISS` index (`FAISS.load_local`), a `Chroma` folder, or a database on
  a server. Haystack can't read it. The documents have to be embedded and stored again, which needs the files
  they came from and costs money. Tell the user at the stop in step 2.
- a vector store on a server, such as Pinecone, Qdrant or pgvector. Haystack has document stores for many of them
  in packages of their own, but this file has nothing measured for them.
- `search_type="mmr"` or `"similarity_score_threshold"`, and retrievers that wrap another one, such as
  `MultiQueryRetriever`, `EnsembleRetriever`, `ContextualCompressionRetriever` or `ParentDocumentRetriever`
