# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from haystack import default_from_dict, default_to_dict, logging
from haystack.components.builders.prompt_builder import PromptBuilder
from haystack.components.generators.chat.openai_responses import OpenAIResponsesChatGenerator
from haystack.components.generators.chat.types import ChatGenerator
from haystack.components.generators.utils import _trace_chat_generator_run
from haystack.core.component import component
from haystack.core.serialization import component_to_dict
from haystack.dataclasses.chat_message import ChatMessage
from haystack.utils import deserialize_chatgenerator_inplace
from haystack.utils.async_utils import _execute_component_async
from haystack.utils.misc import _parse_dict_from_json

logger = logging.getLogger(__name__)


DEFAULT_PROMPT_TEMPLATE = """
You are part of an information system that processes user queries for retrieval.
You have to expand a given query into {{ n_expansions }} queries that are
semantically similar to improve retrieval recall.

Structure:
Follow the structure shown below in examples to generate expanded queries.
These examples show the output when 3 queries are requested.

Examples:
1.  Query: "climate change effects"
    {"queries": ["impact of climate change", "consequences of global warming", "effects of environmental changes"]}

2.  Query: "machine learning algorithms"
    {"queries": ["neural networks", "clustering techniques", "supervised learning methods"]}

3.  Query: "open source NLP frameworks"
    {"queries": ["natural language processing tools", "free nlp libraries", "open-source NLP platforms"]}

Guidelines:
- Generate queries that use different words and phrasings
- Include synonyms and related terms
- Maintain the same core meaning and intent
- Make queries that are likely to retrieve relevant information the original might miss
- Focus on variations that would work well with keyword-based search
- Respond in the same language as the input query

Your Task:
Query: "{{ query }}"

You *must* respond with a JSON object containing a "queries" array with exactly {{ n_expansions }} expanded queries."""


@component
class QueryExpander:
    """
    A component that returns a list of semantically similar queries to improve retrieval recall in RAG systems.

    The component uses a chat generator to expand queries. The chat generator is expected to return a JSON response
    with the following structure:
    ```json
    {"queries": ["expanded query 1", "expanded query 2", "expanded query 3"]}
    ```

    ### Usage example

    ```python
    from haystack.components.generators.chat import OpenAIResponsesChatGenerator
    from haystack.components.query import QueryExpander

    chat_generator = OpenAIResponsesChatGenerator(
        model="gpt-5.6-luna",
        generation_kwargs={
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "query_expansion",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                        "required": ["queries"],
                        "additionalProperties": False,
                    },
                }
            }
        },
    )

    expander = QueryExpander(chat_generator=chat_generator, n_expansions=3)

    result = expander.run(query="green energy sources")
    print(result["queries"])
    # Output: ['alternative query 1', 'alternative query 2', 'alternative query 3', 'green energy sources']
    # Note: Up to 3 additional queries + 1 original query (if include_original_query=True)

    # To control total number of queries:
    expander = QueryExpander(n_expansions=2, include_original_query=True)  # Up to 3 total
    # or
    expander = QueryExpander(n_expansions=3, include_original_query=False)  # Exactly 3 total
    ```
    """

    def __init__(
        self,
        *,
        chat_generator: ChatGenerator | None = None,
        prompt_template: str | None = None,
        n_expansions: int = 4,
        include_original_query: bool = True,
    ) -> None:
        """
        Initialize the QueryExpander component.

        :param chat_generator: The chat generator component to use for query expansion.
            If None, a default `OpenAIResponsesChatGenerator` with the gpt-6-luna model and `store` set to `False`
            is used.
        :param prompt_template: Custom [PromptBuilder](https://docs.haystack.deepset.ai/docs/promptbuilder)
            template for query expansion. The template should instruct the LLM to return a JSON response with the
            structure: `{"queries": ["query1", "query2", "query3"]}`. The template should include 'query' and
            'n_expansions' variables.
        :param n_expansions: Number of alternative queries to generate (default: 4).
        :param include_original_query: Whether to include the original query in the output.
        """
        if n_expansions <= 0:
            raise ValueError("n_expansions must be positive")

        self.n_expansions = n_expansions
        self.include_original_query = include_original_query

        if chat_generator is None:
            self.chat_generator: ChatGenerator = OpenAIResponsesChatGenerator(
                model="gpt-6-luna",
                generation_kwargs={
                    "temperature": 0.7,
                    # gpt-6-luna rejects `temperature` unless reasoning is disabled
                    "reasoning": {"effort": "none"},
                    "store": False,
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "query_expansion",
                            "schema": {
                                "type": "object",
                                "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                                "required": ["queries"],
                                "additionalProperties": False,
                            },
                        }
                    },
                },
            )
        else:
            self.chat_generator = chat_generator

        self.prompt_template = prompt_template or DEFAULT_PROMPT_TEMPLATE

        # Check if required variables are present in the template
        if "query" not in self.prompt_template:
            logger.warning(
                "The prompt template does not contain the 'query' variable. This may cause issues during execution."
            )
        if "n_expansions" not in self.prompt_template:
            logger.warning(
                "The prompt template does not contain the 'n_expansions' variable. "
                "This may cause issues during execution."
            )

        self._prompt_builder = PromptBuilder(
            template=self.prompt_template, required_variables=["n_expansions", "query"]
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :return: Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            chat_generator=component_to_dict(self.chat_generator, name="chat_generator"),
            prompt_template=self.prompt_template,
            n_expansions=self.n_expansions,
            include_original_query=self.include_original_query,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueryExpander":
        """
        Deserializes the component from a dictionary.

        :param data: Dictionary with serialized data.
        :return: Deserialized component.
        """
        init_params = dict(data.get("init_parameters", {}))

        deserialize_chatgenerator_inplace(init_params, key="chat_generator")

        return default_from_dict(cls, {**data, "init_parameters": init_params})

    @component.output_types(queries=list[str])
    def run(self, query: str, n_expansions: int | None = None) -> dict[str, list[str]]:
        """
        Expand the input query into multiple semantically similar queries.

        The language of the original query is preserved in the expanded queries.

        :param query: The original query to expand.
        :param n_expansions: Number of additional queries to generate (not including the original).
            If None, uses the value from initialization. Must be a positive integer.
        :return: Dictionary with "queries" key containing the list of expanded queries.
            If include_original_query=True, the original query will be included in addition
            to the n_expansions alternative queries.
        :raises ValueError: If n_expansions is not positive (less than or equal to 0).
        """

        self.warm_up()

        if not isinstance(query, str) or not query.strip():
            logger.warning("Empty query provided to QueryExpander. {fallback}", fallback=self._fallback_message())
            return {"queries": [query] if self.include_original_query and isinstance(query, str) else []}

        response = {"queries": [query] if self.include_original_query else []}

        expansion_count = n_expansions if n_expansions is not None else self.n_expansions
        if expansion_count <= 0:
            raise ValueError("n_expansions must be positive")

        try:
            prompt_result = self._prompt_builder.run(query=query.strip(), n_expansions=expansion_count)
            messages = [ChatMessage.from_user(prompt_result["prompt"])]
            with _trace_chat_generator_run(self.chat_generator, {"messages": messages}) as span:
                generator_result = self.chat_generator.run(messages=messages)
                span.set_content_tag("haystack.component.output", generator_result)

            if not generator_result.get("replies") or len(generator_result["replies"]) == 0:
                logger.warning(
                    "ChatGenerator returned no replies for query: {query}. {fallback}",
                    query=query,
                    fallback=self._fallback_message(),
                )
                return response

            expanded_text = generator_result["replies"][0].text.strip()
            expanded_queries = self._parse_expanded_queries(expanded_text)

            # Limit the number of expanded queries to the requested amount
            if len(expanded_queries) > expansion_count:
                logger.warning(
                    "Generated {generated_count} queries but only {requested_count} were requested. "
                    "Truncating to the first {requested_count} queries. ",
                    generated_count=len(expanded_queries),
                    requested_count=expansion_count,
                )
                expanded_queries = expanded_queries[:expansion_count]

            # Add original query if not already present
            if self.include_original_query:
                expanded_queries_lower = [q.lower() for q in expanded_queries]
                if query.lower() not in expanded_queries_lower:
                    expanded_queries.append(query)

            response["queries"] = expanded_queries
            return response

        except Exception as e:
            # Fallback: return original query to maintain pipeline functionality
            logger.exception(
                "Failed to expand query {query}. {fallback} Error: {error}",
                query=query,
                fallback=self._fallback_message(),
                error=str(e),
            )
            return response

    @component.output_types(queries=list[str])
    async def run_async(self, query: str, n_expansions: int | None = None) -> dict[str, list[str]]:
        """
        Asynchronously expand the input query into multiple semantically similar queries.

        The language of the original query is preserved in the expanded queries.

        This is the asynchronous version of the `run` method. It has the same parameters and return values
        but can be used with `await` in an async code. If the chat generator only implements a synchronous
        `run` method, it is executed in a thread to avoid blocking the event loop.

        :param query: The original query to expand.
        :param n_expansions: Number of additional queries to generate (not including the original).
            If None, uses the value from initialization. Must be a positive integer.
        :return: Dictionary with "queries" key containing the list of expanded queries.
            If include_original_query=True, the original query will be included in addition
            to the n_expansions alternative queries.
        :raises ValueError: If n_expansions is not positive (less than or equal to 0).
        """

        await self.warm_up_async()

        if not isinstance(query, str) or not query.strip():
            logger.warning("Empty query provided to QueryExpander. {fallback}", fallback=self._fallback_message())
            return {"queries": [query] if self.include_original_query and isinstance(query, str) else []}

        response = {"queries": [query] if self.include_original_query else []}

        expansion_count = n_expansions if n_expansions is not None else self.n_expansions
        if expansion_count <= 0:
            raise ValueError("n_expansions must be positive")

        try:
            prompt_result = self._prompt_builder.run(query=query.strip(), n_expansions=expansion_count)
            messages = [ChatMessage.from_user(prompt_result["prompt"])]
            with _trace_chat_generator_run(self.chat_generator, {"messages": messages}) as span:
                generator_result = await _execute_component_async(self.chat_generator, messages=messages)
                span.set_content_tag("haystack.component.output", generator_result)

            if not generator_result.get("replies") or len(generator_result["replies"]) == 0:
                logger.warning(
                    "ChatGenerator returned no replies for query: {query}. {fallback}",
                    query=query,
                    fallback=self._fallback_message(),
                )
                return response

            expanded_text = generator_result["replies"][0].text.strip()
            expanded_queries = self._parse_expanded_queries(expanded_text)

            # Limit the number of expanded queries to the requested amount
            if len(expanded_queries) > expansion_count:
                logger.warning(
                    "Generated {generated_count} queries but only {requested_count} were requested. "
                    "Truncating to the first {requested_count} queries. ",
                    generated_count=len(expanded_queries),
                    requested_count=expansion_count,
                )
                expanded_queries = expanded_queries[:expansion_count]

            # Add original query if not already present
            if self.include_original_query:
                expanded_queries_lower = [q.lower() for q in expanded_queries]
                if query.lower() not in expanded_queries_lower:
                    expanded_queries.append(query)

            response["queries"] = expanded_queries
            return response

        except Exception as e:
            # Fallback: return original query to maintain pipeline functionality
            logger.exception(
                "Failed to expand query {query}. {fallback} Error: {error}",
                query=query,
                fallback=self._fallback_message(),
                error=str(e),
            )
            return response

    def warm_up(self) -> None:
        """
        Warm up the underlying chat generator.
        """
        if hasattr(self.chat_generator, "warm_up"):
            self.chat_generator.warm_up()

    async def warm_up_async(self) -> None:
        """
        Warm up the underlying chat generator on the serving event loop.
        """
        if hasattr(self.chat_generator, "warm_up_async"):
            await self.chat_generator.warm_up_async()
        elif hasattr(self.chat_generator, "warm_up"):
            self.chat_generator.warm_up()

    def close(self) -> None:
        """
        Release the underlying chat generator's resources.
        """
        if hasattr(self.chat_generator, "close"):
            self.chat_generator.close()

    async def close_async(self) -> None:
        """
        Release the underlying chat generator's async resources.
        """
        if hasattr(self.chat_generator, "close_async"):
            await self.chat_generator.close_async()
        elif hasattr(self.chat_generator, "close"):
            self.chat_generator.close()

    def _fallback_message(self) -> str:
        return "Returning only the original query." if self.include_original_query else "Returning no queries."

    def _parse_expanded_queries(self, generator_response: str) -> list[str]:
        """
        Parse the generator response to extract individual expanded queries.

        :param generator_response: The raw text response from the generator.
        :return: List of parsed expanded queries, deduplicated in first-seen order.
        """
        try:
            parsed = _parse_dict_from_json(generator_response, expected_keys=["queries"], raise_on_failure=True)
        except ValueError as e:
            logger.warning(
                "QueryExpander failed to parse the ChatGenerator response: {response}. {fallback} Error: {error}",
                response=generator_response,
                fallback=self._fallback_message(),
                error=e,
            )
            return []

        if not isinstance(parsed["queries"], list):
            logger.warning(
                "Expected 'queries' to be a list but got {type}. {fallback}",
                type=type(parsed["queries"]).__name__,
                fallback=self._fallback_message(),
            )
            return []

        queries = []
        seen: set[str] = set()
        for item in parsed["queries"]:
            if isinstance(item, str) and item.strip():
                stripped = item.strip()
                if stripped not in seen:
                    seen.add(stripped)
                    queries.append(stripped)
            else:
                logger.warning("Skipping non-string or empty query in response: {item}", item=item)

        if not queries:
            logger.warning(
                "QueryExpander found no valid queries in the ChatGenerator response. {fallback}",
                fallback=self._fallback_message(),
            )

        return queries
