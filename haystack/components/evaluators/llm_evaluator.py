# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from typing import Any, get_origin

from tqdm import tqdm
from tqdm.asyncio import tqdm as async_tqdm

from haystack import component, default_from_dict, default_to_dict, logging, tracing
from haystack.components.builders import PromptBuilder
from haystack.components.generators.chat.openai import OpenAIChatGenerator
from haystack.components.generators.chat.types import ChatGenerator
from haystack.components.generators.utils import _trace_chat_generator_run
from haystack.core.serialization import component_to_dict
from haystack.dataclasses.chat_message import ChatMessage
from haystack.utils import deserialize_chatgenerator_inplace, deserialize_type, serialize_type
from haystack.utils.misc import _parse_dict_from_json

logger = logging.getLogger(__name__)


@component
class LLMEvaluator:
    """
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
    """

    def __init__(
        self,
        instructions: str,
        inputs: list[tuple[str, type[list]]],
        outputs: list[str],
        examples: list[dict[str, Any]],
        progress_bar: bool = True,
        *,
        raise_on_failure: bool = True,
        chat_generator: ChatGenerator | None = None,
        max_workers: int = 1,
    ) -> None:
        """
        Creates an instance of LLMEvaluator.

        If no LLM is specified using the `chat_generator` parameter, the component will use OpenAI in JSON mode.

        :param instructions:
            The prompt instructions to use for evaluation.
            Should be a question about the inputs that can be answered with yes or no.
        :param inputs:
            The inputs that the component expects as incoming connections and that it evaluates.
            Each input is a tuple of an input name and input type. Input types must be lists.
        :param outputs:
            Output names of the evaluation results. They correspond to keys in the output dictionary.
        :param examples:
            Few-shot examples conforming to the expected input and output format as defined in the `inputs` and
             `outputs` parameters.
            Each example is a dictionary with keys "inputs" and "outputs"
            They contain the input and output as dictionaries respectively.
        :param raise_on_failure:
            If True, the component raises an exception when the chat generator call fails or its response isn't valid
            JSON with the expected keys. If False, it logs a warning and sets the result for that input to `None`.
        :param progress_bar:
            Whether to show a progress bar during the evaluation.
        :param chat_generator:
            a ChatGenerator instance which represents the LLM.
            In order for the component to work, the LLM should be configured to return a JSON object. For example,
            when using the OpenAIChatGenerator, you should pass `{"response_format": {"type": "json_object"}}` in the
            `generation_kwargs`.
        :param max_workers:
            The maximum number of concurrent chat generator calls made by `run_async`. Defaults to 1, which keeps the
            calls sequential and matches the historical behavior. This parameter has no effect on `run`.
        """
        if max_workers < 1:
            msg = f"max_workers must be a positive integer, got {max_workers}."
            raise ValueError(msg)

        self.validate_init_parameters(inputs, outputs, examples)
        component.set_input_types(self, **dict(inputs))

        self.raise_on_failure = raise_on_failure
        self.instructions = instructions
        self.inputs = inputs
        self.outputs = outputs
        self.examples = examples
        self.progress_bar = progress_bar
        self.max_workers = max_workers

        template = self.prepare_template()
        self.builder = PromptBuilder(template=template)

        if chat_generator is not None:
            self._chat_generator = chat_generator
        else:
            generation_kwargs = {"response_format": {"type": "json_object"}, "seed": 42}
            self._chat_generator = OpenAIChatGenerator(generation_kwargs=generation_kwargs)

    def warm_up(self) -> None:
        """
        Warm up the underlying chat generator.
        """
        if hasattr(self._chat_generator, "warm_up"):
            self._chat_generator.warm_up()

    async def warm_up_async(self) -> None:
        """
        Warm up the underlying chat generator on the serving event loop.
        """
        if hasattr(self._chat_generator, "warm_up_async"):
            await self._chat_generator.warm_up_async()
        elif hasattr(self._chat_generator, "warm_up"):
            self._chat_generator.warm_up()

    def close(self) -> None:
        """
        Release the underlying chat generator's resources.
        """
        if hasattr(self._chat_generator, "close"):
            self._chat_generator.close()

    async def close_async(self) -> None:
        """
        Release the underlying chat generator's async resources.
        """
        if hasattr(self._chat_generator, "close_async"):
            await self._chat_generator.close_async()
        elif hasattr(self._chat_generator, "close"):
            self._chat_generator.close()

    @staticmethod
    def validate_init_parameters(
        inputs: list[tuple[str, type[list]]], outputs: list[str], examples: list[dict[str, Any]]
    ) -> None:
        """
        Validate the init parameters.

        :param inputs:
            The inputs to validate.
        :param outputs:
            The outputs to validate.
        :param examples:
            The examples to validate.

        :raises ValueError:
            If the inputs are not a list of tuples with a string and a type of list.
            If the outputs are not a list of strings.
            If the examples are not a list of dictionaries.
            If any example does not have keys "inputs" and "outputs" with values that are dictionaries with string keys.
        """
        # Validate inputs
        if not isinstance(inputs, list) or not all(
            isinstance(_input, tuple)
            and len(_input) == 2
            and isinstance(_input[0], str)
            and (_input[1] is list or get_origin(_input[1]) is list)
            for _input in inputs
        ):
            msg = (
                f"LLM evaluator expects inputs to be a list of tuples. Each tuple must contain an input name and "
                f"type of list but received {inputs}."
            )
            raise ValueError(msg)

        # Validate outputs
        if not isinstance(outputs, list) or not all(isinstance(output, str) for output in outputs):
            msg = f"LLM evaluator expects outputs to be a list of str but received {outputs}."
            raise ValueError(msg)

        # Validate examples are lists of dicts
        if not isinstance(examples, list) or not all(isinstance(example, dict) for example in examples):
            msg = f"LLM evaluator expects examples to be a list of dictionaries but received {examples}."
            raise ValueError(msg)

        # Validate each example
        for example in examples:
            if (
                {"inputs", "outputs"} != example.keys()
                or not all(isinstance(example[param], dict) for param in ["inputs", "outputs"])
                or not all(isinstance(key, str) for param in ["inputs", "outputs"] for key in example[param])
            ):
                msg = (
                    f"LLM evaluator expects each example to have keys `inputs` and `outputs` with values that are "
                    f"dictionaries with str keys but received {example}."
                )
                raise ValueError(msg)

    def _parse_reply(self, reply_text: str) -> dict[str, Any] | None:
        """
        Parse the chat generator's reply into a dictionary with the expected output keys.

        :param reply_text: The text of the chat generator's reply.
        :returns: The parsed dictionary, or `None` if parsing fails and `raise_on_failure` is False.
        :raises ValueError: If parsing fails and `raise_on_failure` is True.
        """
        try:
            return _parse_dict_from_json(reply_text, expected_keys=self.outputs, raise_on_failure=True)
        except ValueError as e:
            if self.raise_on_failure:
                raise
            logger.warning(
                "{component} failed to parse the ChatGenerator response: {response}. Setting the result for this "
                "input to None. Error: {error}",
                component=type(self).__name__,
                response=reply_text,
                error=e,
            )
            return None

    @component.output_types(results=list[dict[str, Any]], meta=list[dict[str, Any]])
    def run(self, **inputs: Any) -> dict[str, Any]:
        """
        Run the LLM evaluator.

        :param inputs:
            The input values to evaluate. The keys are the input names and the values are lists of input values.
        :returns:
            A dictionary with a `results` entry that contains a list of results.
            Each result is a dictionary containing the keys as defined in the `outputs` parameter of the LLMEvaluator
            and the evaluation results as the values. If an exception occurs for a particular input value, the result
            will be `None` for that entry.
            `meta` is a list in the same order as `results`. Each entry contains
            the chat generator's reply metadata, or an empty dictionary if the call failed or the reply had no
            metadata.
        :raises ValueError:
            If the received inputs are missing, are not lists, have different lengths, or are empty lists.
            If `raise_on_failure` is set to True, also if the output is not a valid JSON or doesn't contain the
            expected keys.
        """
        self.warm_up()

        self.validate_input_parameters(dict(self.inputs), inputs)

        # inputs is a dictionary with keys being input names and values being a list of input values
        # We need to iterate through the lists in parallel for all keys of the dictionary
        input_names, values = inputs.keys(), list(zip(*inputs.values(), strict=True))
        list_of_input_names_to_values = [dict(zip(input_names, v, strict=True)) for v in values]

        results: list[dict[str, Any] | None] = []
        metadata: list[dict[str, Any]] = []
        errors = 0
        for input_names_to_values in tqdm(list_of_input_names_to_values, disable=not self.progress_bar):
            prompt = self.builder.run(**input_names_to_values)
            messages = [ChatMessage.from_user(prompt["prompt"])]
            try:
                with _trace_chat_generator_run(self._chat_generator, {"messages": messages}) as span:
                    result = self._chat_generator.run(messages=messages)
                    span.set_content_tag("haystack.component.output", result)
            except Exception as e:
                if self.raise_on_failure:
                    raise ValueError(f"Error while generating response for prompt: {prompt}. Error: {e}") from e
                logger.warning(
                    "{component} failed during chat generation for prompt: {prompt}. Setting the result for this "
                    "input to None. Error: {e}",
                    component=type(self).__name__,
                    prompt=prompt,
                    e=e,
                )
                results.append(None)
                metadata.append({})
                errors += 1
                continue

            # the reply has no text, for example when the model refuses or the content is filtered
            parsed_result = self._parse_reply(result["replies"][0].text or "")
            if parsed_result is None:
                results.append(None)
                errors += 1
            else:
                results.append(parsed_result)

            metadata.append(result["replies"][0].meta or {})

        if errors > 0:
            logger.warning(
                "{component} failed for {errors} out of {total} inputs. The results for these inputs are None.",
                component=type(self).__name__,
                errors=errors,
                total=len(list_of_input_names_to_values),
            )

        return {"results": results, "meta": metadata}

    @component.output_types(results=list[dict[str, Any]], meta=list[dict[str, Any]])
    async def run_async(self, **inputs: Any) -> dict[str, Any]:
        """
        Run the LLM evaluator asynchronously.

        Up to `max_workers` chat generator calls run concurrently, and results keep the input order.

        :param inputs:
            The input values to evaluate. The keys are the input names and the values are lists of input values.
        :returns:
            A dictionary with a `results` entry that contains a list of results.
            Each result is a dictionary containing the keys as defined in the `outputs` parameter of the LLMEvaluator
            and the evaluation results as the values. If an exception occurs for a particular input value, the result
            will be `None` for that entry.
            `meta` is a list in the same order as `results`. Each entry contains
            the chat generator's reply metadata, or an empty dictionary if the call failed or the reply had no
            metadata.
        :raises TypeError:
            If the chat generator does not support async execution.
        :raises ValueError:
            If the received inputs are missing, are not lists, have different lengths, or are empty lists.
            If `raise_on_failure` is set to True, also if the output is not a valid JSON or doesn't contain the
            expected keys.
        """

        await self.warm_up_async()

        self.validate_input_parameters(dict(self.inputs), inputs)

        # inputs is a dictionary with keys being input names and values being a list of input values
        # We need to iterate through the lists in parallel for all keys of the dictionary
        input_names, values = inputs.keys(), list(zip(*inputs.values(), strict=True))
        list_of_input_names_to_values = [dict(zip(input_names, v, strict=True)) for v in values]

        results: list[dict[str, Any] | None] = []
        metadata: list[dict[str, Any]] = []
        errors = 0

        generator_has_async = hasattr(self._chat_generator, "run_async")
        semaphore = asyncio.Semaphore(self.max_workers)
        # The concurrent tasks run in copied contexts: capture the current span here so each generator span nests
        # under the component span.
        parent_span = tracing.tracer.current_span()

        async def _evaluate(
            input_names_to_values: dict[str, Any],
        ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            prompt = self.builder.run(**input_names_to_values)
            messages = [ChatMessage.from_user(prompt["prompt"])]
            async with semaphore:
                try:
                    with _trace_chat_generator_run(
                        self._chat_generator, {"messages": messages}, parent_span=parent_span
                    ) as span:
                        if generator_has_async:
                            result = await self._chat_generator.run_async(messages=messages)  # type: ignore[attr-defined]
                        else:
                            logger.debug(
                                "{generator_type} does not implement 'run_async'."
                                " Running the synchronous 'run' method in a thread to avoid blocking the event loop.",
                                generator_type=type(self._chat_generator).__name__,
                            )
                            result = await asyncio.to_thread(self._chat_generator.run, messages=messages)
                        span.set_content_tag("haystack.component.output", result)
                except Exception as e:
                    if self.raise_on_failure:
                        raise ValueError(f"Error while generating response for prompt: {prompt}. Error: {e}") from e
                    logger.warning(
                        "{component} failed during chat generation for prompt: {prompt}. Setting the result for this "
                        "input to None. Error: {e}",
                        component=type(self).__name__,
                        prompt=prompt,
                        e=e,
                    )
                    return None, None

            # the reply has no text, for example when the model refuses or the content is filtered
            return self._parse_reply(result["replies"][0].text or ""), result["replies"][0].meta or None

        outcomes = await async_tqdm.gather(
            *[_evaluate(input_names_to_values) for input_names_to_values in list_of_input_names_to_values],
            disable=not self.progress_bar,
        )

        for parsed_result, meta in outcomes:
            if parsed_result is None:
                errors += 1
            results.append(parsed_result)
            metadata.append(meta or {})

        if errors > 0:
            logger.warning(
                "{component} failed for {errors} out of {total} inputs. The results for these inputs are None.",
                component=type(self).__name__,
                errors=errors,
                total=len(list_of_input_names_to_values),
            )

        return {"results": results, "meta": metadata}

    def prepare_template(self) -> str:
        """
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

        :returns:
            The prompt template.
        """
        inputs_section = (
            "{" + ", ".join([f'"{input_socket[0]}": {{{{ {input_socket[0]} }}}}' for input_socket in self.inputs]) + "}"
        )

        examples_section = "\n".join(
            [
                "Inputs:\n"
                + json.dumps(example["inputs"], ensure_ascii=False)
                + "\nOutputs:\n"
                + json.dumps(example["outputs"], ensure_ascii=False)
                for example in self.examples
            ]
        )
        return (
            f"Instructions:\n"
            f"{self.instructions}\n\n"
            f"Generate the response in JSON format with the following keys:\n"
            f"{json.dumps(self.outputs, ensure_ascii=False)}\n"
            f"Consider the instructions and the examples below to determine those values.\n\n"
            f"Examples:\n"
            f"{examples_section}\n\n"
            f"Inputs:\n"
            f"{inputs_section}\n"
            f"Outputs:\n"
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize this component to a dictionary.

        :returns:
            The serialized component as a dictionary.
        """
        # Since we cannot currently serialize tuples, convert the inputs to a list.
        inputs = [[name, serialize_type(type_)] for name, type_ in self.inputs]
        return default_to_dict(
            self,
            instructions=self.instructions,
            inputs=inputs,
            outputs=self.outputs,
            examples=self.examples,
            chat_generator=component_to_dict(obj=self._chat_generator, name="chat_generator"),
            progress_bar=self.progress_bar,
            raise_on_failure=self.raise_on_failure,
            max_workers=self.max_workers,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LLMEvaluator":
        """
        Deserialize this component from a dictionary.

        :param data:
            The dictionary representation of this component.
        :returns:
            The deserialized component instance.
        """
        data["init_parameters"]["inputs"] = [
            (name, deserialize_type(type_)) for name, type_ in data["init_parameters"]["inputs"]
        ]

        if data["init_parameters"].get("chat_generator"):
            deserialize_chatgenerator_inplace(data["init_parameters"], key="chat_generator")

        return default_from_dict(cls, data)

    @staticmethod
    def validate_input_parameters(expected: dict[str, Any], received: dict[str, Any]) -> None:
        """
        Validate the input parameters.

        :param expected:
            The expected input parameters.
        :param received:
            The received input parameters.

        :raises ValueError:
            If not all expected inputs are present in the received inputs
            If the received inputs are not lists or have different lengths
            If the received input lists are empty
        """
        # Validate that all expected inputs are present in the received inputs
        for param in expected:
            if param not in received:
                msg = f"LLM evaluator expected input parameter '{param}' but received only {received.keys()}."
                raise ValueError(msg)

        # Validate that all received inputs are lists
        if not all(isinstance(_input, list) for _input in received.values()):
            msg = (
                "LLM evaluator expects all input values to be lists but received "
                f"{[type(_input) for _input in received.values()]}."
            )
            raise ValueError(msg)

        # Validate that all received inputs are of the same length
        inputs = received.values()
        length = len(next(iter(inputs)))
        if not all(len(_input) == length for _input in inputs):
            msg = (
                f"LLM evaluator expects all input lists to have the same length but received {inputs} with lengths "
                f"{[len(_input) for _input in inputs]}."
            )
            raise ValueError(msg)

        # Validate that the received inputs are not empty
        if length == 0:
            msg = f"LLM evaluator expects non-empty input lists but received empty lists for {list(received.keys())}."
            raise ValueError(msg)
