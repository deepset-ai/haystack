# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
from unittest.mock import AsyncMock, Mock

import pytest

from haystack import Pipeline
from haystack.components.evaluators import LLMEvaluator
from haystack.components.generators.chat import MockChatGenerator
from haystack.components.generators.chat.openai import OpenAIChatGenerator
from haystack.dataclasses.chat_message import ChatMessage, ToolCall


class TestLLMEvaluator:
    def test_init_default(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
        )
        assert component.instructions == "test-instruction"
        assert component.inputs == [("predicted_answers", list[str])]
        assert component.outputs == ["score"]
        assert component.examples == [
            {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
        ]

        assert isinstance(component._chat_generator, OpenAIChatGenerator)
        assert component._chat_generator.generation_kwargs == {"response_format": {"type": "json_object"}, "seed": 42}

        assert set(component.__haystack_output__._sockets_dict) == {"results", "meta"}  # type: ignore[attr-defined]

    def test_key_resolved_at_warm_up_not_init(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
        )
        with pytest.raises(ValueError, match="None of the .* environment variables are set"):
            component.warm_up()

    def test_init_with_chat_generator(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator(generation_kwargs={"custom_key": "custom_value"})
        component = LLMEvaluator(
            instructions="test-instruction",
            chat_generator=chat_generator,
            inputs=[("predicted_answers", list[str])],
            outputs=["custom_score"],
            examples=[
                {"inputs": {"predicted_answers": "answer 1"}, "outputs": {"custom_score": 1}},
                {"inputs": {"predicted_answers": "answer 2"}, "outputs": {"custom_score": 0}},
            ],
        )

        assert component._chat_generator is chat_generator

    @pytest.mark.parametrize(
        "inputs",
        [
            pytest.param({("predicted_answers", list[str])}, id="set"),
            pytest.param([(list[str], "predicted_answers")], id="non-string-name"),
            pytest.param([list[str]], id="non-tuple"),
            pytest.param({("predicted_answers", str)}, id="set-with-non-list-type"),
            pytest.param([()], id="empty-tuple"),
            pytest.param([("predicted_answers",)], id="missing-type"),
            pytest.param([("predicted_answers", list[str], "extra")], id="extra-element"),
            pytest.param([("predicted_answers", str)], id="str-type"),
            pytest.param([("predicted_answers", dict)], id="dict-type"),
        ],
    )
    def test_init_with_invalid_inputs(self, inputs):
        with pytest.raises(ValueError, match="expects inputs to be a list of tuples"):
            LLMEvaluator(instructions="test-instruction", inputs=inputs, outputs=["score"], examples=[])

    @pytest.mark.parametrize(
        "outputs", [pytest.param("score", id="non-list"), pytest.param([["score"]], id="non-string-element")]
    )
    def test_init_with_invalid_outputs(self, outputs):
        with pytest.raises(ValueError, match="expects outputs to be a list of str"):
            LLMEvaluator(
                instructions="test-instruction", inputs=[("predicted_answers", list[str])], outputs=outputs, examples=[]
            )

    @pytest.mark.parametrize(
        "examples, error_message",
        [
            pytest.param(
                {"inputs": {"predicted_answers": "answer"}, "outputs": {"score": 1}},
                "expects examples to be a list of dictionaries",
                id="non-list",
            ),
            pytest.param(
                [[{"inputs": {"predicted_answers": "answer"}, "outputs": {"score": 1}}]],
                "expects examples to be a list of dictionaries",
                id="non-dict-element",
            ),
            pytest.param(
                [{"wrong_key": {"predicted_answers": "answer"}, "outputs": {"score": 1}}],
                "expects each example to have keys",
                id="wrong-key",
            ),
            pytest.param(
                [{"inputs": [{"predicted_answers": "answer"}], "outputs": [{"score": 1}]}],
                "expects each example to have keys",
                id="non-dict-values",
            ),
            pytest.param(
                [{"inputs": {1: "answer"}, "outputs": {2: 1}}],
                "expects each example to have keys",
                id="non-string-keys",
            ),
        ],
    )
    def test_init_with_invalid_examples(self, examples, error_message):
        with pytest.raises(ValueError, match=error_message):
            LLMEvaluator(
                instructions="test-instruction",
                inputs=[("predicted_answers", list[str])],
                outputs=["score"],
                examples=examples,
            )

    def test_to_dict_default(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator(generation_kwargs={"response_format": {"type": "json_object"}, "seed": 42})

        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
        )
        data = component.to_dict()
        assert data == {
            "type": "haystack.components.evaluators.llm_evaluator.LLMEvaluator",
            "init_parameters": {
                "chat_generator": chat_generator.to_dict(),
                "instructions": "test-instruction",
                "inputs": [["predicted_answers", "list[str]"]],
                "outputs": ["score"],
                "raise_on_failure": True,
                "max_workers": 1,
                "progress_bar": True,
                "examples": [
                    {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
                ],
            },
        }

    def test_to_dict_with_parameters(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator(generation_kwargs={"response_format": {"type": "json_object"}, "seed": 42})

        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["custom_score"],
            raise_on_failure=False,
            examples=[
                {
                    "inputs": {"predicted_answers": "Damn, this is straight outta hell!!!"},
                    "outputs": {"custom_score": 1},
                },
                {
                    "inputs": {"predicted_answers": "Football is the most popular sport."},
                    "outputs": {"custom_score": 0},
                },
            ],
        )
        data = component.to_dict()
        assert data == {
            "type": "haystack.components.evaluators.llm_evaluator.LLMEvaluator",
            "init_parameters": {
                "chat_generator": chat_generator.to_dict(),
                "instructions": "test-instruction",
                "inputs": [["predicted_answers", "list[str]"]],
                "outputs": ["custom_score"],
                "raise_on_failure": False,
                "max_workers": 1,
                "progress_bar": True,
                "examples": [
                    {
                        "inputs": {"predicted_answers": "Damn, this is straight outta hell!!!"},
                        "outputs": {"custom_score": 1},
                    },
                    {
                        "inputs": {"predicted_answers": "Football is the most popular sport."},
                        "outputs": {"custom_score": 0},
                    },
                ],
            },
        }

    def test_from_dict(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator(generation_kwargs={"response_format": {"type": "json_object"}, "seed": 42})

        data = {
            "type": "haystack.components.evaluators.llm_evaluator.LLMEvaluator",
            "init_parameters": {
                "chat_generator": chat_generator.to_dict(),
                "instructions": "test-instruction",
                "inputs": [["predicted_answers", "list[str]"]],
                "outputs": ["score"],
                "examples": [
                    {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
                ],
            },
        }

        component = LLMEvaluator.from_dict(data)
        assert isinstance(component._chat_generator, OpenAIChatGenerator)
        assert component._chat_generator.generation_kwargs == {"response_format": {"type": "json_object"}, "seed": 42}
        assert component.instructions == "test-instruction"
        assert component.inputs == [("predicted_answers", list[str])]
        assert component.outputs == ["score"]
        assert component.examples == [
            {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
        ]

    def test_from_dict_with_max_workers(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
            max_workers=4,
        )

        data = component.to_dict()
        assert data["init_parameters"]["max_workers"] == 4
        restored = LLMEvaluator.from_dict(data)
        assert restored.max_workers == 4

    def test_pipeline_serde(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        pipeline = Pipeline()
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("questions", list[str]), ("predicted_answers", list[list[str]])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
        )
        pipeline.add_component("evaluator", component)
        serialized_pipeline = pipeline.dumps()
        deserialized_pipeline = Pipeline.loads(serialized_pipeline)
        assert deserialized_pipeline == pipeline

    def test_run_with_different_lengths(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("questions", list[str]), ("predicted_answers", list[list[str]])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
        )

        def chat_generator_run(self, *args, **kwargs):
            return {"replies": [ChatMessage.from_assistant('{"score": 0.5}')]}

        monkeypatch.setattr("haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run", chat_generator_run)

        with pytest.raises(ValueError):
            component.run(questions=["What is the capital of Germany?"], predicted_answers=[["Berlin"], ["Paris"]])

        with pytest.raises(ValueError):
            component.run(
                questions=["What is the capital of Germany?", "What is the capital of France?"],
                predicted_answers=[["Berlin"]],
            )

    def test_run_returns_parsed_result(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("questions", list[str]), ("predicted_answers", list[list[str]])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
        )

        def chat_generator_run(self, *args, **kwargs):
            return {"replies": [ChatMessage.from_assistant('{"score": 0.5}')]}

        monkeypatch.setattr("haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run", chat_generator_run)

        results = component.run(questions=["What is the capital of Germany?"], predicted_answers=["Berlin"])
        assert results == {"results": [{"score": 0.5}], "meta": [{}]}

    def test_run_meta_aligned_with_results(self):
        generator = Mock(spec=OpenAIChatGenerator)
        generator.run.side_effect = [
            RuntimeError("Generation failed"),
            {"replies": [ChatMessage.from_assistant('{"score": 0}')]},
            {"replies": [ChatMessage.from_assistant('{"score": 1}', meta={"model": "test"})]},
        ]
        component = LLMEvaluator(
            instructions="Score the answer.",
            inputs=[("answers", list[str])],
            outputs=["score"],
            examples=[],
            chat_generator=generator,
            raise_on_failure=False,
        )

        result = component.run(answers=["a", "b", "c"])

        assert result == {"results": [None, {"score": 0}, {"score": 1}], "meta": [{}, {}, {"model": "test"}]}

    def test_prepare_template(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Damn, this is straight outta hell!!!"}, "outputs": {"score": 1}},
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}},
            ],
        )
        template = component.prepare_template()
        assert (
            template
            == "Instructions:\ntest-instruction\n\nGenerate the response in JSON format with the following keys:"
            '\n["score"]\nConsider the instructions and the examples below to determine those values.\n\n'
            'Examples:\nInputs:\n{"predicted_answers": "Damn, this is straight outta hell!!!"}\nOutputs:'
            '\n{"score": 1}\nInputs:\n{"predicted_answers": "Football is the most popular sport."}\nOutputs:'
            '\n{"score": 0}\n\nInputs:\n{"predicted_answers": {{ predicted_answers }}}\nOutputs:\n'
        )

    def test_prepare_template_keeps_non_ascii_examples_readable(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[{"inputs": {"predicted_answers": "여권용 사진이 필요해요."}, "outputs": {"score": 1}}],
        )
        template = component.prepare_template()
        assert '{"predicted_answers": "여권용 사진이 필요해요."}' in template

    def test_invalid_input_parameters(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
        )
        # None of the expected parameters are received
        with pytest.raises(ValueError):
            component.validate_input_parameters(
                expected={"predicted_answers": list[str]}, received={"questions": list[str]}
            )

        # Only one but not all the expected parameters are received
        with pytest.raises(ValueError):
            component.validate_input_parameters(
                expected={"predicted_answers": list[str], "questions": list[str]}, received={"questions": list[str]}
            )

        # Received inputs are not lists
        with pytest.raises(ValueError):
            component.validate_input_parameters(expected={"questions": list[str]}, received={"questions": str})

        # Received inputs are empty lists
        with pytest.raises(ValueError, match="non-empty input lists"):
            component.validate_input_parameters(expected={"questions": list[str]}, received={"questions": []})

    def test_invalid_outputs(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
        )

        def chat_generator_run(self, *args, **kwargs):
            return {"replies": [ChatMessage.from_assistant('{"score": 1.0}')]}

        monkeypatch.setattr("haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run", chat_generator_run)

        # Test missing key "another_expected_output"
        component.outputs = ["score", "another_expected_output"]
        with pytest.raises(ValueError, match="Missing expected keys"):
            component.run(predicted_answers=["answer"])

        # Test wrong key
        def chat_generator_run_wrong_key(self, *args, **kwargs):
            return {"replies": [ChatMessage.from_assistant('{"wrong_name": 1.0}')]}

        monkeypatch.setattr(
            "haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run", chat_generator_run_wrong_key
        )

        component.outputs = ["score"]
        with pytest.raises(ValueError, match="Missing expected keys"):
            component.run(predicted_answers=["answer"])

    def test_output_invalid_json_raise_on_failure_false(self, monkeypatch, caplog):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
            raise_on_failure=False,
        )

        def chat_generator_run(self, *args, **kwargs):
            return {"replies": [ChatMessage.from_assistant("some_invalid_json_output")]}

        monkeypatch.setattr("haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run", chat_generator_run)

        with caplog.at_level(logging.WARNING):
            result = component.run(predicted_answers=["answer"])
        assert result["results"] == [None]
        assert (
            "LLMEvaluator failed to parse the ChatGenerator response: some_invalid_json_output. "
            "Setting the result for this input to None." in caplog.text
        )
        assert "LLMEvaluator failed for 1 out of 1 inputs. The results for these inputs are None." in caplog.text

    def test_reply_without_text_raise_on_failure_false(self, monkeypatch, caplog):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
            raise_on_failure=False,
        )

        def chat_generator_run(self, *args, **kwargs):
            # for example a refusal or a content filter: the reply has no text
            return {"replies": [ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name="tool", arguments={})])]}

        monkeypatch.setattr("haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run", chat_generator_run)

        with caplog.at_level(logging.WARNING):
            result = component.run(predicted_answers=["answer"])
        assert result["results"] == [None]
        assert "LLMEvaluator failed to parse the ChatGenerator response" in caplog.text

    def test_output_invalid_json_raise_on_failure_true(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
            raise_on_failure=True,
        )

        def chat_generator_run(self, *args, **kwargs):
            return {"replies": [ChatMessage.from_assistant("some_invalid_json_output")]}

        monkeypatch.setattr("haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run", chat_generator_run)

        with pytest.raises(
            ValueError
        ):  # json_utils/LLMEvaluator might raise JSONDecodeError which inherits from ValueError or wrapped
            component.run(predicted_answers=["answer"])


class TestLLMEvaluatorAsync:
    @pytest.mark.asyncio
    async def test_run_async_returns_parsed_result(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("questions", list[str]), ("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {
                    "inputs": {
                        "questions": "What is the value of any non-zero number raised to the power of zero?",
                        "predicted_answers": "Zero",
                    },
                    "outputs": {"score": 0},
                }
            ],
        )

        async def chat_generator_run_async(self, *args, **kwargs):
            return {"replies": [ChatMessage.from_assistant('{"score": 1}')]}

        monkeypatch.setattr(
            "haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run_async", chat_generator_run_async
        )

        results = await component.run_async(
            questions=["What is the perimeter of a circle called?"], predicted_answers=["Circumference"]
        )
        assert results == {"results": [{"score": 1}], "meta": [{}]}

    @pytest.mark.asyncio
    async def test_run_async_meta_aligned_with_results(self):
        generator = Mock(spec=OpenAIChatGenerator)
        generator.run_async.side_effect = [
            RuntimeError("Generation failed"),
            {"replies": [ChatMessage.from_assistant('{"score": 0}')]},
            {"replies": [ChatMessage.from_assistant('{"score": 1}', meta={"model": "test"})]},
        ]
        component = LLMEvaluator(
            instructions="Score the answer.",
            inputs=[("answers", list[str])],
            outputs=["score"],
            examples=[],
            chat_generator=generator,
            raise_on_failure=False,
        )

        result = await component.run_async(answers=["a", "b", "c"])

        assert result == {"results": [None, {"score": 0}, {"score": 1}], "meta": [{}, {}, {"model": "test"}]}

    @pytest.mark.asyncio
    async def test_run_async_fallback_to_thread_with_sync_generator(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

        class SyncOnlyGenerator:
            def run(self, messages):
                return {"replies": [ChatMessage.from_assistant('{"score": 0}')]}

        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("questions", list[str]), ("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {
                    "inputs": {
                        "questions": "What is the top sport?",
                        "predicted_answers": "Football is the most popular sport.",
                    },
                    "outputs": {"score": 1},
                }
            ],
            chat_generator=SyncOnlyGenerator(),
        )

        results = await component.run_async(questions=["question"], predicted_answers=["answer"])
        assert results == {"results": [{"score": 0}], "meta": [{}]}

    @pytest.mark.asyncio
    async def test_run_async_raise_on_failure_false(self, monkeypatch, caplog):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("questions", list[str]), ("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {
                    "inputs": {
                        "questions": "What is the value of any non-zero number raised to the power of zero?",
                        "predicted_answers": "One",
                    },
                    "outputs": {"score": 1},
                }
            ],
            raise_on_failure=False,
        )

        async def chat_generator_run_async(self, *args, **kwargs):
            raise Exception("API error")

        monkeypatch.setattr(
            "haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run_async", chat_generator_run_async
        )

        with caplog.at_level(logging.WARNING):
            result = await component.run_async(questions=["question"], predicted_answers=["answer"])
        assert result["results"] == [None]
        assert "LLMEvaluator failed during chat generation" in caplog.text
        assert "Setting the result for this input to None. Error: API error" in caplog.text
        assert "LLMEvaluator failed for 1 out of 1 inputs. The results for these inputs are None." in caplog.text

    @pytest.mark.asyncio
    async def test_run_async_raise_on_failure_true(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("questions", list[str]), ("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {
                    "inputs": {
                        "questions": "What is the smallest unit of data in a computer?",
                        "predicted_answers": "Bit",
                    },
                    "outputs": {"score": 1},
                }
            ],
        )

        async def chat_generator_run_async(self, *args, **kwargs):
            raise Exception("API error")

        monkeypatch.setattr(
            "haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run_async", chat_generator_run_async
        )

        with pytest.raises(ValueError):
            await component.run_async(questions=["question"], predicted_answers=["answer"])

    def test_init_max_workers_must_be_positive(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        with pytest.raises(ValueError, match="max_workers must be a positive integer"):
            LLMEvaluator(
                instructions="test-instruction",
                inputs=[("predicted_answers", list[str])],
                outputs=["score"],
                examples=[
                    {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
                ],
                max_workers=0,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("max_workers", [1, 3])
    async def test_run_async_bounds_concurrency_and_keeps_order(self, monkeypatch, max_workers):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
            max_workers=max_workers,
        )
        active = 0
        peak = 0

        async def chat_generator_run_async(self, *args, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            index = next(i for i in range(8) if f"answer-{i}" in kwargs["messages"][0].text)
            # Earlier inputs take longer, so the completions arrive in reverse order.
            await asyncio.sleep(0.01 * (8 - index))
            active -= 1
            return {"replies": [ChatMessage.from_assistant(f'{{"score": {index}}}')]}

        monkeypatch.setattr(
            "haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run_async", chat_generator_run_async
        )

        result = await component.run_async(predicted_answers=[f"answer-{i}" for i in range(8)])

        assert peak == max_workers
        assert result["results"] == [{"score": i} for i in range(8)]

    @pytest.mark.asyncio
    async def test_run_async_error_isolation_with_concurrency(self, monkeypatch, caplog):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        component = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
            raise_on_failure=False,
            max_workers=3,
        )

        async def chat_generator_run_async(self, *args, **kwargs):
            index = next(i for i in range(4) if f"answer-{i}" in kwargs["messages"][0].text)
            if index == 2:
                raise Exception("API error")
            return {"replies": [ChatMessage.from_assistant(f'{{"score": {index}}}')]}

        monkeypatch.setattr(
            "haystack.components.evaluators.llm_evaluator.OpenAIChatGenerator.run_async", chat_generator_run_async
        )

        with caplog.at_level(logging.WARNING):
            result = await component.run_async(predicted_answers=[f"answer-{i}" for i in range(4)])

        assert result["results"] == [{"score": 0}, {"score": 1}, None, {"score": 3}]
        assert "LLMEvaluator failed for 1 out of 4 inputs." in caplog.text


class TestComponentLifecycle:
    @staticmethod
    def _make_evaluator(chat_generator):
        return LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[
                {"inputs": {"predicted_answers": "Football is the most popular sport."}, "outputs": {"score": 0}}
            ],
            chat_generator=chat_generator,
        )

    def test_warm_up_delegates_to_chat_generator(self):
        chat_generator = Mock(spec=["run", "warm_up"])
        evaluator = self._make_evaluator(chat_generator)
        evaluator.warm_up()
        chat_generator.warm_up.assert_called_once()

    async def test_warm_up_async_delegates_to_chat_generator(self):
        chat_generator = Mock(spec=["run", "warm_up_async"])
        chat_generator.warm_up_async = AsyncMock()
        evaluator = self._make_evaluator(chat_generator)
        await evaluator.warm_up_async()
        chat_generator.warm_up_async.assert_awaited_once()

    async def test_warm_up_async_falls_back_to_sync_warm_up(self):
        chat_generator = Mock(spec=["run", "warm_up"])
        evaluator = self._make_evaluator(chat_generator)
        await evaluator.warm_up_async()
        chat_generator.warm_up.assert_called_once()

    def test_close_delegates_to_chat_generator(self):
        chat_generator = Mock(spec=["run", "close"])
        evaluator = self._make_evaluator(chat_generator)
        evaluator.close()
        chat_generator.close.assert_called_once()

    async def test_close_async_delegates_to_chat_generator(self):
        chat_generator = Mock(spec=["run", "close_async"])
        chat_generator.close_async = AsyncMock()
        evaluator = self._make_evaluator(chat_generator)
        await evaluator.close_async()
        chat_generator.close_async.assert_awaited_once()

    async def test_close_async_falls_back_to_sync_close(self):
        chat_generator = Mock(spec=["run", "close"])
        evaluator = self._make_evaluator(chat_generator)
        await evaluator.close_async()
        chat_generator.close.assert_called_once()

    async def test_lifecycle_is_safe_when_chat_generator_lacks_methods(self):
        chat_generator = Mock(spec=["run"])
        evaluator = self._make_evaluator(chat_generator)
        evaluator.warm_up()
        await evaluator.warm_up_async()
        evaluator.close()
        await evaluator.close_async()


class TestLLMEvaluatorTracing:
    def test_run_traces_chat_generator_token_usage(self, spying_tracer):
        evaluator = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[{"inputs": {"predicted_answers": "Answer"}, "outputs": {"score": 1}}],
            chat_generator=MockChatGenerator('{"score": 1}'),
        )

        evaluator.run(predicted_answers=["Football is the most popular sport."])

        gen_spans = [s for s in spying_tracer.spans if s.operation_name == "haystack.chat_generator.run"]
        assert len(gen_spans) == 1
        output = gen_spans[0].tags["haystack.component.output"]
        assert output["replies"][0].meta["usage"]["total_tokens"] > 0


class TestLLMEvaluatorTracingAsync:
    @pytest.mark.asyncio
    async def test_run_async_traces_chat_generator_token_usage(self, spying_tracer):
        evaluator = LLMEvaluator(
            instructions="test-instruction",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[{"inputs": {"predicted_answers": "Answer"}, "outputs": {"score": 1}}],
            chat_generator=MockChatGenerator('{"score": 1}'),
        )

        await evaluator.run_async(predicted_answers=["Football is the most popular sport."])

        gen_spans = [s for s in spying_tracer.spans if s.operation_name == "haystack.chat_generator.run"]
        assert len(gen_spans) == 1
        output = gen_spans[0].tags["haystack.component.output"]
        assert output["replies"][0].meta["usage"]["total_tokens"] > 0
