# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0


import copy
import json

import pytest

from haystack.components.agents import Agent
from haystack.components.evaluators import ContextRelevanceEvaluator, FaithfulnessEvaluator, LLMEvaluator
from haystack.components.extractors import LLMMetadataExtractor
from haystack.components.extractors.image import LLMDocumentContentExtractor
from haystack.components.generators.chat import FallbackChatGenerator, LLM, MockChatGenerator
from haystack.components.generators.chat.openai import OpenAIChatGenerator
from haystack.components.query import QueryExpander
from haystack.components.rankers import LLMRanker
from haystack.components.routers import LLMMessagesRouter
from haystack.core.errors import DeserializationError
from haystack.utils.deserialization import deserialize_component_inplace


class ChatGeneratorWithoutFromDict:
    def to_dict(self):
        return {"type": "test_deserialization.ChatGeneratorWithoutFromDict"}


class TestDeserializeComponentInplace:
    def test_deserialize_component_inplace(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
        chat_generator = OpenAIChatGenerator()
        data = {"chat_generator": chat_generator.to_dict()}
        deserialize_component_inplace(data)
        assert isinstance(data["chat_generator"], OpenAIChatGenerator)
        assert data["chat_generator"].to_dict() == chat_generator.to_dict()

    def test_missing_key(self):
        data = {"some_key": "some_value"}
        with pytest.raises(DeserializationError):
            deserialize_component_inplace(data)

    def test_component_is_not_a_dict(self):
        data = {"chat_generator": "not_a_dict"}
        with pytest.raises(DeserializationError):
            deserialize_component_inplace(data)

    def test_type_key_missing(self):
        data = {"chat_generator": {"some_key": "some_value"}}
        with pytest.raises(DeserializationError):
            deserialize_component_inplace(data)

    def test_class_not_correctly_imported(self):
        data = {"chat_generator": {"type": "invalid.module.InvalidClass"}}
        with pytest.raises(DeserializationError):
            deserialize_component_inplace(data)

    def test_component_no_from_dict_method(self):
        chat_generator = ChatGeneratorWithoutFromDict()
        data = {"chat_generator": chat_generator.to_dict()}
        deserialize_component_inplace(data)
        assert isinstance(data["chat_generator"], ChatGeneratorWithoutFromDict)


@pytest.mark.parametrize(
    "make_component",
    [
        lambda: Agent(chat_generator=MockChatGenerator()),
        lambda: ContextRelevanceEvaluator(chat_generator=MockChatGenerator()),
        lambda: FaithfulnessEvaluator(chat_generator=MockChatGenerator()),
        lambda: LLMEvaluator(
            instructions="Score the answer.",
            inputs=[("predicted_answers", list[str])],
            outputs=["score"],
            examples=[{"inputs": {"predicted_answers": "Answer"}, "outputs": {"score": 1}}],
            chat_generator=MockChatGenerator(),
        ),
        lambda: LLMMetadataExtractor(
            prompt="Extract metadata from {{ document.content }}", chat_generator=MockChatGenerator()
        ),
        lambda: LLMDocumentContentExtractor(chat_generator=MockChatGenerator()),
        lambda: FallbackChatGenerator(chat_generators=[MockChatGenerator()]),
        lambda: LLM(chat_generator=MockChatGenerator()),
        lambda: QueryExpander(chat_generator=MockChatGenerator()),
        lambda: LLMRanker(chat_generator=MockChatGenerator()),
        lambda: LLMMessagesRouter(
            chat_generator=MockChatGenerator(), output_names=["positive"], output_patterns=["positive"]
        ),
    ],
    ids=[
        "Agent",
        "ContextRelevanceEvaluator",
        "FaithfulnessEvaluator",
        "LLMEvaluator",
        "LLMMetadataExtractor",
        "LLMDocumentContentExtractor",
        "FallbackChatGenerator",
        "LLM",
        "QueryExpander",
        "LLMRanker",
        "LLMMessagesRouter",
    ],
)
def test_from_dict_does_not_mutate_caller_data(make_component):
    component = make_component()
    data = component.to_dict()
    snapshot = copy.deepcopy(data)

    restored = type(component).from_dict(data)

    assert isinstance(restored, type(component))
    assert data == snapshot
    json.dumps(data)

    restored_again = type(component).from_dict(data)

    assert isinstance(restored_again, type(component))
    assert data == snapshot
