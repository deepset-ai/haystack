---
title: "AIMLAPI"
id: integrations-aimlapi
description: "AIMLAPI integration for Haystack"
slug: "/integrations-aimlapi"
---


## haystack_integrations.components.generators.aimlapi.chat.chat_generator

### AIMLAPIChatGenerator

Bases: <code>OpenAIChatGenerator</code>

Enables text generation using AIMLAPI generative models.

See the [AIMLAPI model database](https://docs.aimlapi.com/api-references/model-database) for supported models.

Users can pass any text generation parameters valid for the AIMLAPI chat completion API
directly to this component using the `generation_kwargs` parameter in `__init__` or the `generation_kwargs`
parameter in `run` method.

Key Features and Compatibility:

- **Primary Compatibility**: Designed to work seamlessly with the AIMLAPI chat completion endpoint.
- **Streaming Support**: Supports streaming responses from the AIMLAPI chat completion endpoint.
- **Customizability**: Supports all parameters supported by the AIMLAPI chat completion endpoint.

This component uses the ChatMessage format for structuring both input and output,
ensuring coherent and contextually relevant responses in chat-based text generation scenarios.
Details on the ChatMessage format can be found in the
[Haystack docs](https://docs.haystack.deepset.ai/docs/chatmessage)

For more details on the parameters supported by the AIMLAPI API, refer to the
AIMLAPI documentation.

### Usage example

```python
from haystack_integrations.components.generators.aimlapi import AIMLAPIChatGenerator
from haystack.dataclasses import ChatMessage

messages = [ChatMessage.from_user("What's Natural Language Processing?")]

client = AIMLAPIChatGenerator(model="openai/gpt-6.1-sol")
response = client.run(messages)
print(response)

>>{'replies': [ChatMessage(_role=<ChatRole.ASSISTANT: 'assistant'>,
>>_content=[TextContent(text='**Natural Language Processing (NLP)** is a branch of artificial intelligence
>>that helps computers work with human language—both written and spoken. ...')], _name=None,
>>_meta={'model': 'gpt-6.1-sol', 'index': 0, 'finish_reason': 'stop',
>>'usage': {'prompt_tokens': 11, 'completion_tokens': 183, 'total_tokens': 194}})]}
```

#### __init__

```python
__init__(
    *,
    api_key: Secret = Secret.from_env_var("AIMLAPI_API_KEY"),
    model: str = "openai/gpt-6.1-sol",
    streaming_callback: StreamingCallbackT | None = None,
    api_base_url: str | None = "https://api.aimlapi.com/v1",
    generation_kwargs: dict[str, Any] | None = None,
    tools: ToolsType | None = None,
    timeout: float | None = None,
    extra_headers: dict[str, Any] | None = None,
    max_retries: int | None = None,
    http_client_kwargs: dict[str, Any] | None = None
) -> None
```

Creates an instance of AIMLAPIChatGenerator.

Unless specified otherwise, the default model is `openai/gpt-6.1-sol`.

**Parameters:**

- **api_key** (<code>Secret</code>) – The AIMLAPI API key.
- **model** (<code>str</code>) – The name of the AIMLAPI chat completion model to use.
- **streaming_callback** (<code>StreamingCallbackT | None</code>) – A callback function that is called when a new token is received from the stream.
  The callback function accepts StreamingChunk as an argument.
- **api_base_url** (<code>str | None</code>) – The AIMLAPI API Base url.
  For more details, see AIMLAPI documentation.
- **generation_kwargs** (<code>dict\[str, Any\] | None</code>) – Other parameters to use for the model. These parameters are all sent directly to
  the AIMLAPI endpoint. See AIMLAPI API docs for more details.
  Some of the supported parameters:
- `max_tokens`: The maximum number of tokens the output text can have.
- `temperature`: What sampling temperature to use. Higher values mean the model will take more risks.
  Try 0.9 for more creative applications and 0 (argmax sampling) for ones with a well-defined answer.
- `top_p`: An alternative to sampling with temperature, called nucleus sampling, where the model
  considers the results of the tokens with top_p probability mass. So 0.1 means only the tokens
  comprising the top 10% probability mass are considered.
- `stream`: Whether to stream back partial progress. If set, tokens will be sent as data-only server-sent
  events as they become available, with the stream terminated by a data: [DONE] message.
- `safe_prompt`: Whether to inject a safety prompt before all conversations.
- `random_seed`: The seed to use for random sampling.
- **tools** (<code>ToolsType | None</code>) – A list of tools or a Toolset for which the model can prepare calls. This parameter can accept either a
  list of `Tool` objects or a `Toolset` instance.
- **timeout** (<code>float | None</code>) – The timeout for the AIMLAPI API call.
- **extra_headers** (<code>dict\[str, Any\] | None</code>) – Additional HTTP headers to include in requests to the AIMLAPI API.
- **max_retries** (<code>int | None</code>) – Maximum number of retries to contact AIMLAPI after an internal error.
  If not set, it defaults to either the `AIMLAPI_MAX_RETRIES` environment variable, or set to 5.
- **http_client_kwargs** (<code>dict\[str, Any\] | None</code>) – A dictionary of keyword arguments to configure a custom `httpx.Client`or `httpx.AsyncClient`.
  For more information, see the [HTTPX documentation](https://www.python-httpx.org/api/#client).

#### to_dict

```python
to_dict() -> dict[str, Any]
```

Serialize this component to a dictionary.

**Returns:**

- <code>dict\[str, Any\]</code> – The serialized component as a dictionary.
