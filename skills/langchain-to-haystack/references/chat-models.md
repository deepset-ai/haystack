# Chat models: from a LangChain model to a Haystack ChatGenerator

Use this in step 3, when you build the model of the agent, and for the model check after the stop of step 2.
Checked against Haystack 3.6 and LangChain 1.5.

## Contents

- The table: which ChatGenerator, package and key for each LangChain model class
- Carrying over the settings: model ID, sampling settings, timeout, key, a parameter that the model refuses
- Is the model still there? The check for a retired model, after the stop of step 2

## The table

The old code names its model as a class, such as `ChatOpenAI(model="gpt-5.4-mini")`, or as a string
`"<prefix>:<model ID>"` that goes to `init_chat_model(...)` or to `create_agent(model=...)`.

The ChatGenerators of the first two rows come from `haystack.components.generators.chat` and need no extra package.
The others come from `haystack_integrations.components.generators.<folder>`.

| LangChain class | Prefix | Haystack ChatGenerator | Folder | Package | Key is read from |
|---|---|---|---|---|---|
| `ChatOpenAI` | `openai` | `OpenAIChatGenerator` | | `haystack-ai` | `OPENAI_API_KEY` |
| `AzureChatOpenAI` | `azure_openai` | `AzureOpenAIChatGenerator` | | `haystack-ai` | `AZURE_OPENAI_API_KEY` |
| `ChatAnthropic` | `anthropic` | `AnthropicChatGenerator` | `anthropic` | `anthropic-haystack` | `ANTHROPIC_API_KEY` |
| `ChatBedrockConverse`, `ChatBedrock` | `bedrock_converse`, `bedrock` | `AmazonBedrockChatGenerator` | `amazon_bedrock` | `amazon-bedrock-haystack` | the AWS variables |
| `ChatGoogleGenerativeAI` | `google_genai` | `GoogleGenAIChatGenerator` | `google_genai` | `google-genai-haystack` | `GOOGLE_API_KEY` or `GEMINI_API_KEY` |
| `ChatMistralAI` | `mistralai` | `MistralChatGenerator` | `mistral` | `mistral-haystack` | `MISTRAL_API_KEY` |
| `ChatCohere` | `cohere` | `CohereChatGenerator` | `cohere` | `cohere-haystack` | `COHERE_API_KEY` |
| `ChatOllama` | `ollama` | `OllamaChatGenerator` | `ollama` | `ollama-haystack` | no key, it takes a `url` |
| `ChatOpenRouter` | `openrouter` | `OpenRouterChatGenerator` | `openrouter` | `openrouter-haystack` | `OPENROUTER_API_KEY` |
| `ChatNVIDIA` | `nvidia` | `NvidiaChatGenerator` | `nvidia` | `nvidia-haystack` | `NVIDIA_API_KEY` |
| `ChatTogether` | `together` | `TogetherAIChatGenerator` | `togetherai` | `togetherai-haystack` | `TOGETHER_API_KEY` |
| `ChatPerplexity` | `perplexity` | `PerplexityChatGenerator` | `perplexity` | `perplexity-haystack` | `PERPLEXITY_API_KEY` |
| `ChatWatsonx` | `ibm` | `WatsonxChatGenerator` | `watsonx` | `watsonx-haystack` | `WATSONX_API_KEY` and `WATSONX_PROJECT_ID` |
| `ChatHuggingFace` | `huggingface` | `HuggingFaceAPIChatGenerator` | `huggingface_api` | `huggingface-api-haystack` | `HF_API_TOKEN` or `HF_TOKEN` |
| `ChatLiteLLM` | `litellm` | `LiteLLMChatGenerator` | `litellm` | `litellm-haystack` | the variable of the provider behind it |

Not in the table:

- **`ChatOpenAI` on the Responses API:** use `OpenAIResponsesChatGenerator` from
  `haystack.components.generators.chat`. `ChatOpenAI` uses that API when it has `use_responses_api=True`, and on its
  own for some models and options, such as OpenAI's built-in tools. A plain model with function tools uses the Chat
  Completions API, which is `OpenAIChatGenerator`. To tell for the model of the old code, read
  `_use_responses_api` in the installed `langchain_openai`. The same holds for `AzureChatOpenAI`: on the Responses
  API it becomes `AzureOpenAIResponsesChatGenerator`.
- **A provider whose API works like OpenAI's** (`ChatGroq`, `ChatXAI`, `ChatDeepSeek`, `ChatFireworks`): use
  `OpenAIChatGenerator(model=..., api_base_url="<URL from the docs of the provider>",
  api_key=Secret.from_env_var("<variable that the old class reads>"))`. Always pass `api_key` here. Without it,
  `OpenAIChatGenerator` reads `OPENAI_API_KEY`.
- **`ChatVertexAI`**, and anything else: look it up in the Haystack docs. If you find no ChatGenerator for it, don't
  pick a similar model yourself. Ask the user.

## Carrying over the settings

```python
# before
model = ChatOpenAI(model="gpt-5.4-mini", temperature=0, timeout=30, max_retries=2, api_key=os.environ["TEAM_KEY"])
```

```python
# after
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.utils import Secret

chat_generator = OpenAIChatGenerator(
    model="gpt-5.4-mini",
    generation_kwargs={"temperature": 0},
    timeout=30,
    max_retries=2,
    api_key=Secret.from_env_var("TEAM_KEY"),
)
```

- **Model ID:** keep the exact ID of the old code. It goes into `model=`. For `AzureOpenAIChatGenerator` the name of
  the deployment goes into `azure_deployment=`.
- **Sampling settings** such as `temperature`, `top_p` or a token limit go into `generation_kwargs`. The names are
  the ones of the provider's API, and they differ between providers. Look them up.
- **`model_kwargs={...}`** of an old `ChatOpenAI`, such as `{"seed": 0}`, goes into `generation_kwargs` too.
- **`timeout` and `max_retries`** are arguments of `OpenAIChatGenerator`. For another ChatGenerator, look them up.
- **The key:** leave `api_key` out when the old code reads the key from the variable in the column "Key is read
  from". If it reads another variable, pass `Secret.from_env_var("<name>")`. Never write the key itself.
- **A missing key** shows later than in LangChain. `ChatOpenAI` fails when it is built, which is often at import.
  `OpenAIChatGenerator` fails at the first run, or at `agent.warm_up()`. If the old code relies on the early
  failure, for example because the runs sit inside a retry that hides errors, call `agent.warm_up()` right after
  you build the agent.
- **A setting the old code doesn't set:** don't set it either. The defaults of the two libraries differ, though. For
  OpenAI, Haystack waits 30 seconds and retries 5 times, where LangChain sets no time limit and retries twice.
  Say this in the report under "Left for you".
- **A response format together with tools:** `OpenAIChatGenerator` then needs `tools_strict=True`, see "Structured
  output" in `concept-mapping.md`.
- **A parameter that the model refuses:** a newer model can refuse a parameter of the old code, such as
  `temperature`, `seed` or `stop`. Only a real call shows it: the call fails with the status 400 and names the
  parameter, for OpenAI as `BadRequestError`. Don't drop the parameter on your own. Tell the user which one the
  model refuses, and ask whether to leave it out or what to do in its place. If the parameter is part of a
  technical decision of the spec, write the answer into the spec.

## Is the model still there?

Old projects often name a model that its provider has retired. Do this check right after the stop of step 2, and
only if the user said yes to it. It makes one small paid call per model.

```python
# a throwaway script, with the model class, the model ID and the parameters of the old code
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-3.5-turbo", temperature=0, timeout=60, max_retries=0)
print(model.invoke("Reply with OK.").content)
```

- **Only a call shows it.** A provider can still have a model in its list of models and no longer serve it.
- **Build the model as the old code does,** in the environment of the old code, so that nothing new has to be
  installed. Add a time limit of 60 seconds and no retries, so that the check can't hang. Look up the names of
  these two arguments in the installed package.
- **Check every model ID once,** also the one of an embedding model.
- **The model answers:** go on with step 3.
- **The provider says that the model doesn't exist,** with the status 404, for OpenAI as `NotFoundError`: the
  model is gone. Add an open question to the spec: which model takes its place? As the default, take the
  replacement that the provider names for it, for example on its page of retired models. If you find none, say so
  in the question, and take the current model of the same family and size as the default. Then stop again. The
  spec is not approved while a question is open.
- **The provider refuses a parameter:** see "A parameter that the model refuses" above.
- **The user said no, or the key is not set:** don't check. Say in the report that nobody checked whether the
  models still answer.
