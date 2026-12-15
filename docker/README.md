<p align="center">
  <a href="https://haystack.deepset.ai/"><img src="https://raw.githubusercontent.com/deepset-ai/.github/main/haystack-logo-colored.png" alt="Haystack by deepset"></a>
</p>

[Haystack](https://haystack.deepset.ai/) is an open-source AI orchestration framework for building production-ready LLM applications in Python.

Design modular pipelines and agent workflows with explicit control over retrieval, routing, memory, and generation. Build scalable RAG systems, multimodal applications, semantic search, question answering, and autonomous agents, all in a transparent architecture that lets you experiment, customize deeply, and deploy with confidence.

## Haystack Docker Image

We publish one base image per Haystack release:

- `deepset/haystack:base-v<version>` contains a Python environment with Haystack preinstalled.
  You can use it in the `FROM` instruction of your Dockerfile.

For example, to pull the image for Haystack 3.0.0, run:

```sh
docker pull deepset/haystack:base-v3.0.0
```

## Image Development

Images are built with BuildKit and we use `bake` to orchestrate the process.
To build the base image, run the following command from the `docker/` directory:

```sh
docker buildx bake base
```

You can override variables defined in `docker-bake.hcl` to build custom images.
For example, to build from a specific branch or tag and tag the image as `deepset/haystack:base-custom`, run:

```sh
HAYSTACK_VERSION=v3.0.0 IMAGE_TAG_SUFFIX=custom docker buildx bake base --no-cache
```

### Multi-Platform Builds

Haystack images support multiple architectures. But depending on your operating system and Docker
environment, you might not be able to build all of them locally.

You may encounter the following error when trying to build the image:

```
multiple platforms feature is currently not supported for docker driver. Please switch to a different driver
(eg. “docker buildx create --use”)
```

To get around this, you need to override the `platform` option and limit local builds to the same architecture as
your computer's. For example, on an Apple M1 you can limit the builds to ARM only by invoking `bake` like this:

```sh
docker buildx bake base --set "*.platform=linux/arm64"
```

# License

View [license information](https://github.com/deepset-ai/haystack/blob/main/LICENSE) for
the software contained in this image.

As with all Docker images, these likely also contain other software which may be under
other licenses (such as Bash, etc from the base distribution, along with any direct or
indirect dependencies of the primary software being contained).

As for any pre-built image usage, it is the image user's responsibility to ensure that any
use of this image complies with any relevant licenses for all software contained within.
