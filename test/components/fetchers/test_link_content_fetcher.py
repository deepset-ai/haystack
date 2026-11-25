# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from tenacity import wait_none

from haystack.components.fetchers.link_content import (
    DEFAULT_USER_AGENT,
    LinkContentFetcher,
    _binary_content_handler,
    _text_content_handler,
)

HTML_URL = "https://docs.haystack.deepset.ai/docs/intro"
TEXT_URL = "https://raw.githubusercontent.com/deepset-ai/haystack/main/README.md"
PDF_URL = "https://raw.githubusercontent.com/deepset-ai/haystack/b5987a6d8d0714eb2f3011183ab40093d2e4a41a/e2e/samples/pipelines/sample_pdf_1.pdf"


@pytest.fixture
def mock_get_link_text_content():
    with patch("haystack.components.fetchers.link_content.httpx.Client.get") as mock_get:
        mock_response = Mock(status_code=200, text="Example test response", headers={"Content-Type": "text/plain"})
        mock_get.return_value = mock_response
        yield mock_get


@pytest.fixture
def mock_get_link_content(test_files_path):
    with patch("haystack.components.fetchers.link_content.httpx.Client.get") as mock_get:
        with open(test_files_path / "pdf" / "sample_pdf_1.pdf", "rb") as f1:
            file_bytes = f1.read()
        mock_response = Mock(status_code=200, content=file_bytes, headers={"Content-Type": "application/pdf"})
        mock_get.return_value = mock_response
        yield mock_get


class _SlowTextHandler(BaseHTTPRequestHandler):
    """Answers every GET with ``ok`` after a fixed delay, so requests overlap in the connection pool."""

    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        time.sleep(cast(_SlowTextServer, self.server).delay)
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, message_format: str, *args: object) -> None:
        """Silence per-request logging."""


class _SlowTextServer(ThreadingHTTPServer):
    """Local HTTP server used to exercise the real httpx connection pool without network access."""

    # The stdlib default listen backlog is 5, which refuses simultaneous connections from a
    # fan-out test before the httpx pool ever gets a say.
    request_queue_size = 128

    def __init__(self, delay: float) -> None:
        super().__init__(("127.0.0.1", 0), _SlowTextHandler)
        self.delay = delay

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@pytest.fixture
def slow_text_server():
    server = _SlowTextServer(delay=0.4)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


class TestLinkContentFetcher:
    def test_init(self):
        """Test initialization with default parameters"""
        fetcher = LinkContentFetcher()
        assert fetcher.raise_on_failure is True
        assert fetcher.user_agents == [DEFAULT_USER_AGENT]
        assert fetcher.retry_attempts == 2
        assert fetcher.timeout == 3
        assert fetcher.http2 is False
        assert isinstance(fetcher.client_kwargs, dict)
        assert fetcher.handlers == {
            "text/*": _text_content_handler,
            "text/html": _binary_content_handler,
            "application/json": _text_content_handler,
            "application/*": _binary_content_handler,
            "image/*": _binary_content_handler,
            "audio/*": _binary_content_handler,
            "video/*": _binary_content_handler,
        }
        assert hasattr(fetcher, "_get_response")
        assert fetcher._client is None
        assert fetcher._async_client is None

    def test_init_with_params(self):
        """Test initialization with custom parameters"""
        fetcher = LinkContentFetcher(
            raise_on_failure=False,
            user_agents=["test"],
            retry_attempts=1,
            timeout=2,
            http2=True,
            client_kwargs={"verify": False},
        )
        assert fetcher.raise_on_failure is False
        assert fetcher.user_agents == ["test"]
        assert fetcher.retry_attempts == 1
        assert fetcher.timeout == 2
        assert fetcher.http2 is True
        assert "verify" in fetcher.client_kwargs
        assert fetcher.client_kwargs["verify"] is False

    def test_init_does_not_mutate_client_kwargs(self):
        client_kwargs = {"headers": {"X-Request-ID": "example"}}

        fetcher = LinkContentFetcher(timeout=10, client_kwargs=client_kwargs)

        assert client_kwargs == {"headers": {"X-Request-ID": "example"}}
        assert fetcher.client_kwargs == {
            "headers": {"X-Request-ID": "example"},
            "timeout": 10,
            "follow_redirects": True,
        }

    def test_run_text(self):
        """Test fetching text content"""
        correct_response = b"Example test response"
        with patch("haystack.components.fetchers.link_content.httpx.Client.get") as mock_get:
            mock_response = Mock(status_code=200, text="Example test response", headers={"Content-Type": "text/plain"})
            mock_get.return_value = mock_response
            fetcher = LinkContentFetcher()
            streams = fetcher.run(urls=["https://www.example.com"])["streams"]
            first_stream = streams[0]
            assert first_stream.data == correct_response
            assert first_stream.meta["content_type"] == "text/plain"
            assert first_stream.mime_type == "text/plain"

    def test_run_html(self):
        """Test fetching HTML content"""
        correct_response = b"<h1>Example test response</h1>"
        with patch("haystack.components.fetchers.link_content.httpx.Client.get") as mock_get:
            mock_response = Mock(
                status_code=200, content=b"<h1>Example test response</h1>", headers={"Content-Type": "text/html"}
            )
            mock_get.return_value = mock_response
            fetcher = LinkContentFetcher()
            streams = fetcher.run(urls=["https://www.example.com"])["streams"]
            first_stream = streams[0]
            assert first_stream.data == correct_response
            assert first_stream.meta["content_type"] == "text/html"
            assert first_stream.mime_type == "text/html"

    def test_run_binary(self, test_files_path):
        """Test fetching binary content"""
        with open(test_files_path / "pdf" / "sample_pdf_1.pdf", "rb") as f1:
            file_bytes = f1.read()
        with patch("haystack.components.fetchers.link_content.httpx.Client.get") as mock_get:
            mock_response = Mock(status_code=200, content=file_bytes, headers={"Content-Type": "application/pdf"})
            mock_get.return_value = mock_response
            fetcher = LinkContentFetcher()
            streams = fetcher.run(urls=["https://www.example.com"])["streams"]
            first_stream = streams[0]
            assert first_stream.data == file_bytes
            assert first_stream.meta["content_type"] == "application/pdf"
            assert first_stream.mime_type == "application/pdf"

    @pytest.mark.parametrize(
        ("header", "expected_content_type"),
        [
            ("Application/PDF", "application/pdf"),
            ("APPLICATION/PDF; charset=binary", "application/pdf"),
            (" application/pdf ; charset=binary", "application/pdf"),
        ],
    )
    def test_run_binary_content_type_is_case_insensitive(self, test_files_path, header, expected_content_type):
        with open(test_files_path / "pdf" / "sample_pdf_1.pdf", "rb") as f1:
            file_bytes = f1.read()
        with patch("haystack.components.fetchers.link_content.httpx.Client.get") as mock_get:
            # `text` would only be used by the text handler and must not end up in the stream
            mock_response = Mock(
                status_code=200, content=file_bytes, text="corrupted", headers={"Content-Type": header}
            )
            mock_get.return_value = mock_response
            fetcher = LinkContentFetcher()
            streams = fetcher.run(urls=["https://www.example.com"])["streams"]
            first_stream = streams[0]
            assert first_stream.data == file_bytes
            assert first_stream.meta["content_type"] == expected_content_type
            assert first_stream.mime_type == expected_content_type

    def test_run_bad_request_no_exception(self):
        """Test behavior when a request results in an error status code"""
        empty_byte_stream = b""
        fetcher = LinkContentFetcher(raise_on_failure=False, retry_attempts=0)
        mock_response = Mock(status_code=403)
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "403 Client Error", request=Mock(), response=mock_response
        )

        with patch("haystack.components.fetchers.link_content.httpx.Client.get") as mock_get:
            mock_get.return_value = mock_response
            streams = fetcher.run(urls=["https://www.example.com"])["streams"]

        # empty byte stream is returned because raise_on_failure is False
        assert len(streams) == 1
        first_stream = streams[0]
        assert first_stream.data == empty_byte_stream
        assert first_stream.meta["content_type"] == "text/html"
        assert first_stream.mime_type == "text/html"

    def test_bad_request_exception_raised(self):
        """
        This test is to ensure that the fetcher raises an exception when a single bad request is made and it is
        configured to do so.
        """
        fetcher = LinkContentFetcher(raise_on_failure=True, retry_attempts=0)

        mock_response = Mock(status_code=403)
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "403 Client Error", request=Mock(), response=mock_response
        )

        with patch("haystack.components.fetchers.link_content.httpx.Client.get") as mock_get:
            mock_get.return_value = mock_response
            with pytest.raises(httpx.HTTPStatusError):
                fetcher.run(["https://non_existent_website_dot.com/"])

    def test_run_retries_once_when_retry_attempts_is_one(self):
        url = "https://www.example.com"
        successful_response = Mock(status_code=200, text="Success", headers={"Content-Type": "text/plain"})

        with patch("haystack.components.fetchers.link_content.httpx.Client") as client_mock:
            client = client_mock.return_value
            client.headers = {}
            client.get.side_effect = [
                httpx.RequestError("transient failure", request=httpx.Request("GET", url)),
                successful_response,
            ]

            fetcher = LinkContentFetcher(retry_attempts=1)
            with patch("haystack.components.fetchers.link_content.wait_exponential", return_value=wait_none()):
                streams = fetcher.run(urls=[url])["streams"]

        assert streams[0].data == successful_response.text.encode()
        assert client.get.call_count == 2

    def test_request_headers_merging_and_ua_override(self):
        # Patch the Client class to control the instance created by LinkContentFetcher
        with patch("haystack.components.fetchers.link_content.httpx.Client") as ClientMock:
            client = ClientMock.return_value
            client.headers = {}  # base headers used in the merge
            mock_response = Mock(status_code=200, text="OK", headers={"Content-Type": "text/plain"})
            client.get.return_value = mock_response

            fetcher = LinkContentFetcher(
                user_agents=["ua-sync-1", "ua-sync-2"],
                request_headers={
                    "Accept-Language": "fr-FR",
                    "X-Test": "1",
                    "User-Agent": "will-be-overridden",  # rotating UA must override this
                },
            )

            _ = fetcher.run(urls=["https://example.com"])["streams"]

            client.get.assert_called_once()
            sent_headers = client.get.call_args.kwargs["headers"]
            assert sent_headers["X-Test"] == "1"
            assert sent_headers["Accept-Language"] == "fr-FR"
            assert sent_headers["User-Agent"] == "ua-sync-1"  # rotating UA wins

    def test_user_agent_rotation_is_independent_per_url(self):
        """
        Every URL in a `run` call retries on its own, so every URL must walk its own user agent list.

        The rotation cursor used to live on the component, and `run` fetches the URLs concurrently, so the
        cursor was advanced and reset by whichever fetches happened to be in flight at the same time.
        """
        urls = [f"https://example.com/{i}" for i in range(8)]
        user_agents = [f"ua-{i}" for i in range(4)]

        attempts: dict[str, int] = {}
        user_agent_on_success: dict[str, str] = {}
        lock = threading.Lock()

        def fake_get(url, headers=None, **kwargs):
            with lock:
                attempt = attempts.get(url, 0)
                attempts[url] = attempt + 1
            if attempt == 0:
                # Every URL fails once, so every URL rotates once.
                raise httpx.RequestError("simulated transient failure", request=httpx.Request("GET", url))
            with lock:
                user_agent_on_success[url] = headers["User-Agent"]
            return Mock(status_code=200, text="OK", headers={"Content-Type": "text/plain"})

        with patch("haystack.components.fetchers.link_content.httpx.Client") as ClientMock:
            client = ClientMock.return_value
            client.headers = {}
            client.get.side_effect = fake_get

            fetcher = LinkContentFetcher(user_agents=user_agents, retry_attempts=3, raise_on_failure=False)
            with patch("haystack.components.fetchers.link_content.wait_exponential", return_value=wait_none()):
                fetcher.run(urls=urls)

        # Each URL failed once and succeeded on its first retry, so each one sends the second user agent.
        assert user_agent_on_success == dict.fromkeys(urls, user_agents[1])

    @pytest.mark.parametrize("content_type", ["font/woff", "multipart/form-data", ""])
    def test_resolve_handler_falls_back_to_text_handler_without_mutating_handlers(self, content_type):
        fetcher = LinkContentFetcher()
        registered = dict(fetcher.handlers)

        assert fetcher._resolve_handler(content_type) is _text_content_handler
        assert fetcher.handlers == registered


class TestComponentLifecycle:
    def test_clients_are_none_after_init(self):
        fetcher = LinkContentFetcher()
        assert fetcher._client is None
        assert fetcher._async_client is None

    def test_sync_lifecycle(self):
        client_instance = Mock()
        with patch(
            "haystack.components.fetchers.link_content.httpx.Client", return_value=client_instance
        ) as ClientMock:
            fetcher = LinkContentFetcher()

            fetcher.warm_up()
            assert fetcher._client is client_instance
            assert fetcher._async_client is None
            ClientMock.assert_called_once()

            fetcher.close()
            client_instance.close.assert_called_once()
            assert fetcher._client is None

    def test_warm_up_is_idempotent(self):
        with patch("haystack.components.fetchers.link_content.httpx.Client") as ClientMock:
            fetcher = LinkContentFetcher()
            fetcher.warm_up()
            fetcher.warm_up()
            ClientMock.assert_called_once()

    @pytest.mark.asyncio
    async def test_async_lifecycle(self):
        async_client_instance = Mock()
        async_client_instance.aclose = AsyncMock()
        with patch(
            "haystack.components.fetchers.link_content.httpx.AsyncClient", return_value=async_client_instance
        ) as AsyncClientMock:
            fetcher = LinkContentFetcher()

            await fetcher.warm_up_async()
            assert fetcher._async_client is async_client_instance
            assert fetcher._client is None
            AsyncClientMock.assert_called_once()

            await fetcher.close_async()
            async_client_instance.aclose.assert_awaited_once()
            assert fetcher._async_client is None

    @pytest.mark.asyncio
    async def test_warm_up_async_is_idempotent(self):
        with patch("haystack.components.fetchers.link_content.httpx.AsyncClient") as AsyncClientMock:
            fetcher = LinkContentFetcher()
            await fetcher.warm_up_async()
            await fetcher.warm_up_async()
            AsyncClientMock.assert_called_once()

    @pytest.mark.asyncio
    async def test_close_is_safe_without_warm_up(self):
        fetcher = LinkContentFetcher()
        fetcher.close()
        await fetcher.close_async()
        assert fetcher._client is None
        assert fetcher._async_client is None

    @pytest.mark.asyncio
    async def test_close_and_close_async_are_independent(self):
        client_instance = Mock()
        async_client_instance = Mock()
        async_client_instance.aclose = AsyncMock()
        with (
            patch("haystack.components.fetchers.link_content.httpx.Client", return_value=client_instance),
            patch("haystack.components.fetchers.link_content.httpx.AsyncClient", return_value=async_client_instance),
        ):
            fetcher = LinkContentFetcher()
            fetcher.warm_up()
            await fetcher.warm_up_async()

            fetcher.close()
            assert fetcher._client is None
            assert fetcher._async_client is async_client_instance
            async_client_instance.aclose.assert_not_awaited()

            await fetcher.close_async()
            assert fetcher._async_client is None
            client_instance.close.assert_called_once()

    def test_run_self_heals(self):
        with patch("haystack.components.fetchers.link_content.httpx.Client.get") as mock_get:
            mock_response = Mock(status_code=200, text="ok", headers={"Content-Type": "text/plain"})
            mock_get.return_value = mock_response
            fetcher = LinkContentFetcher()
            fetcher.run(urls=["https://www.example.com"])
            assert fetcher._client is not None

    @pytest.mark.asyncio
    async def test_run_async_self_heals(self):
        with patch("haystack.components.fetchers.link_content.httpx.AsyncClient.get") as mock_get:
            mock_response = Mock(status_code=200, text="ok", headers={"Content-Type": "text/plain"})
            mock_get.return_value = mock_response
            fetcher = LinkContentFetcher()
            await fetcher.run_async(urls=["https://www.example.com"])
            assert fetcher._async_client is not None


@pytest.mark.flaky(reruns=3, reruns_delay=5)
@pytest.mark.integration
class TestLinkContentFetcherIntegration:
    def test_link_content_fetcher_html(self):
        """
        Test fetching HTML content from a real URL.
        """
        fetcher = LinkContentFetcher()
        streams = fetcher.run([HTML_URL])["streams"]
        first_stream = streams[0]
        assert "Haystack" in first_stream.data.decode("utf-8")
        assert first_stream.meta["content_type"] == "text/html"
        assert "url" in first_stream.meta and first_stream.meta["url"] == HTML_URL
        assert first_stream.mime_type == "text/html"

    def test_link_content_fetcher_text(self):
        """
        Test fetching text content from a real URL.
        """
        fetcher = LinkContentFetcher()
        streams = fetcher.run([TEXT_URL])["streams"]
        first_stream = streams[0]
        assert "Haystack" in first_stream.data.decode("utf-8")
        assert first_stream.meta["content_type"] == "text/plain"
        assert "url" in first_stream.meta and first_stream.meta["url"] == TEXT_URL
        assert first_stream.mime_type == "text/plain"

    def test_link_content_fetcher_multiple_different_content_types(self):
        """
        This test is to ensure that the fetcher can handle a list of URLs that contain different content types.
        """
        fetcher = LinkContentFetcher()
        streams = fetcher.run([PDF_URL, HTML_URL])["streams"]
        assert len(streams) == 2
        for stream in streams:
            assert stream.meta["content_type"] in ("text/html", "application/pdf", "application/octet-stream")
            if stream.meta["content_type"] == "text/html":
                assert "Haystack" in stream.data.decode("utf-8")
                assert stream.mime_type == "text/html"
            elif stream.meta["content_type"] == "application/pdf":
                assert len(stream.data) > 0
                assert stream.mime_type == "application/pdf"

    def test_link_content_fetcher_multiple_html_streams(self):
        """
        This test is to ensure that the fetcher can handle a list of URLs that contain different content types,
        and that we have two html streams.
        """

        fetcher = LinkContentFetcher()
        streams = fetcher.run([PDF_URL, HTML_URL, "https://google.com"])["streams"]
        assert len(streams) == 3
        for stream in streams:
            assert stream.meta["content_type"] in ("text/html", "application/pdf", "application/octet-stream")
            if stream.meta["content_type"] == "text/html":
                assert b"Haystack" in stream.data or b"Google" in stream.data  # noqa: PLR2004
                assert stream.mime_type == "text/html"
            elif stream.meta["content_type"] == "application/pdf":
                assert len(stream.data) > 0
                assert stream.mime_type == "application/pdf"

    def test_mix_of_good_and_failed_requests(self):
        """
        This test is to ensure that the fetcher can handle a list of URLs that contain URLs that fail to be fetched.
        In such a case, the fetcher should return the content of the URLs that were successfully fetched and not raise
        an exception.
        """
        fetcher = LinkContentFetcher(retry_attempts=0)
        result = fetcher.run(["https://non_existent_website_dot.com/", "https://www.google.com/"])
        assert len(result["streams"]) == 1
        first_stream = result["streams"][0]
        assert first_stream.meta["content_type"] == "text/html"
        assert first_stream.mime_type == "text/html"


@pytest.mark.asyncio
class TestLinkContentFetcherAsync:
    async def test_run_async(self):
        """Test basic async fetching with a mocked response"""
        with patch("haystack.components.fetchers.link_content.httpx.AsyncClient.get") as mock_get:
            mock_response = Mock(status_code=200, text="Example test response", headers={"Content-Type": "text/plain"})
            mock_get.return_value = mock_response

            fetcher = LinkContentFetcher()
            streams = (await fetcher.run_async(urls=["https://www.example.com"]))["streams"]

            first_stream = streams[0]
            expected_content = b"Example test response"
            assert first_stream.data == expected_content
            assert first_stream.meta["content_type"] == "text/plain"
            assert first_stream.mime_type == "text/plain"

    async def test_run_async_multiple(self):
        """Test async fetching of multiple URLs with mocked responses"""
        with patch("haystack.components.fetchers.link_content.httpx.AsyncClient.get") as mock_get:
            mock_response = Mock(status_code=200, text="Example test response", headers={"Content-Type": "text/plain"})
            mock_get.return_value = mock_response

            fetcher = LinkContentFetcher()
            streams = (await fetcher.run_async(urls=["https://www.example1.com", "https://www.example2.com"]))[
                "streams"
            ]

            assert len(streams) == 2
            for stream in streams:
                expected_data = b"Example test response"
                assert stream.data == expected_data
                assert stream.meta["content_type"] == "text/plain"
                assert stream.mime_type == "text/plain"

    async def test_run_async_empty_urls(self):
        """Test async fetching with empty URL list"""
        fetcher = LinkContentFetcher()
        streams = (await fetcher.run_async(urls=[]))["streams"]
        assert len(streams) == 0

    async def test_run_async_error_handling(self):
        """Test error handling for async fetching"""
        with patch("haystack.components.fetchers.link_content.httpx.AsyncClient.get") as mock_get:
            mock_response = Mock(status_code=404)
            mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
                "404 Not Found", request=Mock(), response=mock_response
            )
            mock_get.return_value = mock_response

            # With raise_on_failure=False
            fetcher = LinkContentFetcher(raise_on_failure=False, retry_attempts=0)
            streams = (await fetcher.run_async(urls=["https://www.example.com"]))["streams"]
            assert len(streams) == 1  # Returns an empty stream

            # With raise_on_failure=True
            fetcher = LinkContentFetcher(raise_on_failure=True, retry_attempts=0)
            with pytest.raises(httpx.HTTPStatusError):
                await fetcher.run_async(urls=["https://www.example.com"])

    async def test_run_async_user_agent_rotation(self):
        """Test user agent rotation in async fetching"""
        with (
            patch("haystack.components.fetchers.link_content.httpx.AsyncClient.get") as mock_get,
            patch("asyncio.sleep") as mock_sleep,
        ):
            # Mock asyncio.sleep used by tenacity to keep this test fast
            mock_sleep.return_value = None

            # First call raises an error to trigger user agent rotation
            first_response = Mock(status_code=403)
            first_response.raise_for_status.side_effect = httpx.HTTPStatusError(
                "403 Forbidden", request=Mock(), response=first_response
            )

            # Second call succeeds
            second_response = Mock(status_code=200, text="Success", headers={"Content-Type": "text/plain"})

            # Use side_effect to return different responses on consecutive calls
            mock_get.side_effect = [first_response, second_response]

            # Create fetcher with custom user agents
            fetcher = LinkContentFetcher(user_agents=["agent1", "agent2"], retry_attempts=1)

            # Should succeed on the second attempt with the second user agent
            streams = (await fetcher.run_async(urls=["https://www.example.com"]))["streams"]
            assert len(streams) == 1
            expected_result = b"Success"
            assert streams[0].data == expected_result

            mock_sleep.assert_called_once()

    async def test_request_headers_merging_and_ua_override(self):
        # Patch the AsyncClient class to control the instance created by LinkContentFetcher
        with patch("haystack.components.fetchers.link_content.httpx.AsyncClient") as AsyncClientMock:
            aclient = AsyncClientMock.return_value
            aclient.headers = {"X-Client-Default": "client-value"}

            mock_response = Mock(status_code=200, text="OK", headers={"Content-Type": "text/plain"})
            aclient.get = AsyncMock(return_value=mock_response)

            fetcher = LinkContentFetcher(
                user_agents=["ua-async-1", "ua-async-2"],
                client_kwargs={"headers": {"X-Client-Default": "client-value"}},
                request_headers={"Accept-Language": "de-DE", "X-Async": "true", "User-Agent": "ignored-here-too"},
            )

            _ = (await fetcher.run_async(urls=["https://example.com"]))["streams"]

            AsyncClientMock.assert_called_once_with(
                headers={"X-Client-Default": "client-value"}, timeout=3, follow_redirects=True
            )
            assert aclient.get.await_count == 1
            sent_headers = aclient.get.call_args.kwargs["headers"]
            assert sent_headers["X-Client-Default"] == "client-value"
            assert sent_headers["X-Async"] == "true"
            assert sent_headers["Accept-Language"] == "de-DE"
            assert sent_headers["User-Agent"] == "ua-async-1"  # rotating UA wins

    async def test_duplicated_request_headers_merging(self):
        # Patch the AsyncClient class to control the instance created by LinkContentFetcher
        with patch("haystack.components.fetchers.link_content.httpx.AsyncClient") as AsyncClientMock:
            aclient = AsyncClientMock.return_value
            aclient.headers = {}  # base headers used in the merge

            mock_response = Mock(status_code=200, text="OK", headers={"Content-Type": "text/plain"})
            aclient.get = AsyncMock(return_value=mock_response)

            fetcher = LinkContentFetcher(
                request_headers={
                    "x-test-header": "header-1",
                    "X-Test-Header": "agent-2",
                    "X-TEST-HEADER": "agent-3",
                    "X-TeSt-HeAdEr": "good-one",
                }
            )

            _ = (await fetcher.run_async(urls=["https://example.com"]))["streams"]

            assert aclient.get.await_count == 1
            sent_headers = aclient.get.call_args.kwargs["headers"]
            existing_keys = {}
            for key, value in sent_headers.items():
                lower_key = key.lower()
                if lower_key in existing_keys:
                    raise AssertionError()
                if lower_key == "x-test-header":
                    assert value == "good-one"
                existing_keys[lower_key] = key

            assert "x-test-header" in existing_keys
            assert existing_keys["x-test-header"] == "X-TeSt-HeAdEr"


@pytest.mark.asyncio
class TestLinkContentFetcherAsyncConcurrency:
    @pytest.mark.parametrize(
        ("client_kwargs", "expected_peak"),
        [
            pytest.param({}, 100, id="default"),
            pytest.param({"limits": httpx.Limits(max_connections=None)}, 101, id="unbounded"),
            pytest.param({"limits": httpx.Limits(max_connections=2), "mounts": {"all://": None}}, 2, id="finite"),
            pytest.param({"limits": httpx.Limits(max_connections=2), "proxy": "http://127.0.0.1:1"}, 2, id="proxy"),
        ],
    )
    async def test_run_async_uses_the_warmed_client_limit(self, client_kwargs, expected_peak):
        fetcher = LinkContentFetcher(client_kwargs=client_kwargs)
        urls = [f"https://example.com/{i}" for i in range(101)]
        active = peak = 0

        async def get(url, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0)
                return httpx.Response(200, text=url, request=httpx.Request("GET", url))
            finally:
                active -= 1

        with patch.object(httpx.AsyncClient, "get", side_effect=get):
            await fetcher.warm_up_async()
            # Replacing the kwargs does not reconfigure an already-warmed HTTPX pool.
            fetcher.client_kwargs["limits"] = httpx.Limits(max_connections=1)
            try:
                streams = (await fetcher.run_async(urls=urls))["streams"]
            finally:
                await fetcher.close_async()

        assert peak == expected_peak
        assert [stream.data for stream in streams] == [url.encode() for url in urls]

    async def test_run_async_uses_a_separate_limit_for_each_call(self):
        fetcher = LinkContentFetcher(client_kwargs={"limits": httpx.Limits(max_connections=1), "trust_env": False})
        batches = [[f"https://example.com/{batch}/{i}" for i in range(2)] for batch in range(2)]
        active = peak = 0

        async def get(url, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0)
                return httpx.Response(200, text="ok", request=httpx.Request("GET", url))
            finally:
                active -= 1

        with patch.object(httpx.AsyncClient, "get", side_effect=get):
            try:
                results = await asyncio.wait_for(
                    asyncio.gather(*(fetcher.run_async(urls=batch) for batch in batches)), timeout=5
                )
            finally:
                await fetcher.close_async()

        assert peak == len(batches)
        assert [[stream.meta["url"] for stream in result["streams"]] for result in results] == batches

    @pytest.mark.parametrize("raise_on_failure", [True, False], ids=["omit-failure", "empty-on-failure"])
    async def test_run_async_continues_a_queued_batch_after_failure(self, raise_on_failure):
        fetcher = LinkContentFetcher(
            raise_on_failure=raise_on_failure,
            retry_attempts=0,
            client_kwargs={"limits": httpx.Limits(max_connections=1), "trust_env": False},
        )
        failed, success = "https://example.com/failed", "https://example.com/success"
        response = httpx.Response(200, text="ok", request=httpx.Request("GET", success))
        events = []

        async def get(url, **kwargs):
            if url == failed:
                await asyncio.sleep(0)
                events.append("failure")
                raise httpx.ConnectError("failed")
            events.append("success")
            return response

        with patch.object(httpx.AsyncClient, "get", side_effect=get):
            try:
                streams = (await asyncio.wait_for(fetcher.run_async(urls=[failed, success]), timeout=5))["streams"]
            finally:
                await fetcher.close_async()

        assert events == ["failure", "success"]
        expected = [(success, b"ok")]
        if not raise_on_failure:
            expected.insert(0, (failed, b""))
        assert [(stream.meta["url"], stream.data) for stream in streams] == expected

    @pytest.mark.parametrize("mounted", [False, True], ids=["transport", "mount"])
    async def test_run_async_does_not_throttle_custom_transports(self, mounted):
        entered = asyncio.Event()
        urls = ["https://example.com/first", "https://example.com/second"]

        async def respond(request):
            if str(request.url) == urls[0]:
                await entered.wait()
            else:
                entered.set()
            return httpx.Response(200, text="ok")

        transport = httpx.MockTransport(respond)
        routing = {"mounts": {"https://example.com": transport}} if mounted else {"transport": transport}
        fetcher = LinkContentFetcher(
            client_kwargs={**routing, "limits": httpx.Limits(max_connections=1), "trust_env": False}
        )
        try:
            streams = (await asyncio.wait_for(fetcher.run_async(urls=urls), timeout=5))["streams"]
        finally:
            await fetcher.close_async()

        assert [stream.meta["url"] for stream in streams] == urls
        assert [stream.data for stream in streams] == [b"ok", b"ok"]

    async def test_run_async_does_not_throttle_a_partial_custom_mount(self):
        fetcher = LinkContentFetcher(
            client_kwargs={
                "limits": httpx.Limits(max_connections=1),
                "mounts": {"https://custom.example": httpx.MockTransport(lambda _: httpx.Response(200))},
            }
        )
        urls = ["https://custom.example/first", "https://example.com/second", "https://example.com/third"]
        active = peak = 0

        async def get(url, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0)
                return httpx.Response(200, text="ok", request=httpx.Request("GET", url))
            finally:
                active -= 1

        with patch.object(httpx.AsyncClient, "get", side_effect=get):
            await fetcher.warm_up_async()
            try:
                streams = (await asyncio.wait_for(fetcher.run_async(urls=urls), timeout=5))["streams"]
            finally:
                await fetcher.close_async()

        assert peak == 3
        assert [stream.meta["url"] for stream in streams] == urls
        assert [stream.data for stream in streams] == [b"ok", b"ok", b"ok"]

    @pytest.mark.parametrize("max_connections", [0, -1])
    async def test_run_async_leaves_non_positive_limits_to_httpx(self, max_connections):
        fetcher = LinkContentFetcher(
            retry_attempts=0, client_kwargs={"limits": httpx.Limits(max_connections=max_connections)}
        )
        url = "https://example.com"
        with patch.object(httpx.AsyncClient, "get", side_effect=httpx.PoolTimeout("no connection available")):
            try:
                with pytest.raises(httpx.PoolTimeout, match="^no connection available$"):
                    await asyncio.wait_for(fetcher.run_async(urls=[url]), timeout=5)
            finally:
                await fetcher.close_async()

    @pytest.mark.integration
    async def test_run_async_does_not_lose_urls_to_pool_timeout(self, slow_text_server):
        """A slow batch succeeds even when a pool slot takes longer to free than the pool timeout."""
        fetcher = LinkContentFetcher(
            retry_attempts=0,
            client_kwargs={
                "limits": httpx.Limits(max_connections=5),
                "timeout": httpx.Timeout(10.0, pool=0.1),
                "trust_env": False,
            },
        )
        urls = [f"{slow_text_server.base_url}/page/{i}" for i in range(20)]
        try:
            streams = (await asyncio.wait_for(fetcher.run_async(urls=urls), timeout=15))["streams"]
        finally:
            await fetcher.close_async()

        assert [stream.meta["url"] for stream in streams] == urls
        assert [stream.data for stream in streams] == [b"ok"] * len(urls)


@pytest.mark.flaky(reruns=3, reruns_delay=5)
@pytest.mark.integration
@pytest.mark.asyncio
class TestLinkContentFetcherAsyncIntegration:
    async def test_run_async_multiple_integration(self):
        """Test async fetching of multiple URLs with real HTTP requests"""
        fetcher = LinkContentFetcher()
        streams = (await fetcher.run_async([HTML_URL, TEXT_URL]))["streams"]
        assert len(streams) == 2

        for stream in streams:
            assert "Haystack" in stream.data.decode("utf-8")

            if stream.meta["url"] == HTML_URL:
                assert stream.meta["content_type"] == "text/html"
                assert stream.mime_type == "text/html"
            elif stream.meta["url"] == TEXT_URL:
                assert stream.meta["content_type"] == "text/plain"
                assert stream.mime_type == "text/plain"

    async def test_run_async_with_client_kwargs(self):
        """Test async fetching with custom client kwargs"""
        fetcher = LinkContentFetcher(client_kwargs={"follow_redirects": True, "timeout": 10.0})
        streams = (await fetcher.run_async([HTML_URL]))["streams"]
        assert len(streams) == 1
        assert "Haystack" in streams[0].data.decode("utf-8")
