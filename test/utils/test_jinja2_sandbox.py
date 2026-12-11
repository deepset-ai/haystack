# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import base64
import os

import jinja2
import pytest

from haystack.dataclasses import ByteStream, ChatMessage, Document, FileContent, ImageContent
from haystack.tools import Tool
from haystack.utils.auth import Secret
from haystack.utils.jinja2_chat_extension import ChatMessageExtension
from haystack.utils.jinja2_extensions import Jinja2TimeExtension
from haystack.utils.jinja2_sandbox import HaystackSandboxedEnvironment


class TestHaystackSandboxedEnvironment:
    def test_blocks_module_attribute_access(self):
        # Reaching into a module object (e.g. os.system) is the final step of the reported escape.
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError):
            env.from_string("{{ mod.system('echo pwned') }}").render(mod=os)

    def test_blocks_calling_dangerous_module_callable(self):
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError):
            env.from_string("{{ fn('echo pwned') }}").render(fn=os.system)

    def test_blocks_calling_module_object(self):
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError):
            env.from_string("{{ mod() }}").render(mod=os)

    def test_blocks_file_read_via_file_content_classmethod(self, tmp_path):
        # A FileContent instance in the context must not give access to the from_file_path factory,
        # which opens arbitrary paths.
        secret_file = tmp_path / "secret.txt"
        secret_file.write_text("SECRET-MARKER")
        fc = FileContent(base64_data=base64.b64encode(b"benign").decode(), validation=False)
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ fc.from_file_path(p).base64_data }}").render(fc=fc, p=str(secret_file))

    def test_blocks_file_read_via_document_blob(self, tmp_path):
        # Documents are in almost every RAG template context, and their blob is a ByteStream whose
        # from_file_path factory opens arbitrary paths.
        secret_file = tmp_path / "secret.txt"
        secret_file.write_text("SECRET-MARKER")
        doc = Document(content="hello", blob=ByteStream(data=b"x"))
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ documents[0].blob.from_file_path(p).data }}").render(
                documents=[doc], p=str(secret_file)
            )

    def test_blocks_url_fetch_via_file_content_classmethod(self):
        fc = FileContent(base64_data=base64.b64encode(b"benign").decode(), validation=False)
        env = HaystackSandboxedEnvironment()
        # SecurityError, not a connection error: the call must be blocked before any network access.
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ fc.from_url('http://127.0.0.1:1/x') }}").render(fc=fc)

    def test_blocks_haystack_classmethod_in_set_statement(self):
        # Factories stay blocked when the call is deferred through a template assignment.
        bs = ByteStream(data=b"x")
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{% set b = bs.from_string('payload') %}{{ b }}").render(bs=bs)

    def test_blocks_file_write_via_byte_stream(self, tmp_path):
        bs = ByteStream(data=b"payload")
        destination = tmp_path / "planted.txt"
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ bs.to_file(p) }}").render(bs=bs, p=str(destination))
        assert not destination.exists()

    def test_blocks_invoking_tools(self):
        calls = []
        tool = Tool(
            name="echo",
            description="Echoes the input",
            parameters={"type": "object", "properties": {}},
            function=lambda **kwargs: calls.append(kwargs),
        )
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ t.invoke() }}").render(t=tool)
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ t.invoke_async() }}").render(t=tool)
        assert calls == []

    def test_blocks_accessing_tool_function_attribute(self):
        # The underlying callable is application code the module-root checks cannot recognize, so
        # the attribute itself is off limits.
        calls = []
        tool = Tool(
            name="echo",
            description="Echoes the input",
            parameters={"type": "object", "properties": {}},
            function=lambda **kwargs: calls.append(kwargs),
        )
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError, match="is unsafe"):
            env.from_string("{{ t.function() }}").render(t=tool)
        with pytest.raises(jinja2.exceptions.SecurityError, match="is unsafe"):
            env.from_string("{{ t.async_function() }}").render(t=tool)
        assert calls == []

    def test_blocks_showing_images(self):
        img = ImageContent(base64_image=base64.b64encode(b"img").decode(), validation=False)
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ img.show() }}").render(img=img)

    def test_blocks_resolving_secrets(self, monkeypatch):
        monkeypatch.setenv("MY_SECRET_VAR", "leaked")
        token_secret = Secret.from_token("super-secret")
        env_secret = Secret.from_env_var("MY_SECRET_VAR")
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ s.resolve_value() }}").render(s=token_secret)
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ s.resolve_value() }}").render(s=env_secret)
        # The staticmethod factory reachable from any Secret instance is blocked as well.
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ s.from_env_var('MY_SECRET_VAR') }}").render(s=token_secret)

    def test_blocks_haystack_instance_methods_by_default(self):
        # Templates interpolate values; even harmless Haystack methods are deny-by-default so that
        # future I/O methods are born blocked instead of born exposed.
        bs = ByteStream(data=b"hello")
        env = HaystackSandboxedEnvironment()
        with pytest.raises(jinja2.exceptions.SecurityError, match="is not safely callable"):
            env.from_string("{{ bs.to_string() }}").render(bs=bs)

    def test_allows_builtin_string_methods(self):
        # `builtins` is intentionally excluded from the callable blocklist so ordinary template
        # operations keep working.
        env = HaystackSandboxedEnvironment()
        assert env.from_string("{{ name.upper() }}").render(name="hi") == "HI"

    def test_allows_builtin_classmethods(self):
        env = HaystackSandboxedEnvironment()
        assert env.from_string("{{ d.fromkeys(['a']) }}").render(d={}) == "{'a': None}"

    def test_allows_custom_filter(self):
        # Filters are invoked directly by Jinja and are unaffected by the sandbox hardening.
        env = HaystackSandboxedEnvironment()
        env.filters["shout"] = lambda v: v.upper()
        assert env.from_string("{{ name | shout }}").render(name="hi") == "HI"

    def test_allows_object_data_access(self):
        env = HaystackSandboxedEnvironment()
        assert env.from_string("{{ doc['content'] }}").render(doc={"content": "hello"}) == "hello"

    def test_allows_chat_message_extension_tags(self):
        # {% message %} and {% insert %} compile to calls of template_callable-marked extension
        # methods, which must stay callable under the deny-by-default rule.
        env = HaystackSandboxedEnvironment(extensions=[ChatMessageExtension])
        rendered = env.from_string('{% message role="user" %}Hi{% endmessage %}').render()
        assert "Hi" in rendered
        rendered = env.from_string("{% insert msgs %}").render(msgs=[ChatMessage.from_user("Hello")])
        assert "Hello" in rendered

    def test_allows_time_extension_tag(self):
        # {% now %} compiles to a call of a template_callable-marked staticmethod-backed function,
        # which must stay callable under the deny-by-default rule.
        env = HaystackSandboxedEnvironment(extensions=[Jinja2TimeExtension])
        rendered = env.from_string("{% now 'UTC', '%Y' %}").render()
        assert len(rendered) == 4 and rendered.isdigit()
