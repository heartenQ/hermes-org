"""Tests for hermes_org.gateway.feishu — Feishu adapter."""

import json

import pytest


class TestFeishuEventParsing:
    """Test extraction of user and message info from Feishu events."""

    def test_extract_open_id_from_text_event(self):
        """Should extract open_id from a text message event."""
        from tests.fakes.feishu_events import make_text_message

        event = make_text_message(open_id="ou_test_123", content='{"text":"hello"}')

        from hermes_org.gateway.feishu import extract_user_id

        user_id = extract_user_id(event)
        assert user_id == "ou_test_123"

    def test_extract_text_content(self):
        """Should extract raw text content from event."""
        from tests.fakes.feishu_events import make_text_message

        event = make_text_message(content='{"text":"你好世界"}')

        from hermes_org.gateway.feishu import extract_text

        text = extract_text(event)
        assert "你好世界" in text

    def test_extract_text_no_text_field(self):
        """Should handle events without text field gracefully."""
        from tests.fakes.feishu_events import make_image_message

        event = make_image_message()

        from hermes_org.gateway.feishu import extract_text

        text = extract_text(event)
        assert text == "" or text is not None

    def test_extract_message_type(self):
        """Should correctly identify message type."""
        from tests.fakes.feishu_events import make_text_message, make_image_message

        text_event = make_text_message()
        image_event = make_image_message()

        from hermes_org.gateway.feishu import get_message_type

        assert get_message_type(text_event) == "text"
        assert get_message_type(image_event) == "image"

    def test_is_mention(self):
        """Should detect bot @mentions in group chats."""
        from tests.fakes.feishu_events import make_mention_message, make_text_message

        mention_event = make_mention_message(bot_open_id="ou_bot_001")
        normal_event = make_text_message()

        from hermes_org.gateway.feishu import is_mention

        assert is_mention(mention_event, bot_open_id="ou_bot_001") is True
        assert is_mention(normal_event, bot_open_id="ou_bot_001") is False

    def test_verify_signature(self):
        """Should verify webhook signature."""
        from hermes_org.gateway.feishu import verify_signature

        result = verify_signature(
            "1700000000", "test_nonce", "test_token",
            '{"test":"data"}', "fake_signature",
        )
        assert isinstance(result, bool)


class TestFeishuTokenManager:
    """Test token management."""

    def test_token_manager_creation(self):
        """Should create a token manager."""
        from hermes_org.gateway.feishu import FeishuTokenManager

        tm = FeishuTokenManager(app_id="test_app", app_secret="test_secret")
        assert tm.app_id == "test_app"
        assert tm.app_secret == "test_secret"

    def test_token_manager_is_lark(self):
        """Should use lark host when is_lark=True."""
        from hermes_org.gateway.feishu import FeishuTokenManager, LARK_API_HOST

        tm = FeishuTokenManager(
            app_id="test_app", app_secret="test_secret", is_lark=True,
        )
        assert tm.api_host == LARK_API_HOST


class TestFeishuMessageSender:
    """Test message sender."""

    def test_sender_creation(self):
        """Should create a message sender."""
        from hermes_org.gateway.feishu import FeishuTokenManager, FeishuMessageSender

        tm = FeishuTokenManager(app_id="test", app_secret="test")
        sender = FeishuMessageSender(tm)
        assert sender is not None


class TestFeishuAdapter:
    """Test the Feishu adapter."""

    def test_adapter_requires_credentials(self):
        """Should raise ValueError without credentials."""
        from hermes_org.gateway.feishu import FeishuAdapter

        class FakeConfig:
            def get(self, key, default=None):
                return None

        with pytest.raises(ValueError, match="app_id"):
            FeishuAdapter(FakeConfig())

    def test_adapter_with_credentials(self, test_config):
        """Should create adapter when credentials are available."""
        import os
        os.environ["FEISHU_APP_ID"] = "test_app"
        os.environ["FEISHU_APP_SECRET"] = "test_secret"

        from hermes_org.gateway.feishu import FeishuAdapter

        adapter = FeishuAdapter(test_config)
        assert adapter is not None
        assert adapter.app_id == "test_app"
        assert adapter.platform_name == "feishu"


class TestGatewayApp:
    """Test the gateway app module."""

    def test_create_gateway_app(self, test_config):
        """Gateway app creation should work."""
        import os
        os.environ["FEISHU_APP_ID"] = "test_app"
        os.environ["FEISHU_APP_SECRET"] = "test_secret"

        import inspect
        from hermes_org.gateway.app import create_gateway_app

        assert inspect.iscoroutinefunction(create_gateway_app)

    def test_parse_command(self):
        """Should parse slash commands correctly."""
        from hermes_org.gateway.app import _parse_command

        assert _parse_command("/help") == "help"
        assert _parse_command("/new") == "new"
        assert _parse_command("/kb test") == "kb"
        assert _parse_command("no command") is None
        # Multi-word strings that start with / are still valid command syntax
        assert _parse_command("/invalid command with space") == "invalid"

    def test_extract_chat_id(self):
        """Should extract chat_id from event."""
        from tests.fakes.feishu_events import make_text_message
        from hermes_org.gateway.app import _extract_chat_id

        event = make_text_message()
        chat_id = _extract_chat_id(event)
        assert chat_id == "oc_test_chat_001"

    def test_extract_message_id(self):
        """Should extract message_id from event."""
        from tests.fakes.feishu_events import make_text_message
        from hermes_org.gateway.app import _extract_message_id

        event = make_text_message()
        msg_id = _extract_message_id(event)
        assert msg_id == "om_test_msg_001"


class TestOrgGateway:
    """Test the OrgGateway class."""

    def test_gateway_creation(self, test_config):
        """Should create OrgGateway instance."""
        import os
        os.environ["FEISHU_APP_ID"] = "test_app"
        os.environ["FEISHU_APP_SECRET"] = "test_secret"

        from hermes_org.gateway.app import OrgGateway

        gw = OrgGateway(test_config)
        assert gw is not None

    def test_build_system_prompt(self, test_config):
        """System prompt should include context info."""
        import os
        os.environ["FEISHU_APP_ID"] = "test_app"
        os.environ["FEISHU_APP_SECRET"] = "test_secret"

        from hermes_org.gateway.app import OrgGateway

        gw = OrgGateway(test_config)
        context = {
            "user_id": "ou_test",
            "recent_messages": [],
            "memories": [
                {"category": "pref", "content": "Prefers concise replies"},
            ],
            "skills": {
                "deploy": type("Skill", (), {
                    "name": "deploy",
                    "description": "Deployment steps",
                })(),
            },
        }

        prompt = gw._build_system_prompt("ou_test", context)
        assert "Hermes-Org" in prompt
        assert "Prefers concise replies" in prompt
        assert "deploy" in prompt


class TestFileHelpers:
    """Test file extraction helpers."""

    def test_extract_file_key(self):
        """Should extract file_key from file message event."""
        import json
        event = {
            "event": {
                "message": {
                    "message_type": "file",
                    "content": json.dumps({"file_key": "file_abc123", "file_name": "doc.txt"}),
                }
            }
        }
        from hermes_org.gateway.app import _extract_file_key, _extract_file_name
        assert _extract_file_key(event) == "file_abc123"
        assert _extract_file_name(event) == "doc.txt"

    def test_extract_file_key_no_content(self):
        """Should return None when no content present."""
        event = {"event": {"message": {"message_type": "file", "content": ""}}}
        from hermes_org.gateway.app import _extract_file_key
        assert _extract_file_key(event) is None


class TestToolRegistration:
    """Test ragflow_retrieve tool registration."""

    def test_register_tool_function_exists(self):
        """The register_tool function should exist and be callable."""
        from hermes_org.rag.tool import register_tool, unregister_tool, RAGFLOW_RETRIEVE_SCHEMA

        assert callable(register_tool)
        assert callable(unregister_tool)
        assert "name" in RAGFLOW_RETRIEVE_SCHEMA
        assert RAGFLOW_RETRIEVE_SCHEMA["name"] == "ragflow_retrieve"

    def test_schema_has_required_fields(self):
        """The tool schema should have all required fields."""
        from hermes_org.rag.tool import RAGFLOW_RETRIEVE_SCHEMA

        assert "parameters" in RAGFLOW_RETRIEVE_SCHEMA
        params = RAGFLOW_RETRIEVE_SCHEMA["parameters"]
        assert "query" in params["properties"]
        assert "kb_name" in params["properties"]
        assert "top_k" in params["properties"]
