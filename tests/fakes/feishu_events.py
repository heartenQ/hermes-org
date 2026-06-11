"""Fake Feishu event payloads for testing."""


def make_text_message(
    open_id: str = "ou_test_user_001",
    content: str = '{"text": "hello"}',
    message_id: str = "om_test_msg_001",
    chat_type: str = "p2p",
) -> dict:
    """Build a fake Feishu text message event payload.

    Mirrors the structure of a real Feishu im.message.receive_v1 event.
    """
    return {
        "schema": "2.0",
        "header": {
            "event_id": "evt_test_001",
            "event_type": "im.message.receive_v1",
            "create_time": "1700000000000",
            "token": "verification_token_test",
            "app_id": "cli_test_app",
        },
        "event": {
            "sender": {
                "sender_id": {
                    "open_id": open_id,
                    "union_id": f"on_{open_id}",
                    "user_id": f"u_{open_id}",
                }
            },
            "message": {
                "message_id": message_id,
                "root_id": "",
                "parent_id": "",
                "create_time": "1700000000000",
                "chat_id": "oc_test_chat_001",
                "chat_type": chat_type,
                "message_type": "text",
                "content": content,
                "mentions": [],
            },
        },
    }


def make_image_message(
    open_id: str = "ou_test_user_001",
    image_key: str = "img_test_001",
    message_id: str = "om_test_msg_002",
) -> dict:
    """Build a fake Feishu image message event payload."""
    event = make_text_message(open_id=open_id, message_id=message_id)
    event["event"]["message"]["message_type"] = "image"
    event["event"]["message"][
        "content"
    ] = f'{{"image_key": "{image_key}"}}'
    return event


def make_mention_message(
    open_id: str = "ou_test_user_001",
    content: str = '{"text": "@bot help"}',
    bot_open_id: str = "ou_bot_001",
    message_id: str = "om_test_msg_003",
) -> dict:
    """Build a fake Feishu group mention event (someone @mentions the bot)."""
    event = make_text_message(
        open_id=open_id,
        content=content,
        message_id=message_id,
        chat_type="group",
    )
    event["event"]["message"]["mentions"] = [
        {
            "key": "@_user_1",
            "id": {"open_id": bot_open_id},
            "name": "HermesOrgBot",
        }
    ]
    return event


def make_card_action(
    open_id: str = "ou_test_user_001",
    action_value: str = '{"action": "confirm"}',
) -> dict:
    """Build a fake Feishu card action (button click) event."""
    return {
        "schema": "2.0",
        "header": {
            "event_id": "evt_card_001",
            "event_type": "card.action.trigger",
            "create_time": "1700000000000",
            "token": "verification_token_test",
            "app_id": "cli_test_app",
        },
        "event": {
            "operator": {
                "open_id": open_id,
            },
            "action": {
                "value": action_value,
            },
        },
    }


def make_file_message(
    open_id: str = "ou_test_user_001",
    file_key: str = "file_test_001",
    file_name: str = "test.pdf",
    message_id: str = "om_test_msg_004",
) -> dict:
    """Build a fake Feishu file message event."""
    event = make_text_message(open_id=open_id, message_id=message_id)
    event["event"]["message"]["message_type"] = "file"
    event["event"]["message"][
        "content"
    ] = f'{{"file_key": "{file_key}", "file_name": "{file_name}"}}'
    return event
