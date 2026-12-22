"""Resend provider: idempotent sends, threaded replies, reading replies and
bounces, and holding (raising) rather than reading a partial or dead inbox."""

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from sellbird.integrations import resend
from sellbird.integrations.mail_provider import MailIdentity, get_mail_provider
from sellbird.integrations.resend import ResendError, ResendProvider

NOW = datetime.now(timezone.utc)


class Env:
    resend_api_key = "re_test"


class Api:
    """A tiny fake of the Resend endpoints Sellbird uses."""

    def __init__(self):
        self.requests = []
        self.replies = []       # answered first, one per request
        self.inbox = []
        self.sent = []
        self.receiving = "enabled"
        self.mx = "verified"
        self.page_size = 100

    def __call__(self, request):
        self.requests.append(request)
        if self.replies:
            answer = self.replies.pop(0)
            if isinstance(answer, Exception):
                raise answer
            if answer is not None:
                return answer
        path = request.url.path
        if path == "/domains":
            return httpx.Response(200, json={"has_more": False, "data": [
                {"id": "d1", "name": "mail.example.com",
                 "capabilities": {"sending": "enabled", "receiving": self.receiving}}]})
        if path == "/domains/d1":
            return httpx.Response(200, json={"id": "d1", "records": [
                {"record": "SPF", "type": "MX", "status": "pending"},
                {"record": "Receiving MX", "type": "MX", "status": self.mx}]})
        if path == "/emails" and request.method == "POST":
            return httpx.Response(200, json={"id": "s1"})
        if path in ("/emails", "/emails/receiving"):
            items = self.sent if path == "/emails" else self.inbox
            after = request.url.params.get("after")
            start = next((n + 1 for n, i in enumerate(items) if i["id"] == after), 0)
            page = items[start:start + self.page_size]
            return httpx.Response(200, json={
                "has_more": start + self.page_size < len(items), "data": page})
        if path.startswith("/emails/receiving/"):
            return httpx.Response(200, json=next(i for i in self.inbox if path.endswith("/" + i["id"])))
        if path.startswith("/emails/"):
            return httpx.Response(200, json={"id": "s1", "message_id": "<s1@mail.example.com>"})
        return httpx.Response(404, json={"name": "not_found", "message": "no"})

    def posts(self):
        return [r for r in self.requests if r.method == "POST"]


def mail(i, to="sam@mail.example.com", age_days=0, **extra):
    return {"id": f"m{i}", "to": [to], "from": "Pat Doe <Pat@prospect.example>",
            "subject": f"Re: note {i}", "text": "Sounds good.", "html": None,
            "message_id": f"<{i}@prospect.example>",
            "created_at": (NOW - timedelta(days=age_days)).isoformat(),
            "headers": {"In-Reply-To": "<s1@mail.example.com>"}, **extra}


def sent(i, event, sender="Sam <sam@mail.example.com>"):
    return {"id": f"s{i}", "from": sender, "to": ["pat@prospect.example"], "last_event": event,
            "message_id": f"<s{i}@mail.example.com>",
            "created_at": (NOW - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S.%f+00")}


@pytest.fixture
def api(monkeypatch):
    async def no_wait(_):
        return None
    monkeypatch.setattr(resend.asyncio, "sleep", no_wait)
    return Api()


def provider(api):
    return ResendProvider(None, Env(), transport=httpx.MockTransport(api),
                          identity=MailIdentity("sam@mail.example.com", "Sam"))


@pytest.mark.asyncio
async def test_send_returns_the_rfc_message_id_and_threads_a_reply(api):
    result = await provider(api).send_email(
        "pat@prospect.example", "Re: hi", "Hello", in_reply_to="<1@prospect.example>",
        headers=[("X-Extra", "1")])

    assert result.ok and result.message_id == "<s1@mail.example.com>"
    [post] = api.posts()
    body = json.loads(post.content)
    assert body["from"] == "Sam <sam@mail.example.com>" and body["text"] == "Hello"
    assert body["headers"] == {"X-Extra": "1", "In-Reply-To": "<1@prospect.example>",
                               "References": "<1@prospect.example>"}
    assert post.headers["user-agent"] and post.headers["idempotency-key"]


@pytest.mark.asyncio
async def test_a_retried_send_reuses_its_idempotency_key(api):
    api.replies = [httpx.ReadTimeout("slow"), httpx.Response(503, json={})]
    result = await provider(api).send_email("pat@prospect.example", "hi", "Hello")

    assert result.ok
    keys = {r.headers["idempotency-key"] for r in api.posts()}
    assert len(api.posts()) == 3 and len(keys) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("answers, uncertain, posts", [
    ([httpx.ReadTimeout("slow")] * 3, True, 3),
    ([httpx.ReadTimeout("slow")] + [httpx.ConnectError("down")] * 2, True, 3),
    ([httpx.ConnectError("down")] * 3, False, 3),
    ([httpx.Response(422, json={"name": "validation_error", "message": "bad to"})], False, 1),
    ([httpx.Response(429, json={"name": "daily_quota_exceeded", "message": "quota"})], False, 1),
])
async def test_a_failed_send_says_whether_it_may_have_gone_out(api, answers, uncertain, posts):
    api.replies = list(answers)
    result = await provider(api).send_email("pat@prospect.example", "hi", "Hello")
    assert not result.ok and result.uncertain is uncertain and len(api.posts()) == posts


@pytest.mark.asyncio
async def test_a_send_still_counts_when_its_message_id_cant_be_read(api):
    api.replies = [None, httpx.Response(401, json={"name": "restricted_api_key"})]
    result = await provider(api).send_email("pat@prospect.example", "hi", "Hello")
    assert result.ok and result.message_id == "s1"


@pytest.mark.asyncio
async def test_replies_are_read_across_pages_for_this_domain_and_week_only(api):
    api.page_size = 2
    api.inbox = [mail(1), mail(2, to="info@other.example"), mail(3, text=None, html="<p>Yes</p>"),
                 mail(4), mail(5, age_days=9)]
    p = provider(api)
    got = await p.get_replies()

    assert [m.provider_id for m in got] == ["m1", "m3", "m4"]
    assert got[0].from_email == "pat@prospect.example" and got[0].body == "Sounds good."
    assert got[0].in_reply_to == "<s1@mail.example.com>" and not got[0].is_bounce
    assert got[1].body == "Yes"

    api.requests.clear()
    assert len(await p.get_replies()) == 3
    assert not [r for r in api.requests if r.url.path.startswith("/emails/receiving/")]


@pytest.mark.asyncio
async def test_bounces_and_complaints_become_bounce_messages(api):
    api.sent = [sent(1, "bounced"), sent(2, "delivered"), sent(3, "complained"),
                sent(4, "suppressed"), sent(5, "bounced", sender="other@elsewhere.example")]
    got = await provider(api).get_replies()
    assert [m.in_reply_to for m in got] == [f"<s{i}@mail.example.com>" for i in (1, 3, 4)]
    assert all(m.is_bounce for m in got) and len({m.provider_id for m in got}) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("receiving, mx, says", [
    ("disabled", "verified", "can't receive"), ("enabled", "pending", "isn't verified")])
async def test_a_domain_that_cant_receive_holds_instead_of_reading_empty(api, receiving, mx, says):
    api.receiving, api.mx = receiving, mx
    with pytest.raises(ResendError, match=says):
        await provider(api).get_replies()
    ok, detail = await provider(api).test_connection()
    assert not ok and says in detail


@pytest.mark.asyncio
async def test_a_sending_only_key_is_explained(api):
    api.replies = [httpx.Response(401, json={"name": "restricted_api_key", "message": "restricted"})]
    ok, detail = await provider(api).test_connection()
    assert not ok and "Full access" in detail


@pytest.mark.asyncio
async def test_a_failure_on_a_later_page_is_not_a_partial_inbox(api):
    api.page_size = 1
    api.inbox = [mail(1, to="x@other.example"), mail(2)]
    api.replies = [None, None, None, httpx.Response(400, json={"message": "boom"})]
    with pytest.raises(ResendError, match="boom"):
        await provider(api).get_replies()


def test_the_config_selects_it():
    from sellbird.config import EnvConfig, SellbirdConfig
    config = SellbirdConfig.model_construct(channels=type("C", (), {
        "email": type("E", (), {"provider": "resend"})()})())
    assert isinstance(get_mail_provider(config, EnvConfig()), ResendProvider)
