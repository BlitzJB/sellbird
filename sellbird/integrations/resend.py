"""Resend provider: send and read replies over Resend's HTTP API, no SDK.

Resend's SMTP is send-only and it has no IMAP, so the SMTP+IMAP provider can't
read replies to mail sent through it. This one uses the API for both.

Setup (one-time):
1. In Resend, verify the domain persona.email is on, and turn on receiving for
   that same domain (it adds an MX record). Use a subdomain or a secondary
   domain: the MX record routes all of that name's mail to Resend.
2. Create an API key with Full access (a sending-only key can't read replies)
   and put it in .env as RESEND_API_KEY.
3. Set channels.email.provider: resend, then run ``sellbird resend test``.

Resend reports bounces and spam complaints on the sent email, not as mail in an
inbox, so they are turned into the bounce messages the Handler already acts on.
"""

import asyncio
import base64
import logging
import re
import uuid
from datetime import datetime, timedelta, timezone
from email.utils import formataddr, parseaddr

import httpx

from sellbird.integrations.mail_provider import (
    InboundMessage,
    MailIdentity,
    MailProvider,
    SendResult,
    identity_from_config,
    looks_like_bounce,
)
from sellbird.integrations.signature import SignatureError, load_signature, render_html

logger = logging.getLogger("sellbird.resend")

API = "https://api.resend.com"
USER_AGENT = "sellbird"  # Resend refuses requests that don't send one
REPLY_WINDOW_DAYS = 7
PAGE_SIZE = 100
# More pages than this and the read fails (and sending is held) rather than
# acting on a partial inbox.
MAX_PAGES = 40
ATTEMPTS = 3
MAX_RETRY_AFTER_SECONDS = 10
# Sent emails in these states never reached the person, or they marked it as
# spam: either way they must not be emailed again.
BOUNCE_EVENTS = ("bounced", "complained", "suppressed")

TIMEOUT = httpx.Timeout(connect=10.0, read=30.0, write=30.0, pool=10.0)

_AUTO_REPLY_HEADERS = ("auto-submitted", "x-autoreply", "x-autorespond",
                       "x-autoresponse", "precedence")


class ResendError(RuntimeError):
    """`uncertain`: the request may have been processed, so a caller that must
    not repeat it can't assume it failed."""

    def __init__(self, message: str = "", uncertain: bool = False):
        super().__init__(message)
        self.uncertain = uncertain


def _domain(address: str) -> str:
    return parseaddr(address or "")[1].rpartition("@")[2].strip().lower()


def _when(value) -> datetime | None:
    """Resend writes both "2026-04-03T22:13:42.674Z" and
    "2026-04-03 22:13:42.674981+00"."""
    text = re.sub(r"([+-]\d{2})$", r"\1:00", str(value or "").strip().replace("Z", "+00:00"))
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _error_text(resp: httpx.Response) -> tuple[str, str]:
    """(error name, message) from an error response."""
    try:
        data = resp.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return "", resp.text[:200]
    return str(data.get("name") or ""), str(data.get("message") or "")[:200]


class ResendProvider(MailProvider):
    name = "resend"
    carries_headers = True

    def __init__(self, config, env, transport=None, *, identity: MailIdentity | None = None):
        self.config = config
        self.api_key = getattr(env, "resend_api_key", "")
        self.identity = identity or identity_from_config(config)
        self._transport = transport  # httpx.MockTransport in tests
        self._parsed: dict[str, InboundMessage | None] = {}

    def is_configured(self) -> bool:
        return bool(self.api_key and _domain(self.identity.address))

    def _client(self) -> httpx.AsyncClient:
        extra = {"transport": self._transport} if self._transport is not None else {}
        return httpx.AsyncClient(timeout=TIMEOUT, **extra)

    async def _request(self, method: str, path: str, *, headers=None, **kwargs) -> dict:
        """One API call, retried when Resend is rate limiting, down or
        unreachable. Reads are safe to repeat; the one write (a send) carries
        an idempotency key, so Resend sends it once however often it's asked."""
        all_headers = {"Authorization": f"Bearer {self.api_key}",
                       "User-Agent": USER_AGENT, **(headers or {})}
        maybe_done = False   # an earlier attempt may have gone through
        for attempt in range(1, ATTEMPTS + 1):
            last = attempt == ATTEMPTS
            try:
                async with self._client() as client:
                    resp = await client.request(method, f"{API}{path}",
                                                headers=all_headers, **kwargs)
            except httpx.HTTPError as e:
                if not isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):
                    maybe_done = True
                if last:
                    raise ResendError(f"{method} {path} failed: {type(e).__name__} {e}".strip(),
                                      uncertain=maybe_done) from e
                await asyncio.sleep(attempt)
                continue
            if resp.status_code < 400:
                try:
                    data = resp.json()
                except ValueError:
                    data = None
                if not isinstance(data, dict):
                    raise ResendError(f"Resend answered {method} {path} with malformed JSON",
                                      uncertain=True)
                return data
            name, message = _error_text(resp)
            if resp.status_code >= 500:
                maybe_done = True
            retry = (resp.status_code >= 500 or name == "concurrent_idempotent_requests"
                     or (resp.status_code == 429 and "quota" not in name))
            if retry and not last:
                try:
                    wait = float(resp.headers.get("Retry-After", attempt))
                except ValueError:
                    wait = float(attempt)
                if wait <= MAX_RETRY_AFTER_SECONDS:
                    await asyncio.sleep(max(wait, 0))
                    continue
            if name == "restricted_api_key" and resp.status_code == 401:
                message = ("this API key can only send, so replies can't be read. Create one "
                           "with Full access and save it as RESEND_API_KEY")
            raise ResendError(f"Resend {resp.status_code} on {method} {path}: {message or name}",
                              uncertain=maybe_done)
        raise AssertionError("unreachable")

    async def send_email(
        self,
        to_email: str,
        subject: str,
        body: str,
        thread_ref: str = "",
        in_reply_to: str = "",
        headers=(),
    ) -> SendResult:
        try:
            sig = load_signature(self.config)
        except SignatureError as e:
            return SendResult(ok=False, error=f"signature: {e}"[:300])
        extra = dict(headers)
        if in_reply_to:
            extra["In-Reply-To"] = in_reply_to
            extra["References"] = in_reply_to
        payload = {
            "from": formataddr((self.identity.display_name, self.identity.address)),
            "to": [to_email],
            "subject": subject,
            "text": body,
        }
        if extra:
            payload["headers"] = extra
        if sig:
            payload["html"] = render_html(body, sig)
            payload["attachments"] = [{
                "filename": sig.filename,
                "content": base64.b64encode(sig.data).decode(),
                "content_type": sig.mime,
                "content_id": sig.content_id,
            }]
        try:
            sent = await self._request("POST", "/emails", json=payload,
                                       headers={"Idempotency-Key": str(uuid.uuid4())})
        except ResendError as e:
            logger.error(f"Resend send failed to {to_email}: {e}")
            return SendResult(ok=False, error=str(e)[:300], uncertain=e.uncertain)
        sent_id = str(sent.get("id") or "")
        message_id = await self._message_id(sent_id)
        return SendResult(ok=True, message_id=message_id, thread_ref=message_id)

    async def _message_id(self, sent_id: str) -> str:
        """The RFC Message-ID Resend gave a sent email: replies and bounces are
        matched on it. The email is already out, so a failure here is only logged."""
        if sent_id:
            try:
                for wait in (0, 1, 2):
                    await asyncio.sleep(wait)
                    found = await self._request("GET", f"/emails/{sent_id}")
                    if found.get("message_id"):
                        return str(found["message_id"])
            except ResendError as e:
                logger.warning(f"Resend: sent, but couldn't read its Message-ID: {e}")
        return sent_id

    async def _pages(self, path: str, since: datetime, params: dict | None = None):
        """Every item newer than `since`, newest first. Never a partial list."""
        after = ""
        for page in range(1, MAX_PAGES + 1):
            query = {"limit": str(PAGE_SIZE), **(params or {})}
            if after:
                query["after"] = after
            data = await self._request("GET", path, params=query)
            items = data.get("data")
            if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
                raise ResendError(f"{path} page {page}: 'data' is missing or malformed")
            for item in items:
                created = _when(item.get("created_at"))
                if created and created < since:
                    return
                yield item
            if not data.get("has_more"):
                return
            last = str(items[-1].get("id") or "") if items else ""
            if not last or last == after:
                raise ResendError(f"{path} page {page}: more pages promised, but no way to reach them")
            after = last
        raise ResendError(f"{path} has more than {MAX_PAGES} pages; refusing a partial read")

    async def _receiving_problem(self) -> str:
        """Why replies to the sending address wouldn't reach Resend, or "".
        Without this, a domain that can't receive looks like an empty inbox,
        and follow-ups go out to people who already answered."""
        domain = _domain(self.identity.address)
        found = None
        after = ""
        for _ in range(MAX_PAGES):
            query = {"limit": str(PAGE_SIZE), **({"after": after} if after else {})}
            data = await self._request("GET", "/domains", params=query)
            items = [d for d in data.get("data") or [] if isinstance(d, dict)]
            found = next((d for d in items if str(d.get("name", "")).lower() == domain), None)
            if found or not data.get("has_more") or not items:
                break
            after = str(items[-1].get("id") or "")
        if not found:
            return f"{domain} isn't a domain in this Resend account. Add and verify it there"
        capabilities = found.get("capabilities") or {}
        if capabilities.get("receiving") != "enabled":
            return (f"{domain} can't receive mail in Resend, so replies would be lost. Turn on "
                    "receiving for it and add the MX record Resend shows")
        detail = await self._request("GET", f"/domains/{found.get('id')}")
        for record in detail.get("records") or []:
            # The SPF group has an MX record too (for bounces); any other MX
            # is the one replies arrive through.
            if (isinstance(record, dict) and str(record.get("type", "")).upper() == "MX"
                    and str(record.get("record", "")).upper() != "SPF"
                    and record.get("status") != "verified"):
                return (f"the receiving MX record for {domain} isn't verified yet, so replies would "
                        "be lost. Add it at your domain provider, then verify it in Resend")
        return ""

    async def get_replies(self, limit: int = 50) -> list[InboundMessage]:
        """The last week of mail to the sending domain, plus a bounce message
        for each sent email that bounced or was marked as spam. Raises on any
        failure: the heartbeat then holds sends, because an unread reply can't
        have stopped its follow-ups."""
        problem = await self._receiving_problem()
        if problem:
            raise ResendError(problem)
        since = datetime.now(timezone.utc) - timedelta(days=REPLY_WINDOW_DAYS)
        me = self.identity.address.strip().lower()
        out: list[InboundMessage] = []
        seen: set[str] = set()
        async for item in self._pages("/emails/receiving", since):
            item_id = str(item.get("id") or "")
            if not item_id or item_id in seen:
                continue
            seen.add(item_id)
            if not self._is_for_us(item):
                continue
            if item_id not in self._parsed:
                self._parsed[item_id] = self._parse(
                    item_id, await self._request("GET", f"/emails/receiving/{item_id}"))
            msg = self._parsed[item_id]
            if msg and msg.from_email != me:
                out.append(msg)
        self._parsed = {k: v for k, v in self._parsed.items() if k in seen}

        async for item in self._pages("/emails", since):
            sender = parseaddr(str(item.get("from") or ""))[1].lower()
            if item.get("last_event") in BOUNCE_EVENTS and sender == me:
                out.append(self._bounce(item))
        return out

    def _is_for_us(self, item: dict) -> bool:
        """The list covers every domain in the Resend account; other domains'
        mail isn't Sellbird's to read."""
        domain = _domain(self.identity.address)
        recipients = [a for key in ("to", "cc", "bcc") for a in item.get(key) or []]
        return any(_domain(str(a)) == domain for a in recipients)

    @staticmethod
    def _bounce(item: dict) -> InboundMessage:
        event = str(item["last_event"])
        to = ", ".join(str(a) for a in item.get("to") or [])
        message_id = str(item.get("message_id") or item.get("id") or "")
        return InboundMessage(
            provider_id=f"resend-{event}:{item.get('id')}",
            from_email="mailer-daemon@resend",
            subject=f"Resend: {event}",
            body=f"{event}: {to}",
            in_reply_to=message_id,
            thread_ref=message_id,
            date=str(item.get("created_at") or ""),
            is_bounce=True,
        )

    @staticmethod
    def _parse(item_id: str, item: dict) -> InboundMessage | None:
        raw = item.get("headers")
        headers = ({str(k).lower(): str(v) for k, v in raw.items()}
                   if isinstance(raw, dict) else {})
        from_email = parseaddr(str(item.get("from") or headers.get("from", "")))[1].lower()
        if not from_email:
            return None
        body = item.get("text") or ""
        if not body.strip() and item.get("html"):
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(item["html"], "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            body = soup.get_text("\n", strip=True)
        subject = str(item.get("subject") or "")
        in_reply_to = headers.get("in-reply-to", "").strip()
        return InboundMessage(
            provider_id=item_id,
            from_email=from_email,
            subject=subject,
            body=body[:5000],
            message_id=str(item.get("message_id") or "").strip(),
            in_reply_to=in_reply_to,
            thread_ref=in_reply_to,
            date=str(item.get("created_at") or ""),
            is_bounce=looks_like_bounce(from_email, subject),
            headers={k: headers[k] for k in _AUTO_REPLY_HEADERS if headers.get(k)},
        )

    async def test_connection(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "RESEND_API_KEY missing from .env"
        if not _domain(self.identity.address):
            return False, "persona.email isn't set: it's the address Resend sends from"
        try:
            problem = await self._receiving_problem()
        except ResendError as e:
            return False, str(e)
        if problem:
            return False, problem
        return True, f"Resend connected: sends as {self.identity.address} and reads replies to it"
