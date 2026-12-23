"""Ollama chat (official ``ollama`` library) with an on-disk cache: a request is sent to the server at most once."""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ollama


class Offline(Exception):
    """Raised by an offline client when a response is not in the cache.

    >>> raise Offline("sha256 of the request")
    Traceback (most recent call last):
    calibration.llm.Offline: sha256 of the request
    """


class Client:
    """Chat with Ollama models, caching every response under ``cache/<model>/<sha256 of the request>.json``.

    >>> client = Client("http://localhost:11434", Path("runs/cache"), timeout=1800, retries=3)  # doctest: +SKIP
    >>> client.chat("gemma4:cloud", "Hello", {"temperature": 0})["content"]  # doctest: +SKIP
    """

    def __init__(self, url: str, cache: Path, *, timeout: float, retries: int, offline: bool = False) -> None:
        """Create a client; no connection is opened until the first call.

        >>> Client("http://localhost:11434", Path("cache"), timeout=10, retries=1, offline=True).offline
        True

        :param url: server address
        :param cache: cache folder
        :param timeout: timeout of one call in seconds
        :param retries: attempts per call
        :param offline: never call the server, raise :class:`Offline` on a cache miss
        """
        # Ollama client for the server at url; timeout limits each HTTP call
        self.api = ollama.Client(host=url, timeout=timeout)
        # Keep the cache folder, the retry count and the offline flag for the later calls
        self.cache, self.retries, self.offline = cache, retries, offline
        # Counters of real server calls and of cache hits, both start at zero
        self.calls = self.hits = 0

    def chat(
        self, model: str, prompt: str, options: dict[str, Any], fmt: dict[str, Any] | None = None, attempt: int = 0
    ) -> dict[str, Any]:
        """One non-streaming chat turn.

        >>> import tempfile
        >>> Client("http://localhost:11434", Path(tempfile.mkdtemp()), timeout=1, retries=1, offline=True).chat(
        ...     "m", "hi", {})  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        calibration.llm.Offline: ...

        :param model: model name
        :param prompt: user message
        :param options: Ollama options (temperature, seed, num_predict)
        :param fmt: JSON schema requested for the answer (cloud models may ignore it)
        :param attempt: repetition of the same request (same seed) after an invalid answer; a separate cache entry
        :returns: cached record with ``content``, token counts and metadata
        :raises Offline: in offline mode, when the response is not cached
        """
        # Non-streaming Ollama request; the JSON schema is added as format only when one is given
        request = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": options,
        } | ({"format": fmt} if fmt else {})
        # Attempt 0 keeps the plain request as key, so earlier cache entries stay valid
        keyed = request | ({"attempt": attempt} if attempt else {})
        # Cache key: SHA-256 of the request serialised as JSON with sorted keys
        key = hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()
        # Cache file in a per-model folder; ':' and '/' in the model name are made file-name safe
        path = self.cache / model.replace(":", "_").replace("/", "_") / f"{key}.json"
        # Cache hit: this exact request was already answered, so the server is not called
        if path.exists():
            # Count the cache hit, separately from the real server calls
            self.hits += 1
            # Return the stored record, decoded from its JSON file
            return json.loads(path.read_text(encoding="utf-8"))
        # Offline mode: a cache miss is an error, because the server must not be called
        if self.offline:
            # Raise Offline with the cache key, so the missing request can be identified
            raise Offline(key)
        # Cache miss in online mode: send the request to the server, with retries
        response = self._chat(request)
        # Metadata saved with the answer; the prompt is not stored (it may hold a whole manuscript), only its hash
        record = {
            "model": model,
            "options": options,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_chars": len(prompt),
            "content": response.message.content or "",
            "thinking_chars": len(response.message.thinking or ""),
            "done_reason": response.done_reason,
            "prompt_eval_count": response.prompt_eval_count,
            "eval_count": response.eval_count,
            "served_model": response.model,
            "time": datetime.now(timezone.utc).isoformat(),
        }
        # Create the model's cache folder on first use
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save the record as indented JSON, so the same request is a cache hit next time
        path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        # Count this as a real server call
        self.calls += 1
        # Return the new record, with the same shape as a cache hit
        return record

    def _chat(self, request: dict[str, Any]) -> ollama.ChatResponse:
        """Send a request with retries and exponential back-off.

        >>> client._chat({"model": "gemma4:cloud", "messages": [], "stream": False})  # doctest: +SKIP
        >>> # -> ollama.ChatResponse; the last error is raised after ``retries`` attempts

        :param request: keyword arguments of :meth:`ollama.Client.chat`
        :returns: the response
        """
        # Try the call up to self.retries times; attempt counts from 0
        for attempt in range(self.retries):
            # Guard the network call so that transient failures can be retried
            try:
                # Success: return the Ollama response as soon as one attempt works
                return self.api.chat(**request)
            # A truncated response body raises json.JSONDecodeError inside the client: retried like a network error
            except (ollama.ResponseError, ConnectionError, TimeoutError, OSError, json.JSONDecodeError) as err:
                # Is this the last allowed attempt?
                if attempt == self.retries - 1:
                    # No attempts left: let the caller see the last error
                    raise
                # Report the failed attempt and its error on the console before waiting
                print(f"  retry {attempt + 1}/{self.retries - 1} after: {err}")
                # Back off exponentially: wait 10 s, then 20 s, 40 s and so on
                time.sleep(10 * 2**attempt)
        # Reached only if retries is 0 (the loop never ran): fail instead of returning None
        raise AssertionError("unreachable")

    def digests(self) -> dict[str, str]:
        """Digest of every model known to the local server, to record which version was measured.

        >>> client.digests()  # doctest: +SKIP
        >>> # -> {"gemma4:cloud": "<sha256 digest>", ...}

        :returns: model name -> digest
        """
        # Map each model name to its digest, which pins the exact version that was measured
        return {m.model: m.digest or "" for m in self.api.list().models if m.model}


def _escape_backslashes(text: str) -> str:
    r"""Double every backslash that does not start a valid JSON escape, such as the LaTeX ``\,`` in a quote.

    >>> _escape_backslashes(r'{"q": "8.3\,s and \\ and \n"}')
    '{"q": "8.3\\\\,s and \\\\ and \\n"}'

    :param text: model output
    :returns: the text with the invalid escapes made literal
    """
    # Each backslash is read together with the next character, so an escaped backslash is consumed as one pair
    return re.sub(
        r"\\(.)", lambda m: m.group(0) if m.group(1) in '\\/"bfnrtu' else "\\\\" + m.group(1), text, flags=re.S
    )


def parse_json(text: str) -> Any:
    r"""Decode a JSON answer, tolerating text or code fences around it and LaTeX backslashes inside it.

    >>> parse_json('```json\n{"answer": "B"}\n```'), parse_json("no json")
    ({'answer': 'B'}, None)
    >>> parse_json('Use $\\binom{n}{k}$, so D.\n```json\n{"answer": "D"}\n```')
    {'answer': 'D'}
    >>> parse_json('{"quote": "from 8.3\\,s to 7.9\\,s"}')
    {'quote': 'from 8.3\\,s to 7.9\\,s'}
    >>> parse_json('{"overall": 3, "comments": [{"quote": "50\\%"}, {"quote": "ok"}]}')["overall"]
    3

    :param text: model output
    :returns: the decoded value, or None if no JSON object is found
    """
    # Decoder that reads one JSON value starting at a given position and ignores what follows
    decoder: json.JSONDecoder = json.JSONDecoder()
    # The text as written, then with the invalid backslash escapes made literal
    candidates: tuple[str, str] = (text, _escape_backslashes(text))
    # Plain JSON in either form: return the decoded value as it is
    for candidate in candidates:
        # Whole text as one JSON value
        try:
            # Decoded value
            return json.loads(candidate)
        # Not plain JSON, e.g. wrapped in code fences or prose: try the next form
        except json.JSONDecodeError:
            # Nothing to do here: the search below takes over
            pass
    # Longest object decoded in either form, as (length of its span, object); an invalid escape in the whole
    # answer leaves only its nested objects valid in the raw text, so both forms are searched before choosing
    best: tuple[int, Any] | None = None
    # Search both forms
    for candidate in candidates:
        # Every '{' may open the answer; prose before it can contain braces too, e.g. LaTeX $\binom{n}{k}$
        for start in (m.start() for m in re.finditer(r"\{", candidate)):
            # Decode one object starting at this brace, if it is valid JSON
            try:
                # Object and the position where it ends
                obj, end = decoder.raw_decode(candidate, start)
            # Not a JSON object at this brace: try the next one
            except json.JSONDecodeError:
                # Skip this brace
                continue
            # Keep the longest object: the answer, not a fragment such as {} inside the prose
            best = (end - start, obj) if best is None or end - start > best[0] else best
    # An object was found: return it
    if best is not None:
        # Decoded answer
        return best[1]
    # No candidate contains a JSON object: treat the answer as absent, as documented
    return None
