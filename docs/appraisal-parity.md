# Appraisal of incoming messages

[Roadmap 69](https://github.com/donjonson-hash/kristina-brain-core/issues/69) · A5 · [Event identity and retries](ingest-atomicity.md)

Each adapter passes the absence of an appraisal to `BrainEngine.ingest_message`.
The engine alone decides whether to request one. A new event can update emotions
even when its returned `appraisal` is null.

| Input on a fresh event | Model use | Result |
| --- | --- | --- |
| Reaction omitted or null, no appraiser | None | Null appraisal. The engine applies its internal neutral fallback at 0.35. |
| Reaction omitted or null, appraiser configured | The engine requests an assessment | A successful assessment takes effect. If the appraiser returns no result, the same fallback applies. |
| Explicit reaction including `neutral` | No automatic assessment | The supplied appraisal takes effect. |
| Invalid reaction such as the string `"None"` | None | HTTP 422 or MCP tool error before the event is reserved. The corrected input can reuse its ID. |

## The same input through three interfaces

In Python, omit `explicit_appraisal` or pass `None`.

```python
await brain.ingest_message(scope_id="chat", event_id="hello", user_input="Привет")
```

Use the following object as the body of `POST /v1/ingest` or as the arguments
to `brain_ingest_event`. Adding `"reaction": null` gives the same behavior.

```json
{"scope_id": "chat", "event_id": "hello", "user_input": "Привет"}
```

For independent comparisons, use equivalent fresh stores, the same profile,
clock and input, and a deterministic provider. On one shared store, a retry of
a committed event through another adapter is a duplicate. It cannot apply
another assessment or consume the resource again. Preserve the original
identifiers and text across retries. HTTP strips outer whitespace on those
three strings, so send them without outer whitespace across interfaces.

## Compatibility

- An intensity alone, or an empty reflection from a legacy MCP client, cannot
  turn an omitted reaction into an explicit assessment. Topic, source quote,
  nonempty reflection and interest action require a reaction.
- Use a JSON number in [0, 1] for intensity. Both adapters validate the same
  reaction and interest-action vocabulary. Model output normalization is
  separate from validation of explicit client input.
- For an explicit reaction, supply both intensity and topic for identical
  results. Existing shorthand defaults remain 0.5 and `mcp_event` for MCP,
  0.6 and `api_event` for HTTP. Python callers supply an `Appraisal` object.
  MCP now also accepts the HTTP appraisal metadata. An explicit
  `interest_action` of `open` with intensity at least 0.6 can schedule an
  intention. Location fields can update the world anchor.
- This change affects new inputs. It leaves previously committed observations,
  resource levels and event keys intact.

Run `python -m pytest tests/test_appraisal_parity.py` from an installed
development checkout. PostgreSQL cases use the test database configured
by `TEST_DATABASE_URL`.
