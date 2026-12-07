"""IETF RFC 8785 (JSON Canonicalization Scheme) for engine receipts and digests.

Byte-for-byte the same algorithm as `brainengine.jcs` in the BrainEngine SDK, so receipts
signed here verify in the SDK (and in any other RFC 8785 implementation): numbers follow
ECMAScript ``Number.prototype.toString`` (``1e-6 -> 0.000001``, ``3.2e-7 -> 3.2e-7``,
``1e20 -> 100000000000000000000``), members are sorted by UTF-16 code units and strings are
literal UTF-8 (``"Отель"``, not ``"\\u041e..."``).
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from typing import Any

# I-JSON (RFC 7493) safe integer range: every integer in it is exactly representable
# as an IEEE-754 double, so it serializes identically in every JCS implementation.
_MAX_SAFE_INTEGER = 2**53 - 1


def _format_double(val: float) -> str:
    """ECMAScript Number::toString(x) for a finite IEEE-754 double (ECMA-262 §6.1.6.1.20)."""
    if not math.isfinite(val):
        raise ValueError("RFC 8785 forbids NaN or Infinity in JSON numbers.")
    if val == 0.0:
        return "0"  # also covers -0.0
    sign = "-" if val < 0 else ""
    # repr() yields the shortest digit string that round-trips, which is exactly the
    # digit selection ECMAScript requires; only the layout of those digits differs.
    _, digit_tuple, exponent = Decimal(repr(abs(val))).as_tuple()
    assert isinstance(exponent, int)
    digits = "".join(map(str, digit_tuple)).lstrip("0")
    stripped = digits.rstrip("0")
    exponent += len(digits) - len(stripped)
    digits = stripped
    k = len(digits)  # number of significant digits
    n = k + exponent  # value == 0.<digits> * 10**n
    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        body = "0." + "0" * (-n) + digits
    else:
        exp = n - 1
        exp_str = f"e+{exp}" if exp > 0 else f"e-{-exp}"
        body = (digits if k == 1 else f"{digits[0]}.{digits[1:]}") + exp_str
    return sign + body


def _format_integer(val: int) -> str:
    if abs(val) > _MAX_SAFE_INTEGER:
        raise ValueError(
            f"Integer {val} is outside the I-JSON safe range (±(2**53 - 1)); "
            "RFC 8785 numbers are IEEE-754 doubles, so it cannot be canonicalized losslessly."
        )
    return str(val)


def _format_string(val: str) -> str:
    try:
        val.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("RFC 8785 requires valid Unicode strings (lone surrogate found).") from exc
    return json.dumps(val, ensure_ascii=False)


def _utf16_sort_key(key: str) -> bytes:
    # Big-endian UTF-16 bytes compare exactly like the sequence of UTF-16 code units.
    return key.encode("utf-16-be", "surrogatepass")


def jcs_canonicalize(obj: Any) -> str:
    """Serializes JSON-compatible Python data per IETF RFC 8785."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        return _format_integer(obj)
    if isinstance(obj, float):
        return _format_double(obj)
    if isinstance(obj, str):
        return _format_string(obj)
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(jcs_canonicalize(item) for item in obj) + "]"
    if isinstance(obj, dict):
        for key in obj:
            if not isinstance(key, str):
                raise TypeError(f"RFC 8785 object member names must be str, got {type(key)!r}")
        parts = [
            f"{_format_string(k)}:{jcs_canonicalize(v)}"
            for k, v in sorted(obj.items(), key=lambda kv: _utf16_sort_key(kv[0]))
        ]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported type for RFC 8785 canonicalization: {type(obj)!r}")


def jcs_sha256(obj: Any) -> str:
    """Computes lowercase hex SHA-256 over the RFC 8785 canonical JSON form."""
    return hashlib.sha256(jcs_canonicalize(obj).encode("utf-8")).hexdigest()
