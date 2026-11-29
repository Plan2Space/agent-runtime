"""``design_request/1.x``: the one structured request that starts a design operation (P2S-STUDIO-CHAT-FIRST-001 R-CF-9).

Pure and dependency-free: validation, compatibility, idempotency and the bridge to the existing Task Router policy.
It does not route, execute or persist anything, and it does not define a second policy: ``policy_from_request`` builds a
``routing.Policy`` through ``resolve_request_policy``, so external authorization lives in the request and nowhere else.

``validate`` never raises: any input, however malformed, yields a list of typed errors. The document is treated as
untrusted data: it is bounded (size, depth, string length, list length), must be plain JSON (string keys, no NaN) and
every identifier that can reach a path or a log is a strict token.

Contract file: ``docs/contracts/design_request.v1.schema.json`` (kept in step by ``tests/test_design_request.py``).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from .routing import MAX_CLOUD_TOKEN_BUDGET, Policy, resolve_request_policy

SCHEMA_PREFIX = "design_request/"
SUPPORTED_MAJOR = 1
SCHEMA_VERSION = "design_request/1.0"

OPERATIONS = ("GENERATE", "RENDER", "VALIDATE", "COMPARE", "REFINE", "OPTIMIZE", "EXPORT")
ORIGINS = ("USER_CHAT", "COMMAND", "API")
STRATEGIES_OFFERED = ("DETERMINISTIC_ONLY", "LOCAL_ONLY", "LOCAL_FIRST")  # HYBRID/CLOUD_FIRST/MANUAL are not offered
REFERENCE_PURPOSES = ("ENVIRONMENT", "BED", "WARDROBE", "LIGHTING", "PALETTE", "MATERIAL", "LAYOUT", "OTHER")
VALIDATION_SCOPES = ("GEOMETRIC", "FUNCTIONAL", "BOTH")

REQUIRED = ("schema", "request_id", "created_at", "project_id", "floor_plan_id", "room_id", "conversation_id",
            "operation", "policy", "provenance")
OPTIONAL = ("requirements", "preferences", "styles", "references", "constraints", "materials", "furniture",
            "validation", "refinement", "idempotency_key", "extensions")
ALLOWED = frozenset(REQUIRED + OPTIONAL)
# keys of each sub-object: anything else is rejected, like the schema's additionalProperties=false
SUB_KEYS = {
    "requirement": frozenset({"id", "text", "mandatory"}),
    "style": frozenset({"style_profile_id", "version", "precedence"}),
    "reference": frozenset({"asset_id", "sha256", "purpose", "media_type"}),
    "material": frozenset({"material_id", "version"}),
    "furniture": frozenset({"furniture_id", "version"}),
    "policy": frozenset({"strategy", "authorization"}),
    "authorization": frozenset({"cloud_authorized", "cloud_token_budget", "auto_escalation"}),
    "provenance": frozenset({"origin", "source_artifact"}),
    "source_artifact": frozenset({"run_id", "sha256"}),
    "refinement": frozenset({"parent_run_id", "parent_sha256"}),
    "validation": frozenset({"scope"}),
    "constraints": frozenset({"preserve_layout", "locked_element_ids"}),
}
# not part of the meaning of the request: changing them must not change the idempotency key
_VOLATILE = ("request_id", "created_at", "idempotency_key", "conversation_id", "provenance", "extensions")
# lists whose order carries no meaning (styles carry an explicit precedence): sorted by this key before hashing
_SET_LISTS = {"requirements": "id", "styles": "style_profile_id", "references": "asset_id",
              "materials": "material_id", "furniture": "furniture_id"}

MAX_DOC_BYTES = 256 * 1024
MAX_EXTENSIONS_BYTES = 16 * 1024
MAX_DEPTH = 12
MAX_STRING = 8192
MAX_TEXT = 4000
MAX_LIST = 200
MAX_NODES = 20_000
MAX_KEY = 128

_SHA256 = re.compile(r"[0-9a-f]{64}")
# a token that is safe in a log and as a file name: no ':' (NTFS streams), no path characters, no trailing dot
_ID = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9_-])?")
_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))})
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
_MEDIA = re.compile(r"[a-z0-9][a-z0-9.+-]{0,62}/[a-z0-9][a-z0-9.+-]{0,62}")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})")
_SCHEMA = re.compile(rf"{re.escape(SCHEMA_PREFIX)}([0-9]+)\.([0-9]+)")


class DesignRequestError(ValueError):
    """The request is invalid. ``errors`` is a list of ``{"code", "path", "message"}`` dicts."""

    def __init__(self, errors: list[dict]):
        super().__init__("; ".join(f"{e['code']} at {e['path']}: {e['message']}" for e in errors))
        self.errors = errors


def _err(errors: list[dict], code: str, path: str, message: str) -> None:
    errors.append({"code": code, "path": path, "message": message})


def _is_token(value: Any) -> bool:
    return (isinstance(value, str) and _ID.fullmatch(value) is not None
            and value.split(".")[0].upper() not in _RESERVED)


def _id(errors, value, path) -> None:
    if not _is_token(value):
        _err(errors, "BAD_ID", path, "must be a stable identifier token (letters, digits, . _ -; no path or ':')")


def _valid_time(value: Any) -> bool:
    if not (isinstance(value, str) and _TIME.fullmatch(value)):
        return False
    try:
        dt.datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _sha(errors, value, path) -> None:
    if not (isinstance(value, str) and _SHA256.fullmatch(value)):
        _err(errors, "BAD_HASH", path, "needs a lowercase sha256 (64 hex characters)")


def _version(errors, value, path) -> None:
    if not (isinstance(value, str) and _VERSION.fullmatch(value)):
        _err(errors, "MISSING_VERSION", path, "entities are resolved with a version token (max 64), never by name")


def _keys(errors, obj: dict, kind: str, path: str) -> None:
    for key in sorted(set(obj) - SUB_KEYS[kind]):
        _err(errors, "UNKNOWN_FIELD", f"{path}.{key}", f"unknown field in {kind}")


def _object(errors, value, path, kind) -> bool:
    if not isinstance(value, dict):
        _err(errors, "BAD_TYPE", path, "must be an object")
        return False
    _keys(errors, value, kind, path)
    return True


def _walk(doc: Any, errors: list[dict]) -> None:
    """Structural bounds on untrusted input, iterative so that depth never reaches the interpreter stack."""
    stack = [(doc, "$", 0)]
    nodes = 0
    while stack:
        value, path, depth = stack.pop()
        nodes += 1
        if nodes > MAX_NODES:
            _err(errors, "TOO_LARGE", path, f"more than {MAX_NODES} values")
            return
        if depth > MAX_DEPTH:
            _err(errors, "TOO_DEEP", path, f"nesting deeper than {MAX_DEPTH}")
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str) or len(key) > MAX_KEY:
                    _err(errors, "BAD_KEY", path, f"object keys must be strings of at most {MAX_KEY} characters")
                    return
                stack.append((item, f"{path}.{key}", depth + 1))
        elif isinstance(value, list):
            if len(value) > MAX_LIST:
                _err(errors, "TOO_LARGE", path, f"more than {MAX_LIST} items")
                return
            stack.extend((item, f"{path}[{i}]", depth + 1) for i, item in enumerate(value))
        elif isinstance(value, str):
            if len(value) > MAX_STRING:
                _err(errors, "TOO_LARGE", path, f"string longer than {MAX_STRING}")
        elif isinstance(value, float):
            if value != value or value in (float("inf"), float("-inf")):
                _err(errors, "BAD_NUMBER", path, "NaN and Infinity are not valid JSON")
        elif value is not None and not isinstance(value, (bool, int)):
            _err(errors, "BAD_TYPE", path, f"{type(value).__name__} is not a JSON value")
        if len(errors) > 20:
            return


def _entity(errors, item, path, kind, id_key) -> None:
    if _object(errors, item, path, kind):
        _id(errors, item.get(id_key), f"{path}.{id_key}")
        _version(errors, item.get("version"), f"{path}.version")


def _list(errors, doc, key, check) -> None:
    items = doc.get(key)
    if items is None:
        return
    if not isinstance(items, list):
        _err(errors, "BAD_TYPE", key, "must be a list")
        return
    for i, item in enumerate(items):
        check(errors, item, f"{key}[{i}]")
    id_key = _SET_LISTS.get(key)
    if id_key:
        ids = [it.get(id_key) for it in items if isinstance(it, dict) and isinstance(it.get(id_key), str)]
        if len(ids) != len(set(ids)):
            _err(errors, "DUPLICATE_ID", key, f"two items share the same {id_key}")


def _check_reference(errors, item, path) -> None:
    if not _object(errors, item, path, "reference"):
        return
    _id(errors, item.get("asset_id"), f"{path}.asset_id")
    _sha(errors, item.get("sha256"), f"{path}.sha256")
    if item.get("purpose") not in REFERENCE_PURPOSES:
        _err(errors, "BAD_PURPOSE", f"{path}.purpose", f"must be one of {list(REFERENCE_PURPOSES)}")
    media = item.get("media_type")
    if media is not None and not (isinstance(media, str) and _MEDIA.fullmatch(media)):
        _err(errors, "BAD_MEDIA_TYPE", f"{path}.media_type", "must look like type/subtype")


def _check_style(errors, item, path) -> None:
    if not _object(errors, item, path, "style"):
        return
    _id(errors, item.get("style_profile_id"), f"{path}.style_profile_id")
    _version(errors, item.get("version"), f"{path}.version")
    prec = item.get("precedence")
    if type(prec) is not int or prec < 1:
        _err(errors, "BAD_PRECEDENCE", f"{path}.precedence", "combined styles need an explicit integer precedence >= 1")


def _check_requirement(errors, item, path) -> None:
    if not _object(errors, item, path, "requirement"):
        return
    text = item.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
        _err(errors, "BAD_REQUIREMENT", f"{path}.text", f"needs non-empty text up to {MAX_TEXT} characters")
    _id(errors, item.get("id"), f"{path}.id")
    if type(item.get("mandatory")) is not bool:
        _err(errors, "BAD_REQUIREMENT", f"{path}.mandatory", "must be true or false")


def _check_policy(errors, doc) -> None:
    pol = doc["policy"]
    if not _object(errors, pol, "policy", "policy"):
        return
    if pol.get("strategy") not in STRATEGIES_OFFERED:
        _err(errors, "BAD_STRATEGY", "policy.strategy", f"must be one of {list(STRATEGIES_OFFERED)}")
        return
    if "authorization" not in pol:
        return
    auth = pol["authorization"]
    if not _object(errors, auth, "policy.authorization", "authorization"):
        return
    flags_ok = all(type(auth.get(k, False)) is bool for k in ("cloud_authorized", "auto_escalation"))
    budget = auth.get("cloud_token_budget", 0)
    budget_ok = type(budget) is int and 0 <= budget <= MAX_CLOUD_TOKEN_BUDGET
    if not flags_ok or not budget_ok:
        _err(errors, "BAD_AUTHORIZATION", "policy.authorization",
             f"flags must be real booleans and cloud_token_budget an integer in [0, {MAX_CLOUD_TOKEN_BUDGET}]")
    elif pol["strategy"] != "LOCAL_FIRST" and (auth.get("cloud_authorized") or budget or auth.get("auto_escalation")):
        _err(errors, "AUTHORIZATION_NOT_APPLICABLE", "policy.authorization",
             f"{pol['strategy']} never reaches an external provider; remove the authorization")


def _check_provenance(errors, doc) -> None:
    prov = doc["provenance"]
    if not _object(errors, prov, "provenance", "provenance"):
        return
    if prov.get("origin") not in ORIGINS:
        _err(errors, "BAD_PROVENANCE", "provenance.origin", f"must be one of {list(ORIGINS)}")
    src = prov.get("source_artifact")
    if src is not None and _object(errors, src, "provenance.source_artifact", "source_artifact"):
        _id(errors, src.get("run_id"), "provenance.source_artifact.run_id")
        _sha(errors, src.get("sha256"), "provenance.source_artifact.sha256")


def _check_refinement(errors, doc) -> None:
    ref = doc.get("refinement")
    if doc.get("operation") in ("REFINE", "COMPARE") and ref is None:
        _err(errors, "MISSING_PARENT", "refinement", "REFINE and COMPARE need parent_run_id and parent_sha256")
    if ref is not None and _object(errors, ref, "refinement", "refinement"):
        _id(errors, ref.get("parent_run_id"), "refinement.parent_run_id")
        _sha(errors, ref.get("parent_sha256"), "refinement.parent_sha256")


def _check_constraints(errors, doc) -> None:
    cons = doc.get("constraints")
    if cons is None or not _object(errors, cons, "constraints", "constraints"):
        return
    if "preserve_layout" in cons and type(cons["preserve_layout"]) is not bool:
        _err(errors, "BAD_TYPE", "constraints.preserve_layout", "must be true or false")
    locked = cons.get("locked_element_ids")
    if locked is not None:
        if not isinstance(locked, list):
            _err(errors, "BAD_TYPE", "constraints.locked_element_ids", "must be a list")
        else:
            for i, el in enumerate(locked):
                _id(errors, el, f"constraints.locked_element_ids[{i}]")


def _validate(doc: Any) -> list[dict]:
    errors: list[dict] = []
    if not isinstance(doc, dict):
        return [{"code": "BAD_TYPE", "path": "$", "message": "a design_request is a JSON object"}]
    _walk(doc, errors)
    if errors:
        return errors
    size = len(json.dumps(doc, sort_keys=True, allow_nan=False, ensure_ascii=False).encode("utf-8"))
    if size > MAX_DOC_BYTES:
        return [{"code": "TOO_LARGE", "path": "$", "message": f"document larger than {MAX_DOC_BYTES} bytes"}]

    schema = doc.get("schema")
    m = _SCHEMA.fullmatch(schema) if isinstance(schema, str) else None
    if not m:
        _err(errors, "BAD_SCHEMA", "schema", f"must look like {SCHEMA_VERSION}")
    elif int(m.group(1)) != SUPPORTED_MAJOR:
        _err(errors, "INCOMPATIBLE_MAJOR", "schema", f"this reader supports major {SUPPORTED_MAJOR} only")
    for key in REQUIRED:
        if key not in doc:
            _err(errors, "MISSING_FIELD", key, "required")
    for key in sorted(set(doc) - ALLOWED):
        _err(errors, "UNKNOWN_FIELD", key, "unknown top-level field (use `extensions` for data a reader does not know)")
    for key in ("request_id", "project_id", "floor_plan_id", "room_id", "conversation_id"):
        if key in doc:
            _id(errors, doc[key], key)
    if "created_at" in doc and not _valid_time(doc["created_at"]):
        _err(errors, "BAD_TIME", "created_at", "a real RFC 3339 timestamp with zone (ASCII digits)")
    if "operation" in doc and doc["operation"] not in OPERATIONS:
        _err(errors, "BAD_OPERATION", "operation", f"must be one of {list(OPERATIONS)}")

    if "policy" in doc:
        _check_policy(errors, doc)
    if "provenance" in doc:
        _check_provenance(errors, doc)
    _list(errors, doc, "requirements", _check_requirement)
    _list(errors, doc, "references", _check_reference)
    _list(errors, doc, "styles", _check_style)
    _list(errors, doc, "materials", lambda e, i, p: _entity(e, i, p, "material", "material_id"))
    _list(errors, doc, "furniture", lambda e, i, p: _entity(e, i, p, "furniture", "furniture_id"))
    styles = doc.get("styles")
    if isinstance(styles, list):
        precs = [s["precedence"] for s in styles if isinstance(s, dict) and type(s.get("precedence")) is int]
        if len(precs) != len(set(precs)):
            _err(errors, "AMBIGUOUS_PRECEDENCE", "styles", "two styles share the same precedence")
    _check_constraints(errors, doc)
    for key in ("preferences", "extensions"):
        if key in doc and not isinstance(doc[key], dict):
            _err(errors, "BAD_TYPE", key, "must be an object")
    ext = doc.get("extensions")
    if isinstance(ext, dict) and len(json.dumps(ext, ensure_ascii=False).encode("utf-8")) > MAX_EXTENSIONS_BYTES:
        _err(errors, "TOO_LARGE", "extensions", f"extensions larger than {MAX_EXTENSIONS_BYTES} bytes")
    val = doc.get("validation")
    if val is not None and _object(errors, val, "validation", "validation") and val.get("scope") not in VALIDATION_SCOPES:
        _err(errors, "BAD_VALIDATION", "validation.scope", f"must be one of {list(VALIDATION_SCOPES)}")
    _check_refinement(errors, doc)

    key = doc.get("idempotency_key")
    if key is not None and not errors and key != idempotency_key(doc):
        _err(errors, "IDEMPOTENCY_MISMATCH", "idempotency_key", "does not match the canonical content of the request")
    return errors


def validate(doc: Any) -> list[dict]:
    """Return the list of errors (empty = valid). Never raises, whatever the input."""
    try:
        return _validate(doc)
    except Exception as exc:  # noqa: BLE001 - untrusted input must not crash the caller; the type is the diagnosis
        return [{"code": "BAD_PAYLOAD", "path": "$", "message": f"could not be processed ({type(exc).__name__})"}]


def _normalize(value: Any) -> Any:
    """Canonical numbers: ``1.0`` and ``1`` are the same value."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    return value


def idempotency_key(doc: dict) -> str:
    """sha256 of the canonical content of a **valid** request.

    Excluded (not part of the intent): ``request_id``, time, conversation, provenance, extensions and the minor version.
    Lists with no meaningful order (requirements, styles, references, materials, furniture, locked elements) are sorted by
    id first. Included on purpose: ``policy.authorization``, so a run made without external authorization is never reused
    as if it had been made with it. The same intent sent twice (a retry, a reopened Agent Bar) maps to one key and one run.
    ``conversation_id`` is excluded as a product decision: the same intent in two conversations is one run.
    """
    try:
        core = {k: v for k, v in doc.items() if k not in _VOLATILE}
        m = _SCHEMA.fullmatch(str(core.get("schema")))
        core["schema"] = f"{SCHEMA_PREFIX}{m.group(1)}" if m else core.get("schema")
        for name, id_key in _SET_LISTS.items():
            if isinstance(core.get(name), list):
                core[name] = sorted(core[name], key=lambda it: str(it.get(id_key)) if isinstance(it, dict) else "")
        cons = core.get("constraints")
        if isinstance(cons, dict) and isinstance(cons.get("locked_element_ids"), list):
            core["constraints"] = {**cons, "locked_element_ids": sorted(map(str, cons["locked_element_ids"]))}
        blob = json.dumps(_normalize(core), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, AttributeError) as exc:
        raise DesignRequestError([{"code": "BAD_PAYLOAD", "path": "$",
                                   "message": f"cannot be canonicalized ({type(exc).__name__})"}]) from exc
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DesignRequest:
    """A validated request. ``data`` returns a fresh copy each time, so the stored document and ``idempotency_key``
    cannot drift apart by mutation."""

    _raw: str
    idempotency_key: str

    @classmethod
    def from_dict(cls, doc: Any) -> DesignRequest:
        errors = validate(doc)
        if errors:
            raise DesignRequestError(errors)
        return cls(_raw=json.dumps(doc, sort_keys=True, allow_nan=False, ensure_ascii=False),
                   idempotency_key=idempotency_key(doc))

    @property
    def data(self) -> dict:
        return json.loads(self._raw)

    @property
    def operation(self) -> str:
        return self.data["operation"]

    @property
    def parent_run_id(self) -> str | None:
        return (self.data.get("refinement") or {}).get("parent_run_id")


def policy_from_request(req: DesignRequest, global_policy: Policy, project_overrides: dict | None = None) -> Policy:
    """The router policy for this request. Authorization comes only from the request (``resolve_request_policy``).

    The stored document is validated again, so a request built by any other path cannot smuggle a malformed grant.
    """
    data = req.data
    errors = validate(data)
    if errors:
        raise DesignRequestError(errors)
    pol = data["policy"]
    overrides = {k: v for k, v in dict(project_overrides or {}).items() if k != "strategy"}
    overrides["strategy"] = pol["strategy"]
    return resolve_request_policy(global_policy, overrides, pol.get("authorization") or None)
