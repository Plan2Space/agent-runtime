"""``design_request/1.x``: the one structured request that starts a design operation (P2S-STUDIO-CHAT-FIRST-001 R-CF-9).

Pure and dependency-free: validation, compatibility, idempotency and the bridge to the existing Task Router policy.
It does not route, execute or persist anything, and it does not define a second policy: ``policy_from_request`` builds a
``routing.Policy`` through ``resolve_request_policy``, so external authorization lives in the request and nowhere else.

Contract file: ``docs/contracts/design_request.v1.schema.json`` (kept in step by ``tests/test_design_request.py``).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from .routing import Policy, resolve_request_policy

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
# not part of the meaning of the request: changing them must not change the idempotency key
_VOLATILE = ("request_id", "created_at", "idempotency_key", "conversation_id", "provenance", "extensions")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")


class DesignRequestError(ValueError):
    """The request is invalid. ``errors`` is a list of ``{"code", "path", "message"}`` dicts."""

    def __init__(self, errors: list[dict]):
        super().__init__("; ".join(f"{e['code']} at {e['path']}: {e['message']}" for e in errors))
        self.errors = errors


def _err(errors: list[dict], code: str, path: str, message: str) -> None:
    errors.append({"code": code, "path": path, "message": message})


def _id(errors, value, path) -> None:
    if not isinstance(value, str) or not _ID.match(value):
        _err(errors, "BAD_ID", path, "must be a stable identifier string")


def _entity(errors, item, path, id_key) -> None:
    if not isinstance(item, dict):
        _err(errors, "BAD_TYPE", path, "must be an object")
        return
    _id(errors, item.get(id_key), f"{path}.{id_key}")
    if not isinstance(item.get("version"), str) or not item["version"]:
        _err(errors, "MISSING_VERSION", f"{path}.version", "entities are resolved with their version, never by name")


def _list(errors, doc, key, check) -> None:
    items = doc.get(key)
    if items is None:
        return
    if not isinstance(items, list):
        _err(errors, "BAD_TYPE", key, "must be a list")
        return
    for i, item in enumerate(items):
        check(errors, item, f"{key}[{i}]")


def _check_reference(errors, item, path) -> None:
    if not isinstance(item, dict):
        _err(errors, "BAD_TYPE", path, "must be an object")
        return
    _id(errors, item.get("asset_id"), f"{path}.asset_id")
    if not isinstance(item.get("sha256"), str) or not _SHA256.match(item["sha256"]):
        _err(errors, "BAD_HASH", f"{path}.sha256", "reference integrity needs a lowercase sha256")
    if item.get("purpose") not in REFERENCE_PURPOSES:
        _err(errors, "BAD_PURPOSE", f"{path}.purpose", f"must be one of {list(REFERENCE_PURPOSES)}")


def _check_style(errors, item, path) -> None:
    _entity(errors, item, path, "style_profile_id")
    if isinstance(item, dict):
        prec = item.get("precedence")
        if not isinstance(prec, int) or isinstance(prec, bool) or prec < 1:
            _err(errors, "BAD_PRECEDENCE", f"{path}.precedence", "combined styles need an explicit precedence >= 1")


def _check_requirement(errors, item, path) -> None:
    if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
        _err(errors, "BAD_REQUIREMENT", path, "needs non-empty text")
        return
    _id(errors, item.get("id"), f"{path}.id")
    if not isinstance(item.get("mandatory"), bool):
        _err(errors, "BAD_REQUIREMENT", f"{path}.mandatory", "must be true or false")


def validate(doc: Any) -> list[dict]:
    """Return the list of errors (empty = valid). Never raises for bad input."""
    errors: list[dict] = []
    if not isinstance(doc, dict):
        return [{"code": "BAD_TYPE", "path": "$", "message": "a design_request is a JSON object"}]
    schema = doc.get("schema")
    m = re.match(rf"^{re.escape(SCHEMA_PREFIX)}(\d+)\.(\d+)$", schema) if isinstance(schema, str) else None
    if not m:
        _err(errors, "BAD_SCHEMA", "schema", f"must look like {SCHEMA_VERSION}")
    elif int(m.group(1)) != SUPPORTED_MAJOR:
        _err(errors, "INCOMPATIBLE_MAJOR", "schema", f"this reader supports major {SUPPORTED_MAJOR} only")
    for key in REQUIRED:
        if key not in doc:
            _err(errors, "MISSING_FIELD", key, "required")
    for key in sorted(set(doc) - ALLOWED):
        _err(errors, "UNKNOWN_FIELD", key, "unknown top-level field (use `extensions` for vendor data)")
    for key in ("request_id", "project_id", "floor_plan_id", "room_id", "conversation_id"):
        if key in doc:
            _id(errors, doc[key], key)
    if "created_at" in doc and not (isinstance(doc["created_at"], str) and _TIME.match(doc["created_at"])):
        _err(errors, "BAD_TIME", "created_at", "RFC 3339 timestamp with zone")
    if "operation" in doc and doc["operation"] not in OPERATIONS:
        _err(errors, "BAD_OPERATION", "operation", f"must be one of {list(OPERATIONS)}")

    pol = doc.get("policy")
    if "policy" in doc:
        if not isinstance(pol, dict) or pol.get("strategy") not in STRATEGIES_OFFERED:
            _err(errors, "BAD_STRATEGY", "policy.strategy", f"must be one of {list(STRATEGIES_OFFERED)}")
        else:
            auth = pol.get("authorization", {})
            if not isinstance(auth, dict) or set(auth) - {"cloud_authorized", "cloud_token_budget", "auto_escalation"}:
                _err(errors, "BAD_AUTHORIZATION", "policy.authorization", "only cloud_authorized, cloud_token_budget, "
                     "auto_escalation are allowed, and only for this request")
            elif auth and pol["strategy"] != "LOCAL_FIRST" and (
                    auth.get("cloud_authorized") or auth.get("cloud_token_budget") or auth.get("auto_escalation")):
                _err(errors, "AUTHORIZATION_NOT_APPLICABLE", "policy.authorization",
                     f"{pol['strategy']} never reaches an external provider; remove the authorization")
            elif auth:
                if not isinstance(auth.get("cloud_authorized", False), bool) or not isinstance(
                        auth.get("auto_escalation", False), bool):
                    _err(errors, "BAD_AUTHORIZATION", "policy.authorization", "flags must be booleans")
                budget = auth.get("cloud_token_budget", 0)
                if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
                    _err(errors, "BAD_AUTHORIZATION", "policy.authorization.cloud_token_budget", "non-negative integer")

    prov = doc.get("provenance")
    if "provenance" in doc:
        if not isinstance(prov, dict) or prov.get("origin") not in ORIGINS:
            _err(errors, "BAD_PROVENANCE", "provenance.origin", f"must be one of {list(ORIGINS)}")
        elif prov.get("source_artifact") is not None:
            src = prov["source_artifact"]
            if not (isinstance(src, dict) and isinstance(src.get("run_id"), str)
                    and isinstance(src.get("sha256"), str) and _SHA256.match(src["sha256"])):
                _err(errors, "BAD_PROVENANCE", "provenance.source_artifact", "needs run_id and sha256")

    _list(errors, doc, "requirements", _check_requirement)
    _list(errors, doc, "references", _check_reference)
    _list(errors, doc, "styles", _check_style)
    _list(errors, doc, "materials", lambda e, i, p: _entity(e, i, p, "material_id"))
    _list(errors, doc, "furniture", lambda e, i, p: _entity(e, i, p, "furniture_id"))
    styles = doc.get("styles")
    if isinstance(styles, list):
        precs = [s.get("precedence") for s in styles if isinstance(s, dict)]
        if len(precs) != len(set(precs)):
            _err(errors, "AMBIGUOUS_PRECEDENCE", "styles", "two styles share the same precedence")
    cons = doc.get("constraints")
    if cons is not None and not isinstance(cons, dict):
        _err(errors, "BAD_TYPE", "constraints", "must be an object")
    val = doc.get("validation")
    if val is not None and (not isinstance(val, dict) or val.get("scope") not in VALIDATION_SCOPES):
        _err(errors, "BAD_VALIDATION", "validation.scope", f"must be one of {list(VALIDATION_SCOPES)}")

    ref = doc.get("refinement")
    if doc.get("operation") in ("REFINE", "COMPARE") and not ref:
        _err(errors, "MISSING_PARENT", "refinement", "REFINE and COMPARE need parent_run_id and parent_sha256")
    if ref is not None:
        if not (isinstance(ref, dict) and isinstance(ref.get("parent_run_id"), str)
                and isinstance(ref.get("parent_sha256"), str) and _SHA256.match(ref["parent_sha256"])):
            _err(errors, "BAD_PARENT", "refinement", "needs parent_run_id and a lowercase parent_sha256")

    key = doc.get("idempotency_key")
    if key is not None and not errors and key != idempotency_key(doc):
        _err(errors, "IDEMPOTENCY_MISMATCH", "idempotency_key", "does not match the canonical content of the request")
    return errors


def idempotency_key(doc: dict) -> str:
    """sha256 of the canonical content. ``request_id``, time, conversation and provenance are excluded, so the same
    intent sent twice (a retry, a reopened Agent Bar) maps to one key and one run."""
    core = {k: v for k, v in doc.items() if k not in _VOLATILE}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class DesignRequest:
    data: dict
    idempotency_key: str

    @classmethod
    def from_dict(cls, doc: Any) -> DesignRequest:
        errors = validate(doc)
        if errors:
            raise DesignRequestError(errors)
        return cls(data=json.loads(json.dumps(doc)), idempotency_key=idempotency_key(doc))

    @property
    def operation(self) -> str:
        return self.data["operation"]

    @property
    def parent_run_id(self) -> str | None:
        return (self.data.get("refinement") or {}).get("parent_run_id")


def policy_from_request(req: DesignRequest, global_policy: Policy, project_overrides: dict | None = None) -> Policy:
    """The router policy for this request. Authorization comes only from the request (``resolve_request_policy``)."""
    pol = req.data["policy"]
    overrides = {k: v for k, v in dict(project_overrides or {}).items() if k != "strategy"}
    overrides["strategy"] = pol["strategy"]
    return resolve_request_policy(global_policy, overrides, pol.get("authorization") or None)
