"""Build cards from successful business receipts using the registered schema."""

import json

from core.card_schema import validate_card_payload
from core.tool_result_policy import is_non_progress_tool_result, tool_result_failure_reason


def business_result_card_candidate(skill_name, definitions, tool_results):
    skill_prefix = f"{skill_name}.".lower()
    scoped_definitions = {
        card_type: definition
        for card_type, definition in (definitions or {}).items()
        if str(card_type).lower().startswith(skill_prefix)
    }
    if not scoped_definitions:
        return None, None, "no_current_skill_card_schema"

    candidates = {}
    saw_successful_business_result = False
    for result in tool_results or []:
        if not isinstance(result, dict) or is_non_progress_tool_result(result) or tool_result_failure_reason(result):
            continue
        output = str(result.get("output") or "").strip()
        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if not isinstance(parsed, dict) or parsed.get("success") is not True:
            continue
        saw_successful_business_result = True
        data = parsed.get("data")
        if not isinstance(data, dict) or data.get("items") == []:
            continue

        for card_type, definition in scoped_definitions.items():
            properties = definition.payload_schema.get("properties")
            if isinstance(properties, dict):
                # Tool data can include display-only fields (for example
                # filters). Copy only the declared top-level card fields;
                # nested values remain intact so schema validation rejects
                # unexpected fields inside customer rows.
                payload = {
                    key: data[key]
                    for key in properties
                    if key in data
                }
            else:
                payload = data
            try:
                normalized = validate_card_payload(definition, payload)
            except (TypeError, ValueError):
                continue
            fingerprint = json.dumps(
                {"card_type": card_type, "payload": normalized},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            candidates[fingerprint] = (card_type, normalized)

    if not saw_successful_business_result:
        return None, None, "no_successful_business_result"
    if len(candidates) != 1:
        return None, None, "ambiguous_or_invalid_card_data"
    return next(iter(candidates.values()))[0], next(iter(candidates.values()))[1], ""
