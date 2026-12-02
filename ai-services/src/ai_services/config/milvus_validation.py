"""Compare read-only Milvus metadata with the checked-in transcript collection contract."""

from pymilvus import DataType

from ai_services.config.milvus_schema import build_collection_indexes, build_collection_schema


class MilvusSchemaMismatch(ValueError):
    """Expose exact schema/index mismatches without carrying endpoint credentials or SDK errors."""

    def __init__(self, issues: list[str]):
        """Keep a structured list suitable for sanitized API errors and CLI diagnostics."""
        self.issues = issues
        super().__init__("Milvus collection is incompatible: " + "; ".join(issues))


def _boolean(value):
    """Normalize boolean metadata from SDK versions that return type parameters as strings."""
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    return value


def _number(value):
    """Normalize numeric schema parameters while keeping invalid metadata nonmatching."""
    try:
        return int(value) if isinstance(value, (int, str)) and not isinstance(value, bool) else None
    except (ValueError, TypeError):
        return None


def _type_name(value) -> str:
    """Render SDK data types as public enum names rather than arbitrary raw metadata strings."""
    try:
        return DataType(value).name
    except (ValueError, TypeError):
        return "INVALID_OR_MISSING"


def collection_issues(description: dict, indexes: list[dict], dimension: int = 1536) -> list[str]:
    """Validate field definitions, primary key, analyzer, BM25 wiring, and finished index definitions."""
    if not isinstance(description, dict) or not isinstance(description.get("fields"), list):
        return [
            "collection schema metadata: expected a fields array, actual invalid or missing metadata"
        ]
    expected = build_collection_schema(dimension).to_dict()
    issues = []
    for flag in ("auto_id", "enable_dynamic_field"):
        actual = _boolean(description.get(flag))
        if actual is not False:
            issues.append(
                f"{flag}: expected False, actual {actual if isinstance(actual, bool) else 'missing/invalid'}"
            )
    fields = {
        field.get("name"): field
        for field in description["fields"]
        if isinstance(field, dict) and isinstance(field.get("name"), str)
    }
    expected_fields = {field["name"]: field for field in expected["fields"]}
    for name in sorted(expected_fields.keys() - fields.keys()):
        issues.append(f"field {name}: expected present, actual missing")
    if fields.keys() - expected_fields.keys():
        issues.append("fields: unexpected declared fields exist outside the transcript schema")
    for name in sorted(expected_fields.keys() & fields.keys()):
        field, required = fields[name], expected_fields[name]
        if field.get("type") != required["type"]:
            issues.append(
                f"{name}.type: expected {_type_name(required['type'])}, actual {_type_name(field.get('type'))}"
            )
        for flag in ("is_primary", "nullable", "auto_id"):
            actual = _boolean(field.get(flag, False))
            expected_flag = required.get(flag, False)
            if actual != expected_flag:
                issues.append(
                    f"{name}.{flag}: expected {expected_flag}, actual {actual if isinstance(actual, bool) else 'invalid'}"
                )
        params = field.get("params") or {}
        if not isinstance(params, dict):
            issues.append(f"{name}.params: expected metadata object, actual invalid")
            continue
        for parameter, value in required.get("params", {}).items():
            actual = (
                _boolean(params.get(parameter))
                if parameter == "enable_analyzer"
                else _number(params.get(parameter))
            )
            if actual != value:
                issues.append(
                    f"{name}.{parameter}: expected {value}, actual {actual if isinstance(actual, (int, bool)) else 'missing/invalid'}"
                )
        if required.get("is_function_output") and not _boolean(
            field.get("is_function_output", False)
        ):
            issues.append(f"{name}.is_function_output: expected True, actual False")
    functions = description.get("functions") or []
    required_function = expected["functions"][0]
    functions = functions if isinstance(functions, list) else []
    function = next(
        (
            item
            for item in functions
            if isinstance(item, dict) and item.get("name") == "transcript_bm25"
        ),
        None,
    )
    if function is None:
        issues.append(
            "function transcript_bm25: expected BM25(chunk_text -> sparse_vector), actual missing"
        )
    else:
        for key in ("type", "input_field_names", "output_field_names"):
            if function.get(key) != required_function[key]:
                issues.append(
                    f"transcript_bm25.{key}: expected {required_function[key]}, actual different or missing"
                )
    if len(functions) != 1:
        issues.append(f"functions: expected exactly 1, actual {len(functions)}")
    for index in build_collection_indexes():
        required_index = index.to_dict()
        actual = [
            item
            for item in indexes
            if isinstance(item, dict) and item.get("field_name") == index.field_name
        ]
        if not actual:
            issues.append(
                f"{index.field_name}.index: expected {index.index_type}/{required_index['metric_type']}, actual missing"
            )
            continue
        details = actual[0]
        for key in ("index_type", "metric_type"):
            if details.get(key) != required_index[key]:
                actual_value = details.get(key)
                known = {
                    "AUTOINDEX",
                    "HNSW",
                    "IVF_FLAT",
                    "FLAT",
                    "SPARSE_INVERTED_INDEX",
                    "SPARSE_WAND",
                    "COSINE",
                    "IP",
                    "L2",
                    "BM25",
                }
                issues.append(
                    f"{index.field_name}.{key}: expected {required_index[key]}, actual {actual_value if isinstance(actual_value, str) and actual_value in known else 'unsupported/missing'}"
                )
        if details.get("state") != "Finished":
            state = details.get("state")
            issues.append(
                f"{index.field_name}.index_state: expected Finished, actual {state if isinstance(state, str) and state in {'None', 'Unissued', 'InProgress', 'Finished', 'Failed', 'Retry'} else 'missing/invalid'}"
            )
    return issues
