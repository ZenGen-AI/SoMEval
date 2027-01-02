"""
LLM 工具函数

提取自 LLMClient 的通用工具函数。
"""

import json
import re
from typing import Any, Dict, Optional, Type

from pydantic import BaseModel


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """从文本中提取 JSON 字典对象。

    提取顺序（避免非贪婪正则截获嵌套 JSON 里的内层子对象，且绝不从根数组或截断草稿中偷取子对象）：
    1. 直接解析整个文本（要求为 dict）
    2. 提取 ```json ... ``` 代码块（要求为 dict；合法非 dict JSON 代码块跳过不降级偷取）
    3. 使用 JSONDecoder.raw_decode 从左到右仅在顶层扫描平衡 JSON 对象，跳过根数组，遇截断对象立即中止
    """
    text = text.strip()
    if not text:
        return None

    # 尝试 1: 直接解析整个文本（合法非 dict JSON 如数组 [...] 直接拒收，不从数组中偷取子对象）
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    # 尝试 2: 提取 ```json ... ``` 代码块
    matches = re.findall(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    saw_non_dict_fenced = False
    for match in matches:
        try:
            parsed = json.loads(match.strip())
            if isinstance(parsed, dict):
                return parsed
            saw_non_dict_fenced = True
        except json.JSONDecodeError:
            continue
    if saw_non_dict_fenced and not any(
        re.search(r"^\s*\{", m) for m in matches
    ):
        return None

    # 尝试 3: 仅在顶层扫描完整 JSON 对象；跳过完整顶层数组，禁止钻入未闭合/截断的 JSON 对象或数组中偷取内层草稿。
    decoder = json.JSONDecoder()
    best_obj: Optional[Dict[str, Any]] = None
    best_span = -1
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch == "[":
            try:
                _, end = decoder.raw_decode(text, idx)
                idx = end
                continue
            except json.JSONDecodeError:
                if re.match(r"\[\s*[\{\[\"\-\d]", text[idx:]):
                    break
                idx += 1
                continue
        if ch == "{":
            try:
                parsed, end = decoder.raw_decode(text, idx)
                if isinstance(parsed, dict) and (end - idx) > best_span:
                    best_obj = parsed
                    best_span = end - idx
                idx = end
                continue
            except json.JSONDecodeError:
                # 若是 JSON 对象起始（{"...）却截断/损坏，禁止继续向内部扫描，防止提取内层草稿对象。
                if re.match(r"\{\s*\"", text[idx:]):
                    break
                idx += 1
                continue
        idx += 1
    return best_obj


def _format_schema_node(
    node: Dict[str, Any],
    defs: Dict[str, Any],
    indent: int = 2,
    seen: Optional[set] = None,
) -> list:
    """递归格式化 JSON Schema 节点（支持 $ref/$defs、items、anyOf/oneOf、additionalProperties）。"""
    seen = set() if seen is None else set(seen)
    prefix = " " * indent
    if "$ref" in node:
        ref_name = str(node["$ref"]).split("/")[-1]
        if ref_name in defs and ref_name not in seen:
            seen.add(ref_name)
            return _format_schema_node(defs[ref_name], defs, indent=indent, seen=seen)
        return [f"{prefix}<{ref_name}>"]

    lines = []
    properties = node.get("properties")
    if isinstance(properties, dict):
        required = set(node.get("required") or [])
        for field_name, field_schema in properties.items():
            req_str = " (required)" if field_name in required else " (optional)"
            desc = field_schema.get("description", "")
            type_desc, nested_lines = _describe_field_schema(field_schema, defs, indent + 2, seen)
            suffix = f" - {desc}" if desc else ""
            lines.append(f"{prefix}{field_name}: {type_desc}{req_str}{suffix}")
            lines.extend(nested_lines)
    return lines


def _describe_field_schema(
    field_schema: Dict[str, Any],
    defs: Dict[str, Any],
    indent: int,
    seen: set,
) -> tuple:
    if "$ref" in field_schema:
        ref_name = str(field_schema["$ref"]).split("/")[-1]
        target = defs.get(ref_name)
        if isinstance(target, dict) and ref_name not in seen:
            nested = _format_schema_node(target, defs, indent=indent, seen=seen | {ref_name})
            return f"object ({ref_name})", nested
        return ref_name, []

    if "enum" in field_schema:
        return f"one of: {', '.join(repr(v) for v in field_schema['enum'])}", []

    for union_key in ("anyOf", "oneOf"):
        variants = field_schema.get(union_key)
        if isinstance(variants, list):
            parts = []
            nested_all = []
            for variant in variants:
                t_desc, n_lines = _describe_field_schema(variant, defs, indent, seen)
                parts.append(t_desc)
                nested_all.extend(n_lines)
            return " | ".join(parts), nested_all

    field_type = field_schema.get("type", "any")
    if field_type == "array" and isinstance(field_schema.get("items"), dict):
        item_desc, item_nested = _describe_field_schema(field_schema["items"], defs, indent, seen)
        return f"array of {item_desc}", item_nested

    if field_type == "object":
        if isinstance(field_schema.get("properties"), dict):
            return "object", _format_schema_node(field_schema, defs, indent=indent, seen=seen)
        add_props = field_schema.get("additionalProperties")
        if isinstance(add_props, dict):
            val_desc, val_nested = _describe_field_schema(add_props, defs, indent, seen)
            return f"object<string, {val_desc}>", val_nested

    return str(field_type), []


def format_schema_for_prompt(response_object: Type[BaseModel]) -> str:
    """将 Pydantic Schema（含嵌套 $defs/items/anyOf）格式化为可读的描述。"""
    schema_dict = response_object.model_json_schema()
    defs = schema_dict.get("$defs") or schema_dict.get("definitions") or {}
    lines = ["Schema:"]
    lines.extend(_format_schema_node(schema_dict, defs, indent=2))
    return "\n".join(lines)


def build_extra_body(top_k: Optional[int], enable_thinking: Optional[bool]) -> Dict[str, Any]:
    """构建 API 调用的 extra_body 参数。

    Args:
        top_k: Top-k 采样参数（None 时不下发，兼容不支持 top_k 的端点）
        enable_thinking: 是否启用思考模式（仅显式 False 时下发关闭标记）

    Returns:
        extra_body 字典
    """
    extra_body: Dict[str, Any] = {}
    if top_k is not None:
        extra_body["top_k"] = top_k
    if enable_thinking is False:
        extra_body["enable_thinking"] = False
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}
    return extra_body
