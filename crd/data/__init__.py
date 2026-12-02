"""Standard JSONL problem schema and n-gram decontamination utilities.

Expected input JSONL schema (one problem per line):
{"id": str, "domain": "math"|"code"|"logic"|"stem", "problem": str,
 "answer": str|None, "tests": {"inputs": [...], "outputs": [...], "fn_name"?: str}|None, "meta": {...}}
"""
