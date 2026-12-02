"""Regex rename rules for families whose Diffusers names differ from native ones by pattern.

A rule is a compiled pattern that must match the whole key plus a replacement template.
Keys are renamed one by one; the first matching rule wins, so there is no order-dependent
chain of substring replacements to get wrong.
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping

Rule = tuple["re.Pattern[str]", str]

PARAM = r"\.(?:weight|bias)"


def table_rules(table: Mapping[str, str], prefix: str = "", suffix: str = PARAM, to_prefix: str = r"\g<pre>") -> list[Rule]:
    """Rules for literal module renames `src -> dest` under a regex `prefix`.

    The prefix and suffix are carried over unchanged, e.g. with prefix r"blocks\\.\\d+\\."
    the entry "attn1.to_q" -> "self_attn.q" renames "blocks.7.attn1.to_q.bias" to
    "blocks.7.self_attn.q.bias". Use suffix="" for bare parameters (no ".weight").
    When the prefix is renamed too, name its varying parts and pass `to_prefix` as a template
    over them: prefix r"transformer_blocks\\.(?P<i>\\d+)\\.", to_prefix r"double_blocks.\\g<i>.".
    """
    return [(re.compile(f"(?P<pre>{prefix}){re.escape(src)}(?P<post>{suffix})"),
             to_prefix + dest.replace("\\", "\\\\") + r"\g<post>")
            for src, dest in table.items()]


def rename_keys(keys: Iterable[str], rules: Iterable[Rule]) -> dict[str, str]:
    """source -> dest for every key some rule matches in full. Unmatched keys are left out,
    so the planner reports them instead of passing them through under a wrong name."""
    rules = list(rules)
    out: dict[str, str] = {}
    for key in keys:
        for pattern, template in rules:
            m = pattern.fullmatch(key)
            if m:
                out[key] = m.expand(template)
                break
    return out
