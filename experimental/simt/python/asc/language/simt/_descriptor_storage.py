# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Lossless descriptor storage codec; handwritten and independent of frontend semantics.

Only storage is normalized. Missing keys and explicit empty/false values remain
distinct. entry_order records API references in the original global candidate
sequence; each reference consumes the next candidate within that API group.
"""

from copy import deepcopy
import json


def _json_value(value):
    # Python equality alone equates False/0 and 1/1.0. JSON types must survive.
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def pack_descriptors(module, entries):
    """Group a flat runtime sequence without interpreting any descriptor field."""
    apis = {}
    order = []
    for entry in entries:
        if entry["module"] != module:
            raise ValueError("Descriptor module differs from its storage envelope")
        name = entry["python_name"]
        apis.setdefault(name, []).append(entry)
        order.append(name)

    payload = {"schema_version": 1, "module": module}
    envelope_keys = {"module", "python_name"}
    if entries and all("header" in entry and _json_value(entry["header"]) == _json_value(entries[0].get("header"))
                       for entry in entries):
        payload["header"] = deepcopy(entries[0]["header"])
        envelope_keys.add("header")

    groups = {}
    for name, candidates in apis.items():
        common = {
            key: deepcopy(value)
            for key, value in candidates[0].items()
            if key not in envelope_keys and all(key in candidate and _json_value(candidate[key]) == _json_value(value)
                                                for candidate in candidates)
        }
        groups[name] = {
            "common":
            common,
            "candidates": [{
                key: deepcopy(value)
                for key, value in candidate.items()
                if key not in envelope_keys and key not in common
            }
                           for candidate in candidates],
        }
    payload["apis"] = groups
    payload["entry_order"] = order
    return payload


def hydrate_descriptors(payload):
    """Return the legacy runtime dictionaries, including their original order.

    Shared storage fields are copied per candidate, so nested metadata retains
    the independent ownership it had when each flat JSON entry was decoded.
    """
    if "schema_version" not in payload:
        entries = payload["entries"]
        if not isinstance(entries, list):
            raise ValueError("Flat descriptor entries must be a list")
        return deepcopy(entries)
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("Unsupported descriptor schema_version")
    if not isinstance(payload.get("module"), str):
        raise ValueError("Compact descriptors require a module")
    apis = payload.get("apis")
    order = payload.get("entry_order")
    if not isinstance(apis, dict) or not isinstance(order, list):
        raise ValueError("Compact descriptors require apis and entry_order")

    envelope = {"module": payload["module"]}
    if "header" in payload:
        envelope["header"] = payload["header"]
    reserved = set(envelope) | {"python_name"}
    groups = {}
    for name, group in apis.items():
        if not isinstance(name, str) or not isinstance(group, dict):
            raise ValueError("Invalid descriptor API group")
        common = group.get("common")
        candidates = group.get("candidates")
        if not isinstance(common, dict) or not isinstance(candidates, list) or not candidates:
            raise ValueError("An API group requires common and nonempty candidates")
        if reserved.intersection(common):
            raise ValueError("Common fields overlap the descriptor envelope")
        entries = []
        for candidate in candidates:
            if not isinstance(candidate, dict) or (reserved | set(common)).intersection(candidate):
                raise ValueError("Candidate fields overlap inherited descriptor fields")
            entries.append(deepcopy({**envelope, "python_name": name, **common, **candidate}))
        groups[name] = entries

    positions = dict.fromkeys(groups, 0)
    entries = []
    for name in order:
        if not isinstance(name, str) or name not in groups or positions[name] >= len(groups[name]):
            raise ValueError("Invalid descriptor entry_order reference")
        entries.append(groups[name][positions[name]])
        positions[name] += 1
    if any(positions[name] != len(candidates) for name, candidates in groups.items()):
        raise ValueError("Descriptor entry_order omits candidates")
    return entries
