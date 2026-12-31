# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json
from pathlib import Path
from runpy import run_path
import pytest

ROOT = Path(__file__).resolve().parents[7]


def builder():
    return run_path(str(ROOT / 'experimental/simt/scripts/build_simt_descriptors.py'))


def test_full_catalog_missing_entire_correction_group_preserves_output(tmp_path):
    ns = builder()
    entries = ns['_load_entries']()
    entries = [
        e for e in entries
        if not (ns['_entry_meta'](e)['module'] == 'math_functions' and ns['_entry_meta'](e)['python_name'] == 'ilogbf')
    ]
    writer = ns['_write_descriptors']
    writer.__globals__['GENERATED_DIR'] = tmp_path
    existing = tmp_path / 'math_functions.json'
    existing.write_bytes(b'ORIGINAL')
    with pytest.raises(ValueError, match=r'Missing.*math_functions.ilogbf'):
        writer(entries)
    assert existing.read_bytes() == b'ORIGINAL'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['math_functions.json']


def test_partial_mode_is_explicit_and_reports_missing_groups():
    ns = builder()
    data = {}
    with pytest.warns(UserWarning, match='Partial.*correction'):
        skipped = ns['_correct_bounded_descriptors'](data, partial=True)
    expected = {
        r['module'] + '.' + r['python_name']
        for r in json.loads(ns['METADATA_CORRECTIONS_PATH'].read_text())['corrections']
    }
    assert set(skipped) == expected


def test_partial_mode_does_not_ignore_present_source_drift():
    ns = builder()
    data = {'math_functions': [{'python_name': 'ilogbf', 'params': ['wrong']}]}
    with pytest.raises(ValueError, match='input changed'):
        ns['_correct_bounded_descriptors'](data, partial=True)


@pytest.mark.parametrize('mode', ['missing', 'malformed', 'empty', 'optional'])
def test_supplemental_input_contract(tmp_path, mode):
    ns = builder()
    loader = ns['_load_supplemental_entries']
    p = tmp_path / 'supplement.json'
    loader.__globals__['SUPPLEMENTAL_DECLARATIONS_PATH'] = p
    if mode == 'missing':
        with pytest.raises(FileNotFoundError, match='supplemental'):
            loader()
    elif mode == 'malformed':
        p.write_text('{invalid')
        with pytest.raises(json.JSONDecodeError):
            loader()
    elif mode == 'empty':
        p.write_text(json.dumps({'schema_version': 1, 'entries': []}))
        assert loader() == []
    else:
        assert loader(optional=True) == []


def test_missing_required_supplement_does_not_touch_generated_catalog(tmp_path):
    ns = builder()
    main = ns['main']
    main.__globals__['SUPPLEMENTAL_DECLARATIONS_PATH'] = tmp_path / 'missing.json'
    out = tmp_path / 'generated'
    out.mkdir()
    existing = out / 'example.json'
    existing.write_bytes(b'ORIGINAL')
    main.__globals__['GENERATED_DIR'] = out
    with pytest.raises(FileNotFoundError, match='supplemental'):
        main()
    assert existing.read_bytes() == b'ORIGINAL' and len(list(out.iterdir())) == 1


@pytest.mark.parametrize('kind', ['partial', 'optional'])
def test_generation_opt_in_requires_actual_bool(tmp_path, kind):
    ns = builder()
    with pytest.raises(TypeError, match=kind + '.*bool'):
        if kind == 'partial':
            ns['_correct_bounded_descriptors']({}, partial='false')
        else:
            ns['_load_supplemental_entries'].__globals__['SUPPLEMENTAL_DECLARATIONS_PATH'] = tmp_path / 'missing.json'
            ns['_load_supplemental_entries'](optional='false')
