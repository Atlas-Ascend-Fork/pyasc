# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from unittest.mock import patch

import pytest

from asc.runtime import config

ASCEND950DT_PLATFORMS = tuple(platform for platform in config.Platform if platform.value.startswith("Ascend950DT_95"))


def test_set_platform_model_unavailable_error_interpolates_soc_version():
    soc = config.Platform.Ascend910B3
    with patch.object(config.rt, "is_available", return_value=False), \
         patch.object(config.rt, "use_model"), \
         patch.object(config.rt, "set_soc_version"):
        with pytest.raises(RuntimeError) as exc_info:
            config.set_platform(config.Backend.Model, soc_version=soc, check=True)

    msg = str(exc_info.value)
    assert f"simulator/{soc.value}/lib" in msg
    assert "{soc_version.value}" not in msg


@pytest.mark.parametrize("soc", ASCEND950DT_PLATFORMS)
def test_set_platform_npu_autodetects_ascend950dt(soc):
    with patch.object(config.rt, "current_platform", return_value=soc.value), \
         patch.object(config.rt, "use_npu"), \
         patch.object(config.rt, "set_soc_version"), \
         patch.object(config.rt, "set_device"), \
         patch.object(config.rt, "is_available", return_value=True):
        config.set_platform(config.Backend.NPU, device_id=3)

        config.rt.use_npu.assert_called_once_with()
        config.rt.set_soc_version.assert_called_once_with(soc)
        config.rt.set_device.assert_called_once_with(3)


@pytest.mark.parametrize("soc", ASCEND950DT_PLATFORMS)
def test_ascend950dt_uses_c310(soc):
    assert config.platform_to_arch(soc) == config.CompilationArch.C310
