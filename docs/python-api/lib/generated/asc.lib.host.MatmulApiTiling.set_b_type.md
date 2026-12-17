# asc.lib.host.MatmulApiTiling.set_b_type

#### MatmulApiTiling.set_b_type(self: libhost.MatmulApiTilingBase, pos: libhost.TPosition, type: libhost.CubeFormat, data_type: libhost.DataType, is_trans: bool) → int

设置B矩阵的位置，数据格式，数据类型，是否转置等信息，这些信息需要和kernel侧的设置保持一致。

**对应的Ascend C函数原型**

```c++
int32_t SetBType(TPosition pos, CubeFormat type, DataType dataType, bool isTrans = false)
```

**参数说明**

- pos：B矩阵所在的buffer位置。
- type：B矩阵的数据格式。
- data_type：B矩阵的数据类型。
- is_trans：B矩阵是否转置。

**返回值说明**

-1表示设置失败； 0表示设置成功。

**调用示例**

```python
import asc
import asc.lib.host as host
ascendc_platform = host.get_ascendc_platform()
tiling = host.MatmulApiTiling(ascendc_platform)
tiling.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT16, False)
# 设置B矩阵，buffer位置为GM，数据格式为ND，数据类型为bfloat16，默认不转置
tiling.set_b_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT16, False)
tiling.set_c_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
tiling.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
tiling.set_shape(1024, 1024, 1024)
tiling.set_org_shape(1024, 1024, 1024)
tiling.enable_bias(True)
tiling.set_buffer_space(-1, -1, -1)
tiling_data = asc.adv.TCubeTiling()
ret = tiling.get_tiling(tiling_data)
```
