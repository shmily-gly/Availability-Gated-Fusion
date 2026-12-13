# YOLOMM 多模态 YAML 分类说明

`mm/` 目录采用 task-first 布局，目标是避免任务、模型族、结构改造类型混在同一层。

## 目录范式

```text
ultralytics/cfg/models/mm/<task>/<family>/<variant-family>/<yaml>
```

- `task`：真实模型任务，只使用 `detect/obb/segment/semseg/pose/classify`。
- `family`：YOLO 模型族，只使用 `yolo11/yolo26/yolov8/yolov9/yolov10/yolov5`。
- `variant-family`：结构改造意图，只使用 `base/backbone/neck/head/fusion/attention/extraction/change/sample`。

## 归档规则

- `base`：early/mid/late/residual/asymmetric/p2 等基础构型。
- `backbone`：stem 或 backbone 路径级变体。
- `neck`：FPN/PAN/Neck 增强或替换。
- `head`：检测头、分割头、OBB/Pose 等任务头变体。
- `fusion`：融合层级、残差融合、RFF/UMIS/FDFEF 等融合范式变体。
- `attention`：attention 模块实验。
- `extraction`：C3k2/C2PSA 等特征提取模块替换。
- `change`：变化检测、跨模态变化感知或强融合模块实验。
- `sample`：采样模块或教学/验证样例。

## 新增约束

- 新增 YAML 不允许放在 `mm/` 根目录。
- 不允许恢复 `Head/`、`Neck/` 这类大写旧目录。
- YAML basename 必须全局唯一，避免 `YOLOMM('xxx.yaml')` 递归搜索时出现多匹配。
- bare filename 加载仍然是支持路径，例如 `YOLOMM('yolo11n-mm-mid.yaml')`。
