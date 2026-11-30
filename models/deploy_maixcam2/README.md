# MaixCAM 2 部署：ONNX → axmodel 转换输入（快照）

当前最佳候选 simreal_ft_lowlr_v1（`best.pt` SHA-256 `4e5feef1…21d8d`）转成 MaixCAM 2 的 axmodel，任务 D-10。

**状态（2026-11-30）**
- 已转换：在 `sipeed/pulsar2:3.3` 里运行 `build.sh`，目标 AX620E。量化后各输出与浮点模型的余弦相似度为 0.9993–0.99998。
- 已上板：MaixPy 4.12.5 能正常加载（自动选用 vnpu 版），30 张 s02_unseen30 图全部跑通。单次推理中位 19.5 ms；加上后处理和跨类别 NMS，中位 28 ms。
- 板上精度（s02_unseen30，30 张 313 个物块，诊断用，同一套严格实例得分）：**89.52%**，电脑上同一模型为 90.76%。板上漏检 4 个，重复 0 个，误报 2 个。差距在五棱柱 19/29（电脑 20）、圆锥 26/29（电脑 27）、球和圆柱各少 1 个，长方体反而多对 1 个。原因有两点：板上掩码是框内 1/4 分辨率，电脑用的是全分辨率掩码；另外有量化误差。同一张图（0048）两次运行，结果差 2 个，说明阈值附近的目标不稳定。
- 原始输出：`board_eval_s02/shape_seg_ft_lowlr_v1.zip`。打分脚本：`score_board.py`（需要 s02_unseen30 的标注，数据不随仓库提供）。

| 文件 | 说明 |
| --- | --- |
| `export.onnx` | 当前最佳候选（simreal_ft_lowlr_v1）导出、按 MaixPy YOLO11-seg 需要裁好 5 个输出的 ONNX，输入 640×480 |
| `make_export.py` | 裁输出的脚本：3 个检测头拼成 det0–2，加掩膜系数和原型图 |
| `config/npu.json`、`config/vnpu.json` | Pulsar2 量化/编译配置（目标 AX620E） |
| `datasets/train.tar` | 量化校准用的 40 张图。来自 pilot_s01，**只作校准，不能用于训练** |
| `build.sh` | 在 Pulsar2 Docker 里 `/data` 下运行，生成 `out/shape_seg_npu.axmodel` 和 `shape_seg_vnpu.axmodel` |
| `out/shape_seg.mud` | MaixPy 加载用的描述文件（9 个类别名、归一化参数） |
| `out/shape_seg_npu.axmodel`、`out/shape_seg_vnpu.axmodel` | 编译结果（NPU2 / NPU1），哈希见 `out/SHA256SUMS`。从 git 检出时要用原始 blob，autocrlf 不影响 axmodel，但会影响 .mud 的换行 |
| `board_eval.py` | 板上批量评估：输出框、类别、分数、掩码（.u8 原始字节）和耗时；在 MaixPy 的同类 NMS 之后再做一次跨类别 NMS |

板上部署：`.mud` 和两个 `.axmodel` 放在同一目录，`nn.YOLO11(model=".../shape_seg.mud")`；输入 640×480 RGB。MaixPy 自带的 NMS 只在同类内去重，跨类别 NMS 要在应用层另做（参考 `board_eval.py`）。离线评估里这一步对所有候选都 +0.6~2.5 个点。
