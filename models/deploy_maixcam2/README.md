# MaixCAM 2 部署：ONNX → axmodel 转换输入（快照）

2026-11-30 从项目共享文件夹 `deploy-maixcam2/` 收进仓库，是模型线程做 D-10（板上部署）时的转换输入。**转换结果（axmodel）还没有，板上测速和精度对比也没做**；转完后由模型线程补到 `out/` 并更新本文件。

| 文件 | 说明 |
| --- | --- |
| `export.onnx` | 当前最佳候选（simreal_ft_lowlr_v1）导出、按 MaixPy YOLO11-seg 需要裁好 5 个输出的 ONNX，输入 640×480 |
| `make_export.py` | 裁输出的脚本：3 个检测头拼成 det0–2，加掩膜系数和原型图 |
| `config/npu.json`、`config/vnpu.json` | Pulsar2 量化/编译配置（目标 AX620E） |
| `datasets/train.tar` | 量化校准用的 40 张图。来自 pilot_s01，**只作校准，不能用于训练** |
| `build.sh` | 在 Pulsar2 Docker 里 `/data` 下运行，生成 `out/shape_seg_npu.axmodel` 和 `shape_seg_vnpu.axmodel` |
| `out/shape_seg.mud` | MaixPy 加载用的描述文件（9 个类别名、归一化参数） |

板上后处理记得用跨类别 NMS（agnostic），离线评估里这一步对所有候选都 +0.6~2.5 个点。
