# MaixCAM 2 形状分割模型：simreal_ft_lowlr_v1

- 来源权重：`runs/experiments/simreal_ft_lowlr_v1/train/weights/best.pt`（SHA-256 `4e5feef1…21d8d`），s02_unseen30 诊断得分 90.76%（开跨类别去重）。
- 输入：640×480 RGB；9 类：cylinder, cube, cuboid, tri_prism, pent_prism, hex_prism, cone, tetrahedron, sphere。
- 转换：Ultralytics 8.4.194 导出 ONNX（opset 17），`make_export.py` 裁成 MaixPy YOLO11 分割「模式 1」要的 5 个输出：三个尺度的 box+cls（各 73 通道）、掩码系数 1×32×6300、原型 1×32×120×160。与原 ONNX 逐项比对一致。
- Pulsar2：`sipeed/pulsar2:3.3`，目标 AX620E，`build.sh`（NPU2 和 NPU1 两份）。校准用 pilot_s01 的 40 张 640×480 图，MinMax。量化后各输出与浮点的余弦相似度为 0.9993–0.99998。
- 板上部署：把 `shape_seg.mud`、两个 `.axmodel` 放到同一目录，`nn.YOLO11(model=".../shape_seg.mud")`。MaixPy 自带的 NMS 只在同类内去重，跨类别去重要在应用层另做一次（见 `board_eval.py`）。
- `board_eval.py`：在板上批量跑一组图片，导出框、类别、分数、掩码和耗时，用来和电脑结果对比。
- 状态：2026-11-30 已在板上加载（MaixPy 4.12.5 选用 vnpu 版），30 张诊断图全部跑通；单次推理中位 19.5 ms，含后处理和跨类去重中位 28 ms。精度对比进行中。
