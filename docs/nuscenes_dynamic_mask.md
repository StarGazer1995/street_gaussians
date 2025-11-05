**目的与范围**
- 将 Waymo 动态掩码生成机制在 `script/nuscenes/nusc_converter.py` 中对齐实现，用于生成每帧每相机的二值掩码并保存到 `dynamic_mask/` 目录。
- 以“最小测试量”直接运行程序进行验证，不提供单独示例脚本。

**输出产物**
- 掩码目录：`<save_dir>/dynamic_mask/`
- 文件命名：`{frame_id}_{cam_id}.png`（`frame_id` 六位零填充；`cam_id` 0..5 对应 `CAM_FRONT` 等六路相机）。
- 像素值：前景 255，背景 0。

**相机映射**
- `CAM_FRONT:0`，`CAM_FRONT_LEFT:1`，`CAM_FRONT_RIGHT:2`，`CAM_BACK:3`，`CAM_BACK_LEFT:4`，`CAM_BACK_RIGHT:5`。

**设计概述**
- 在现有 `process_sequence(...)` 主循环中，复用已实现的目标框构建、相机投影与速度估计逻辑：
  - 目标来源：`load_annotations_for_frame(sample_info)`。
  - 框角点：`build_box_corners(...)`。
  - 投影判定：`project_box_to_camera(corners, lidar2cam, K, img_shape)`。
  - 速度：优先用注释自带 `velocity`；否则用 `estimate_speed(...)`（基于上一帧中心与时间戳差）。
- 每帧初始化 6 个相机的空白掩码；对速度超过阈值的目标，将其 3D 框投影到各相机并在掩码上填充。
- 保存 PNG 掩码到 `dynamic_mask/`，命名与 Waymo 对齐。

**算法流程**
- 帧级：
  - 初始化 `masks[cam_id] = np.zeros((H,W), np.uint8)`，从已保存的图像读取尺寸。
  - 收集当帧目标 `objs`，按 `--track_classes` 过滤类别。
  - 对每个目标：
    - 计算 `speed`：若注释提供且>0则直接使用，否则用 `estimate_speed(...)`。
    - 若 `speed < 1.0` m/s 跳过（静态）。
    - 生成 3D 框角点 `corners`。
    - 遍历 6 相机：
      - 取 `(lidar2cam, K, img_shape)`；调用 `project_box_to_camera(...)` 获取 2D 角点与有效角点掩码。
      - 根据可见角点构造 2D 多边形并栅格化为掩码；将前景赋值为 255（累积 OR）。
  - 逐相机保存：`dynamic_mask/{frame_id}_{cam_id}.png`。

**参数与约定**
- 速度阈值：`1.0` m/s（与 Waymo 保持一致）。
- 图像尺寸：从已保存的相机图像 `images/{frame_id}_{cam_id}.jpg` 读取。
- 类别过滤：沿用 `--track_classes`（例如 `vehicle,pedestrian,cyclist`）。

**一致性与注意事项**
- 坐标系：框中心与朝向应与 `build_box_corners`、`project_box_to_camera` 所用的坐标定义一致（lidar→cam 变换后深度为正）。
- 可见性：仅在 `valid` 角点存在时参与掩码绘制；避免越界写入。
- 文件结构：输出与现有保存结构并行，不影响其他产物（images、poses、projections 等）。

**性能与存储**
- 掩码为单通道 PNG；对 6×`max_samples` 最小运行量，存储开销小。
- 运行时间主要受投影与栅格化成本影响，随帧数线性增长。

**最小化运行步骤**
- 在项目根目录执行以下命令（直接运行程序，处理少量样本）：
  - `python script/nuscenes/nusc_converter.py --pickle_file /home/zhao/workspace/SparseDrive/data/infos/nuscenes_infos_val.pkl --save_dir ./data/nuscenes/gs_scenes --start_idx 0 --max_samples 3 --track_classes vehicle,pedestrian,cyclist`
- 说明：
  - `--max_samples 3` 控制最小处理量；可按需调整。
  - `--track_classes` 限定生成掩码的目标类别集合。
  - 若已有 `images/` 输出，将在同级目录生成 `dynamic_mask/` 并保存掩码。

**验证要点**
- 掩码文件存在：检查 `dynamic_mask/{frame_id}_{cam_id}.png` 是否生成（数量应为帧数×6）。
- 像素值：随机抽查文件，前景应为 255，背景为 0。
- 命名与编号：`frame_id` 六位零填充，`cam_id` 与相机对应关系正确。

**后续集成**
- 若下游读取器需要同步加载 nuScenes 掩码，可参考 Waymo 加载器路径组织，将 `dynamic_mask/` 作为可选输入源接入。

**附注**
- 本文档面向直接运行与验证流程；实现细节应集中在 `nusc_converter.py` 内主循环，复用既有函数与数据流，不引入新示例脚本。