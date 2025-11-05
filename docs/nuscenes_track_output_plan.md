# nuScenes Track 输出实现方案（与 Waymo 一致的格式）

## 目标
- 在 `script/nuscenes/nusc_converter.py` 中实现与 Waymo `waymo_converter.py` 相同的 track 输出能力。
- 生成以下 4 类产物，并与 Waymo 的格式保持一致：
  - `track/track_info.txt`
  - `track/track_camera_vis.json`
  - `track/track_ids.json`
  - `track/track_vis.mp4`

## 输出规范
- `track_info.txt`
  - 表头：`frame_id track_id object_class alpha box_height box_width box_length box_center_x box_center_y box_center_z box_heading speed`
  - 每行一条目标记录，字段含义与 Waymo 保持一致：
    - `frame_id`：6 位零填充字符串（例如 `000123`）
    - `track_id`：跨帧连续整数 ID（从 0 递增）
    - `object_class`：归一到 `vehicle/pedestrian/cyclist/misc`
    - `alpha`：固定 `-10`（与 Waymo 同步的占位）
    - `box_*`：3D 框尺寸与中心位姿（以车辆/LiDAR 坐标系为基准）
    - `box_heading`：绕 Z 轴的朝向弧度值
    - `speed`：目标速度（m/s），优先使用注释；若缺失则估计或置 0
- `track_camera_vis.json`
  - 结构：`{track_id: {frame_id: [camera_indices...]}}`
  - 相机索引约定（与脚本现有 `CAM_NUMBER_DICT` 一致）：
    - `CAM_FRONT → 0`
    - `CAM_FRONT_LEFT → 1`
    - `CAM_FRONT_RIGHT → 2`
    - `CAM_BACK → 3`
    - `CAM_BACK_LEFT → 4`
    - `CAM_BACK_RIGHT → 5`
- `track_ids.json`
  - 结构：`{nuscenes_instance_token: track_id}`
  - 将 nuScenes 的 `instance_token` 映射到连续的 `track_id`
- `track_vis.mp4`
  - 逐帧拼接三路前向相机图（`CAM_FRONT_LEFT`、`CAM_FRONT`、`CAM_FRONT_RIGHT`）为一张横图
  - 对满足 `valid.all()` 的 3D 框在对应相机图上绘制线框
  - 帧率 `24 fps`

## 输入与依赖
- 默认使用现有 `--pickle_file` 中的 `data_infos`：
  - 若 `data_infos` 提供了 3D 框与 `instance_token`，直接使用
  - 若不提供 3D 框，则增加可选参数使用 nuScenes 官方 SDK：
    - `--nuscenes_root`（数据根路径）
    - `--nuscenes_version`（如 `v1.0-mini`）
- 按你的规则，从项目根目录运行脚本，并保留“verbose”打印（满足规则 6/7）

## 数据模型与 ID 映射
- 每帧对象字典项包含：
  - `length, width, height`
  - `center_x, center_y, center_z`
  - `heading`（绕 Z 轴）
  - `class_name`（Vehicle / Pedestrian / Cyclist / 其他）
  - `instance_token`（跨帧唯一）
  - `velocity`（如有；若无则估计）
- 维护 `object_ids_map: {instance_token: track_id}`，递增分配连续 `track_id`

## 坐标系约定与转换
- 统一在 LiDAR（车辆）坐标系下进行 3D 框角点计算与相机投影：
  - 若注释在全局坐标或摄像机坐标，需要使用 `ego_pose` 与传感器标定进行级联变换到 LiDAR 坐标
- 相机外参与内参：
  - 外参：使用已保存的 `extrinsics/{cam_id}.txt`（sensor→LiDAR 的 4×4 矩阵），在代码中取其逆得到 `lidar→sensor`（或直接使用已有 `get_lidar2cam_transform`）
  - 内参：使用 `intrinsics/{cam_id}.txt`（Waymo 风格的 9 参数或 3×3），转换为 `K`（3×3）

## 投影与可见性判断
- 生成 3D 框 8 个角点（以 LiDAR 坐标）：
  - 使用尺寸与中心位姿、绕 Z 的旋转，构造 `4×4` 位姿矩阵并左乘角点的齐次坐标
- 投到相机：`points_cam = lidar2cam @ points_lidar_homo`
  - 有效点：`Z > 0`
  - 投影：`uv = K @ points_cam[:3]`，再除以 `Z` 得到像素坐标
  - 边界判定：落入图像大小范围（宽高从实际图或内参确定）
- 可见性：
  - 若角点中 `valid.any()`，则该相机加入 `visibility` 列表
  - 若 `valid.all()`，则在该相机图像上绘制 3D 框线框用于 `track_vis.mp4`

## 速度估计（缺失时）
- 优先使用注释里的速度（若提供）
- 否则：用相邻帧中心位置差分与时间戳估计 `speed = ||Δpos|| / Δt`
  - 起始帧（或缺少前一帧时）速度置为 `0`

## 类别映射
- `Vehicle → vehicle`
- `Pedestrian → pedestrian`
- `Cyclist → cyclist`
- 其他（如 `Traffic_cone/Barrier/Bus/Truck` 等）统一归为 `misc`（可后续细分）

## 代码改动（函数级别，含注释）
- 在 `script/nuscenes/nusc_converter.py` 中新增：
  - `load_annotations_for_frame(sample_info, sdk_ctx=None)`：读取并返回本帧的目标列表（支持从 `pickle` 或 SDK）
  - `build_box_corners(length, width, height, center, heading)`：返回 8 个角点（LiDAR 坐标），以及 4×4 位姿矩阵
  - `project_box_to_camera(corners_lidar, lidar2cam, K, img_shape)`：返回像素坐标数组与 `valid` 掩码
  - `estimate_speed(prev_center, curr_center, dt)`：差分估计速度（m/s）
  - `write_track_outputs(track_dir, track_rows, visibility_dict, object_ids_map, vis_frames)`：写 `txt/json/mp4`
- 在 `process_sequence()`：
  - 初始化 `track_dir` 与缓存结构（`object_ids_map`, `visibility_dict`, `vis_frames`, `track_rows`, `prev_centers_map`）
  - 逐帧：
    - 调用 `load_annotations_for_frame(...)` 获取目标列表
    - 为每个 `instance_token` 分配/获取 `track_id`
    - 针对 6 个相机做投影与可见性判断，收集 `visibility_dict[track_id][frame_id]`
    - 三前向相机满足 `valid.all()` 的绘制线框并拼接到 `vis_frames`
    - 计算/估计速度并追加 `track_info` 行到 `track_rows`
  - 循环结束后写四类产物

## 健壮性与边界处理
- 缺图或尺寸未知：跳过该相机绘制，仍计算其可见性（若有图像尺寸则判边界，否则仅判 `Z>0`）
- 注释坐标系不一致：统一转换到 LiDAR 坐标系后再投影
- 长序列的视频内存：若帧数较大可切换为流式写出（先采用列表写出，后续按需优化）

## 运行方式（项目根目录执行）
- 使用 `pickle` 数据：
  - `python script/nuscenes/nusc_converter.py --pickle_file /path/to/nuscenes_infos.pkl --save_dir /home/zhao/workspace/street_gaussians/data/nuscenes/gs_scenes --max_samples 50`
- 使用 nuScenes SDK（当 `pickle` 不含 3D 框时）：
  - `python script/nuscenes/nusc_converter.py --pickle_file /path/to/nuscenes_infos.pkl --save_dir /home/zhao/workspace/street_gaussians/data/nuscenes/gs_scenes --nuscenes_root /path/to/nuscenes --nuscenes_version v1.0-mini --max_samples 50`

## 与项目规则的一致性
- 生成的新代码将添加“函数级注释”（规则 2）
- demo/示例脚本仍放在 `examples/`（本次不涉及新 demo，规则 3）
- 源码修改都在既有脚本下，不新增无关目录（规则 4/5 在需要时遵循）
- 运行与测试均从项目根目录，并保持打印信息（规则 6/7）
- 临时文件（若需要）放到 `cache/`（规则 8）

## 后续扩展
- 按需细化 `object_class` 的映射（如区分 `bus/truck/cone/barrier`）
- 增加 `track_info_castrack.*` 的兼容分支（若将来需要外部 tracker 的结果）
- 视频写出采用流式接口，降低大规模序列的内存占用