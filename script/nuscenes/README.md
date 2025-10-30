# nuScenes LiDAR Projection Converter

这个脚本实现了类似于Waymo转换器的功能，用于记录nuScenes数据集中每个激光雷达点在各个相机中的投影位置。

## 功能特性

- **多相机投影**: 支持nuScenes的6个相机（CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_RIGHT, CAM_BACK_LEFT）
- **精确投影**: 使用相机内参和外参进行3D到2D的精确投影
- **数据格式兼容**: 生成与Waymo类似的投影数据格式，便于后续处理
- **边界过滤**: 自动过滤图像边界外和相机后方的点
- **深度信息**: 记录每个投影点的深度值

## 使用方法

### 基本用法

```bash
# 处理少量样本进行测试
python script/nuscenes/nusc_converter.py --max_samples 10

# 处理指定范围的样本
python script/nuscenes/nusc_converter.py --start_idx 0 --end_idx 100

# 指定输入和输出路径
python script/nuscenes/nusc_converter.py \
    --pickle_file /path/to/nuscenes_infos.pkl \
    --save_dir /path/to/output \
    --max_samples 50
```

### 参数说明

- `--pickle_file`: nuScenes信息文件路径（默认: `/home/zhao/workspace/SparseDrive/data/infos/nuscenes_infos_val.pkl`）
- `--save_dir`: 输出目录（默认: `./nuscenes_processed`）
- `--start_idx`: 开始帧索引（默认: 0）
- `--end_idx`: 结束帧索引（默认: None，自动确定）
- `--max_samples`: 最大处理样本数（默认: 10，用于测试）

## 输出格式

### 文件结构
```
nuscenes_processed/
└── pointcloud.npz
    ├── pointcloud: dict {frame_id: (N, 3) 3D点云}
    └── camera_projection: dict {frame_id: (N, 36) 投影数据}
```

### 投影数据格式

每个激光雷达点的投影数据为36维向量，按相机顺序排列：

```
[CAM_FRONT投影(6维)] + [CAM_FRONT_RIGHT投影(6维)] + ... + [CAM_BACK_LEFT投影(6维)]
```

每个相机的6维投影数据格式：
```
[cam_id, x_coord, y_coord, depth, valid_flag, reserved]
```

- `cam_id`: 相机ID（0-5）
- `x_coord, y_coord`: 图像坐标（像素）
- `depth`: 深度值（米）
- `valid_flag`: 有效标志（1=有效，-1=无效）
- `reserved`: 保留字段（-1）

## 与Waymo格式的对比

| 特性 | Waymo | nuScenes (本实现) |
|------|-------|------------------|
| 投影数据维度 | (N, 6) | (N, 36) |
| 相机数量 | 5 | 6 |
| 数据格式 | [cam1_id, x1, y1, cam2_id, x2, y2] | [cam_id, x, y, depth, valid, reserved] × 6 |
| 深度信息 | 无 | 有 |
| 多相机投影 | 同一点可投影到多个相机 | 每个相机独立列 |

## 验证和可视化

使用验证脚本检查生成的数据：

```bash
python script/nuscenes/verify_projection.py
```

这将：
- 验证数据格式的正确性
- 分析每个相机的投影统计信息
- 生成投影可视化图像

## 技术细节

### 坐标变换流程

1. **加载数据**: 从pickle文件读取激光雷达点云和相机标定信息
2. **图像尺寸获取**: 自动从相机数据路径读取实际图像尺寸
3. **坐标变换**: 使用`sensor2lidar`变换矩阵将点云从激光雷达坐标系变换到相机坐标系
4. **深度过滤**: 过滤掉相机后方的点（深度 < 0.1m）
5. **投影计算**: 使用相机内参矩阵将3D点投影到2D图像平面
6. **边界检查**: 使用实际图像尺寸过滤掉图像边界外的投影点
7. **数据存储**: 按固定格式存储投影结果

### 关键函数

- `get_lidar2cam_transform()`: 计算激光雷达到相机的变换矩阵
- `project_lidar_to_camera()`: 执行3D到2D投影
- `create_camera_projection_array()`: 创建标准化的投影数据格式

## 注意事项

1. **内存使用**: 处理大量数据时注意内存消耗
2. **坐标系**: nuScenes使用右手坐标系，注意与其他数据集的差异
3. **图像尺寸**: 不同相机可能有不同的图像尺寸
4. **深度阈值**: 设置了0.1米的最小深度阈值以过滤噪声点

## 示例代码

```python
import numpy as np

# 加载处理后的数据
data = np.load('nuscenes_processed/pointcloud.npz', allow_pickle=True)
pointcloud = data['pointcloud'].item()
camera_projection = data['camera_projection'].item()

# 获取第一帧数据
frame_id = list(pointcloud.keys())[0]
pts_3d = pointcloud[frame_id]  # (N, 3)
pts_2d = camera_projection[frame_id]  # (N, 36)

# 提取CAM_FRONT的投影数据
cam_front_data = pts_2d[:, 0:6]  # 前6列是CAM_FRONT的数据
valid_mask = cam_front_data[:, 4] > 0  # 有效投影掩码
valid_projections = cam_front_data[valid_mask]

print(f"CAM_FRONT有效投影数量: {np.sum(valid_mask)}")
print(f"投影坐标范围: X[{valid_projections[:, 1].min():.1f}, {valid_projections[:, 1].max():.1f}], "
      f"Y[{valid_projections[:, 2].min():.1f}, {valid_projections[:, 2].max():.1f}]")
```