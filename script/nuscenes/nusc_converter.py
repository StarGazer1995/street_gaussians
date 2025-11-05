import os
import pickle
import numpy as np
import argparse
import json
import shutil
from tqdm import tqdm
from PIL import Image
from scipy.spatial.transform import Rotation as R
import sys
sys.path.append(os.getcwd())
from lib.utils.img_utils import visualize_depth_numpy
import cv2
from glob import glob

CAM_NUMBER_DICT = {
    'CAM_FRONT': 0,
    'CAM_FRONT_LEFT': 1,
    'CAM_FRONT_RIGHT': 2,
    'CAM_BACK': 3,
    'CAM_BACK_LEFT': 4,
    'CAM_BACK_RIGHT': 5,
}

# nuScenes相机名称列表，按照固定顺序
CAMERA_NAMES = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

def _safe_get_image_shape(image_path):
    """
    获取图像尺寸的辅助函数。

    若路径存在则解析尺寸；否则返回 None。
    """
    try:
        if image_path and os.path.exists(image_path):
            img = cv2.imread(image_path)
            if img is not None:
                h, w = img.shape[:2]
                return (h, w)
    except Exception:
        raise FileNotFoundError(f"Image file not found: {image_path}")
    return None

def compose_six_camera_frame(vis_images):
    """
    将六个相机视角的可视化图像拼接为 2x3 合成帧。

    参数:
        vis_images: dict，键是相机ID 0..5，值是对应的BGR图像副本。

    返回:
        frame_vis: 合成后的BGR图像；如果任一图像缺失返回 None。
    """
    required_ids = [CAM_NUMBER_DICT['CAM_FRONT_LEFT'], CAM_NUMBER_DICT['CAM_FRONT'], CAM_NUMBER_DICT['CAM_FRONT_RIGHT'],
                    CAM_NUMBER_DICT['CAM_BACK_LEFT'], CAM_NUMBER_DICT['CAM_BACK'], CAM_NUMBER_DICT['CAM_BACK_RIGHT']]
    # 检查完整性
    if any(vis_images.get(i) is None for i in required_ids):
        return None

    # 对齐尺寸（裁剪到最小的高宽）
    hs = [vis_images[i].shape[0] for i in required_ids]
    ws = [vis_images[i].shape[1] for i in required_ids]
    h_min, w_min = min(hs), min(ws)

    def crop(img):
        return img[:h_min, :w_min]

    top_row = [crop(vis_images[CAM_NUMBER_DICT['CAM_FRONT_LEFT']]), crop(vis_images[CAM_NUMBER_DICT['CAM_FRONT']]), crop(vis_images[CAM_NUMBER_DICT['CAM_FRONT_RIGHT']])]
    bottom_row = [crop(vis_images[CAM_NUMBER_DICT['CAM_BACK_LEFT']]), crop(vis_images[CAM_NUMBER_DICT['CAM_BACK']]), crop(vis_images[CAM_NUMBER_DICT['CAM_BACK_RIGHT']])]

    top = np.concatenate(top_row, axis=1)
    bottom = np.concatenate(bottom_row, axis=1)
    frame_vis = np.concatenate([top, bottom], axis=0)
    return frame_vis

def save_track_frame_image(track_images_dir, frame_id_str, frame_bgr):
    """
    保存 track 可视化单帧图片到指定目录。

    参数:
        track_images_dir: 目标保存目录（例如 save_dir/track/images）
        frame_id_str: 帧 ID 字符串（6 位零填充）
        frame_bgr: 合成后的 BGR 图像（numpy 数组）

    返回:
        保存的文件路径；若保存失败返回 None。
    """
    try:
        os.makedirs(track_images_dir, exist_ok=True)
        out_path = os.path.join(track_images_dir, f"{frame_id_str}.png")
        cv2.imwrite(out_path, frame_bgr)
        return out_path
    except Exception:
        return None

def load_pickle(file_path):
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    return data

def load_lidar_data(lidar_path):
    """加载激光雷达数据"""
    lidar_data = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
    return lidar_data

def load_lidar_from_vggt(vggt_result_path):
    lidar = vggt_result_path["world_points"].reshape(-1 ,3)
    return lidar
def get_lidar2cam_transform(cam_info):
    """获取从激光雷达坐标系到相机坐标系的变换矩阵"""
    sensor2lidar_rotation = np.array(cam_info['sensor2lidar_rotation'])
    sensor2lidar_translation = np.array(cam_info['sensor2lidar_translation'])
    
    # 构建从sensor到lidar的变换矩阵
    sensor2lidar = np.eye(4)
    sensor2lidar[:3, :3] = sensor2lidar_rotation
    sensor2lidar[:3, 3] = sensor2lidar_translation
    
    # 计算从lidar到sensor的逆变换
    lidar2sensor = np.linalg.inv(sensor2lidar)

    return lidar2sensor

def build_box_corners(length, width, height, center, heading):
    """
    构建以 LiDAR 坐标为基准的 3D 框 8 个角点。

    参数:
        length: 框长（沿 X）
        width: 框宽（沿 Y）
        height: 框高（沿 Z）
        center: [cx, cy, cz] 中心坐标（LiDAR 坐标系）
        heading: 绕 Z 轴的朝向（弧度）

    返回:
        corners (8,3): 8 个角点的坐标（LiDAR 坐标系）
        pose_mat (4,4): 该框的 4x4 位姿矩阵
    """
    # 本地坐标系中的角点（Z 轴朝上）
    l2, w2, h2 = length / 2.0, width / 2.0, height / 2.0
    corners_local = np.array([
        [-l2, -w2, -h2],
        [-l2,  w2, -h2],
        [ l2,  w2, -h2],
        [ l2, -w2, -h2],
        [-l2, -w2,  h2],
        [-l2,  w2,  h2],
        [ l2,  w2,  h2],
        [ l2, -w2,  h2],
    ], dtype=np.float32)

    # 绕 Z 轴的旋转矩阵
    c, s = np.cos(heading), np.sin(heading)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    corners_rot = (Rz @ corners_local.T).T
    corners = corners_rot + np.array(center, dtype=np.float32)

    # 位姿矩阵（仅旋转+平移）
    pose_mat = np.eye(4, dtype=np.float32)
    pose_mat[:3, :3] = Rz
    pose_mat[:3, 3] = np.array(center, dtype=np.float32)
    return corners, pose_mat

def project_box_to_camera(corners_lidar, lidar2cam, K, img_shape=None):
    """
    将 3D 框角点从 LiDAR 坐标投影到相机像素坐标。

    参数:
        corners_lidar: (8,3) LiDAR 坐标系下的角点
        lidar2cam: (4,4) LiDAR->Camera 变换矩阵
        K: (3,3) 相机内参矩阵
        img_shape: (H, W) 图像尺寸；如提供则用于边界有效性判断

    返回:
        uv: (8,2) 像素坐标
        valid: (8,) Bool，表示在相机前方且（若提供尺寸）落入图像范围
    """
    corners_h = np.concatenate([corners_lidar, np.ones((corners_lidar.shape[0], 1), dtype=np.float32)], axis=1)
    corners_cam = (lidar2cam @ corners_h.T).T
    Z = corners_cam[:, 2]
    valid_z = Z > 0
    # 像素坐标
    uvw = (K @ corners_cam[:, :3].T).T
    uv = np.zeros((corners_lidar.shape[0], 2), dtype=np.float32)
    uv[:, 0] = uvw[:, 0] / np.maximum(1e-6, uvw[:, 2])
    uv[:, 1] = uvw[:, 1] / np.maximum(1e-6, uvw[:, 2])

    if img_shape is not None:
        H, W = img_shape
        valid_in = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        valid = valid_z & valid_in
    else:
        valid = valid_z
    return uv, valid

def _extract_heading_from_rotation(rot):
    """
    从旋转表示中提取绕 Z 轴的航向角。

    参数:
        rot: 可为标量（yaw），或四元数 [x,y,z,w]，或旋转矩阵 (3,3)

    返回:
        yaw: 绕 Z 的弧度值
    """
    if rot is None:
        return 0.0
    try:
        if isinstance(rot, (float, int)):
            return float(rot)
        arr = np.array(rot, dtype=np.float32)
        if arr.shape == (4,):
            # 四元数
            mat = R.from_quat(arr).as_matrix()
            yaw = float(np.arctan2(mat[1, 0], mat[0, 0]))
            return yaw
        if arr.shape == (3, 3):
            yaw = float(np.arctan2(arr[1, 0], arr[0, 0]))
            return yaw
    except Exception:
        pass
    return 0.0

def generate_dynamic_masks_for_frame(frame_idx, objs, cam_data, save_dir, speeds_by_inst, speed_threshold=1.0):
    """
    生成并保存当前帧的动态掩码（Waymo 风格命名），每个相机一张单通道 PNG。

    参数:
        frame_idx: 当前帧索引（整数）。
        objs: 已过滤类别的目标列表；每个包含长度、宽度、高度、中心、航向等字段。
        cam_data: {cam_id: (lidar2cam(4x4), K(3x3), img_shape)} 相机标定与图像尺寸。
        save_dir: 根保存目录（包含 images/ 与 dynamic_mask/ 子目录）。
        speeds_by_inst: {instance_token: speed(m/s)} 该帧内目标的运动速度字典。
        speed_threshold: 判定为动态的速度阈值（米/秒）。

    返回:
        out_paths: 已写出的掩码文件路径列表。
    """
    dynamic_mask_dir = os.path.join(save_dir, 'dynamic_mask')
    os.makedirs(dynamic_mask_dir, exist_ok=True)

    # 初始化各相机掩码，根据已保存图像的尺寸
    masks = {}
    for cam_id in range(6):
        img_path = os.path.join(save_dir, 'images', f"{frame_idx:06d}_{cam_id}.png")
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        masks[cam_id] = np.zeros((h, w), dtype=np.uint8)

    # 栅格化工具（如可用，优先复用统一实现）
    try:
        from lib.utils.box_utils import get_bound_2d_mask
    except Exception:
        get_bound_2d_mask = None

    # 聚合速度超过阈值的目标到掩码
    for obj in objs:
        inst = obj.get('instance_token')
        speed = speeds_by_inst.get(inst, 0.0)
        if speed is None or speed < speed_threshold:
            continue

        # LiDAR 坐标的 3D 框角点
        corners, _pose = build_box_corners(
            obj['length'], obj['width'], obj['height'],
            [obj['center_x'], obj['center_y'], obj['center_z']],
            obj['heading']
        )

        for cam_id, (lidar2cam, K, img_shape) in cam_data.items():
            if cam_id not in masks:
                continue
            h, w = masks[cam_id].shape

            mask = None
            if get_bound_2d_mask is not None:
                # 对齐 Waymo：使用统一的 3D 框投影掩码工具
                try:
                    mask = get_bound_2d_mask(
                        corners_3d=corners,
                        K=K,
                        pose=lidar2cam,
                        H=h,
                        W=w
                    )
                except Exception:
                    mask = None
            else:
                # 回退：用可见角点凸包近似填充
                try:
                    uv, valid = project_box_to_camera(corners, lidar2cam, K, (h, w))
                    if uv is not None and np.any(valid):
                        pts = uv[valid].astype(np.int32)
                        hull = cv2.convexHull(pts)
                        mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillConvexPoly(mask, hull, 1)
                except Exception:
                    mask = None

            if mask is not None:
                masks[cam_id] = np.where(mask > 0, 255, masks[cam_id])

    # 写出掩码 PNG
    out_paths = []
    for cam_id, m in masks.items():
        out_path = os.path.join(dynamic_mask_dir, f"{frame_idx:06d}_{cam_id}.png")
        try:
            cv2.imwrite(out_path, m)
            out_paths.append(out_path)
        except Exception:
            pass
    return out_paths

def estimate_speed(prev_center, curr_center, dt_sec):
    """
    估计速度（m/s）。

    参数:
        prev_center: 之前一帧的中心坐标 (3,)
        curr_center: 当前帧中心坐标 (3,)
        dt_sec: 两帧之间的时间差（秒）

    返回:
        speed: 标量速度（m/s）；若 dt 不合法或缺失则返回 0
    """
    try:
        if prev_center is None or curr_center is None or dt_sec is None or dt_sec <= 0:
            return 0.0
        dpos = np.array(curr_center) - np.array(prev_center)
        return float(np.linalg.norm(dpos) / dt_sec)
    except Exception:
        return 0.0

def map_class_to_waymo(name):
    """
    将 nuScenes 类别名称映射到 Waymo 统一类别。

    参数:
        name: 类别名称字符串

    返回:
        one of ['vehicle','pedestrian','cyclist','misc']
    """
    if not isinstance(name, str):
        return 'misc'
    n = name.lower().strip()
    # 精确映射，避免错误包含，如 construction_vehicle 不应归入 vehicle
    vehicle_exact = {'car', 'truck', 'bus', 'trailer', 'van'}
    cyclist_exact = {'bicycle', 'motorcycle'}
    pedestrian_exact = {'pedestrian', 'person'}
    misc_exact = {'construction_vehicle', 'barrier', 'traffic_cone', 'cone', 'unknown'}

    if n in vehicle_exact:
        return 'vehicle'
    if n in cyclist_exact:
        return 'cyclist'
    if n in pedestrian_exact:
        return 'pedestrian'
    if n in misc_exact:
        return 'misc'

    # 回退启发式，但避免把包含"construction_vehicle"的字符串归到 vehicle
    if n == 'vehicle':
        return 'vehicle'
    if ('vehicle' in n and 'construction' in n):
        return 'misc'
    if 'car' in n or 'truck' in n or 'bus' in n or 'trailer' in n or 'van' in n:
        return 'vehicle'
    if 'pedestr' in n or 'person' in n:
        return 'pedestrian'
    if 'cycle' in n or 'bicycle' in n or 'motor' in n:
        return 'cyclist'
    return 'misc'

def load_annotations_for_frame(sample_info):
    """
    读取并返回本帧的目标列表（支持多种字段结构）。

    期望返回的每个目标字典包含：
        length, width, height,
        center_x, center_y, center_z,
        heading, class_name, instance_token, velocity

    若找不到注释，返回空列表。
    """
    objs = []
    # 情况一：通用注释字段（annotations/ann_infos）
    anns = sample_info.get('annotations') or sample_info.get('ann_infos') or []
    if len(anns) > 0:
        for ann in anns:
            try:
                # 支持多种键名
                length = ann.get('length') or ann.get('l') or ann.get('size', [None, None, None])[0]
                width = ann.get('width') or ann.get('w') or ann.get('size', [None, None, None])[1]
                height = ann.get('height') or ann.get('h') or ann.get('size', [None, None, None])[2]

                if length is None or width is None or height is None:
                    # 若使用 nuScenes 风格 box: ann['box'] with dimensions?
                    box = ann.get('box')
                    if box is not None:
                        # try typical keys
                        length = box.get('length') or box.get('l')
                        width = box.get('width') or box.get('w')
                        height = box.get('height') or box.get('h')

                center = ann.get('center') or ann.get('translation') or ann.get('center_xyz')
                if center is None:
                    cx = ann.get('center_x')
                    cy = ann.get('center_y')
                    cz = ann.get('center_z')
                    center = [cx, cy, cz]

                heading = ann.get('heading')
                rotation = ann.get('rotation') or ann.get('quaternion') or ann.get('rot')
                if heading is None:
                    heading = _extract_heading_from_rotation(rotation)

                name = ann.get('class_name') or ann.get('category_name') or ann.get('name')
                instance_token = ann.get('instance_token') or ann.get('track_id') or ann.get('instance')

                vel = ann.get('velocity')
                if isinstance(vel, (list, tuple, np.ndarray)):
                    # magnitude if vector
                    vel = float(np.linalg.norm(np.array(vel)))
                elif vel is None:
                    vel = 0.0

                if None in (length, width, height) or None in (center[0], center[1], center[2]):
                    continue

                objs.append({
                    'length': float(length),
                    'width': float(width),
                    'height': float(height),
                    'center_x': float(center[0]),
                    'center_y': float(center[1]),
                    'center_z': float(center[2]),
                    'heading': float(heading),
                    'class_name': map_class_to_waymo(name),
                    'instance_token': instance_token,
                    'velocity': float(vel),
                })
            except Exception:
                continue
        return objs

    # 情况二：nuScenes info 风格（gt_boxes/gt_names/gt_velocity/instance_inds）
    gt_boxes = sample_info.get('gt_boxes')
    gt_names = sample_info.get('gt_names')
    gt_velocity = sample_info.get('gt_velocity')
    instance_inds = sample_info.get('instance_inds')
    if gt_boxes is None or gt_names is None:
        return objs

    try:
        boxes = np.array(gt_boxes)
        names = list(gt_names)
        velocities = np.array(gt_velocity) if gt_velocity is not None else None
        insts = list(instance_inds) if instance_inds is not None else [None] * len(names)
    except Exception:
        return objs

    N = len(names)
    for i in range(N):
        try:
            b = boxes[i]
            # 常见格式: [x, y, z, dx, dy, dz, heading, vx, vy]
            cx, cy, cz = float(b[0]), float(b[1]), float(b[2])
            dx, dy, dz = float(b[3]), float(b[4]), float(b[5])
            heading = float(b[6]) if len(b) > 6 else 0.0

            # 速度
            if velocities is not None and i < len(velocities):
                v = velocities[i]
                if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 2:
                    vel_mag = float(np.linalg.norm(np.array(v[:2], dtype=np.float32)))
                else:
                    vel_mag = float(v) if isinstance(v, (float, int)) else 0.0
            elif len(b) >= 9:
                vel_mag = float(np.linalg.norm(np.array([b[7], b[8]], dtype=np.float32)))
            else:
                vel_mag = 0.0

            name = names[i]
            inst = insts[i]
            # 若实例索引缺失，用类别+中心近似唯一键，但优先使用索引
            instance_token = str(inst) if inst is not None else f"{name}_{cx:.3f}_{cy:.3f}_{cz:.3f}"

            objs.append({
                'length': float(dx),
                'width': float(dy),
                'height': float(dz),
                'center_x': float(cx),
                'center_y': float(cy),
                'center_z': float(cz),
                'heading': float(heading),
                'class_name': map_class_to_waymo(name),
                'instance_token': instance_token,
                'velocity': float(vel_mag),
            })
        except Exception:
            continue
    return objs

def write_track_outputs(track_dir, track_rows, visibility_dict, object_ids_map, vis_frames, fps=24):
    """
    写出 track 的四类产物：track_info.txt、track_camera_vis.json、track_ids.json、track_vis.mp4。

    参数:
        track_dir: 保存目录 `.../track`
        track_rows: 行文本列表，已包含表头与记录
        visibility_dict: {track_id: {frame_id: [cam_indices...]}}
        object_ids_map: {instance_token: track_id}
        vis_frames: 组合好的可视化帧（BGR 图）列表
        fps: 视频帧率（默认 24）
    """
    os.makedirs(track_dir, exist_ok=True)
    # 写 track_info
    info_path = os.path.join(track_dir, 'track_info.txt')
    with open(info_path, 'w') as f:
        for line in track_rows:
            f.write(line + '\n')

    # 写可见性
    vis_path = os.path.join(track_dir, 'track_camera_vis.json')
    with open(vis_path, 'w') as f:
        json.dump(visibility_dict, f, indent=2)

    # 写 ID 映射
    ids_path = os.path.join(track_dir, 'track_ids.json')
    with open(ids_path, 'w') as f:
        json.dump(object_ids_map, f, indent=2)

    # 写视频
    if len(vis_frames) > 0:
        h, w = vis_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_path = os.path.join(track_dir, 'track_vis.mp4')
        writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
        for frm in vis_frames:
            writer.write(frm)
        writer.release()
    else:
        # 创建一个空白视频占位，避免下游报错
        video_path = os.path.join(track_dir, 'track_vis.mp4')
        h, w = 480, 640
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        writer.write(blank)
        writer.release()

def project_lidar_to_camera(points_3d, lidar2cam_transform, cam_intrinsic, img_shape=None):
    """
    将激光雷达点投影到相机图像平面
    
    Args:
        points_3d: (N, 3) 激光雷达点云
        lidar2cam_transform: (4, 4) 从激光雷达到相机的变换矩阵
        cam_intrinsic: (3, 3) 相机内参矩阵
        img_shape: (height, width) 图像尺寸，用于过滤边界外的点
    
    Returns:
        valid_mask: (N,) 有效投影点的掩码
        projected_points: (N, 2) 投影到图像平面的2D坐标
        depths: (N,) 深度值
    """
    # 转换为齐次坐标
    points_homo = np.concatenate([points_3d, np.ones((points_3d.shape[0], 1))], axis=1)
    
    # 变换到相机坐标系
    points_cam = (lidar2cam_transform @ points_homo.T).T
    
    # 过滤掉相机后方的点和深度过小的点
    valid_depth_mask = points_cam[:, 2] > 0.1  # 最小深度阈值
    
    # 投影到图像平面
    points_2d_homo = (cam_intrinsic @ points_cam[:, :3].T).T
    
    # 转换为非齐次坐标，避免除零
    depths = points_cam[:, 2]
    projected_points = np.zeros((points_3d.shape[0], 2))
    
    # 只对有效深度的点进行投影计算
    valid_indices = np.where(valid_depth_mask)[0]
    if len(valid_indices) > 0:
        z_values = points_2d_homo[valid_indices, 2]
        # 避免除以接近零的值
        safe_mask = np.abs(z_values) > 1e-6
        safe_indices = valid_indices[safe_mask]
        
        if len(safe_indices) > 0:
            projected_points[safe_indices, 0] = points_2d_homo[safe_indices, 0] / z_values[safe_mask]
            projected_points[safe_indices, 1] = points_2d_homo[safe_indices, 1] / z_values[safe_mask]
            
            # 更新有效掩码
            temp_mask = np.zeros(len(points_3d), dtype=bool)
            temp_mask[safe_indices] = True
            valid_depth_mask = temp_mask
    
    # 如果提供了图像尺寸，过滤边界外的点
    if img_shape is not None:
        width, height = img_shape  # PIL返回(width, height)格式
        valid_img_mask = (
            (projected_points[:, 0] >= 0) & 
            (projected_points[:, 0] < width) &
            (projected_points[:, 1] >= 0) & 
            (projected_points[:, 1] < height)
        )
        valid_mask = valid_depth_mask & valid_img_mask
    else:
        raise ValueError("img_shape must be provided when filtering points")
    
    return valid_mask, projected_points, depths

def process_lidar_projections(sample_info, save_dir, vggt_result=None, vggt_result_index=None):
    """
    处理单个样本的激光雷达投影
    
    Args:
        sample_info: 包含激光雷达和相机信息的字典
        save_dir: 保存目录
    
    Returns:
        projection_data: 包含所有相机投影信息的字典
    """
    # 加载激光雷达数据
    if vggt_result is None:
        lidar_data = load_lidar_data(sample_info['lidar_path'])
    else:
        sample_token = vggt_result["ordered_sample_tokens"][vggt_result_index]
        lidar_data = load_lidar_from_vggt(vggt_result[sample_token])
    
    # 存储所有相机的投影结果
    camera_projections = {}
    
    for cam_name in CAMERA_NAMES:
        if cam_name not in sample_info['cams']:
            continue
            
        cam_info = sample_info['cams'][cam_name]
        
        # 获取变换矩阵和内参
        lidar2cam = get_lidar2cam_transform(cam_info)
        cam_intrinsic = np.array(cam_info['cam_intrinsic'])
        
        # 从图像路径读取实际的图像尺寸
        img_shape = None
        if 'data_path' in cam_info:
            try:
                img_path = cam_info['data_path']
                # 如果路径是相对路径，需要根据实际情况调整
                if not os.path.isabs(img_path):
                    # 假设图像路径相对于某个基础目录
                    # 这里可能需要根据实际的数据目录结构调整
                    img_path = os.path.join('/home/zhao/workspace/SparseDrive', img_path)
                
                if os.path.exists(img_path):
                    with Image.open(img_path) as img:
                        img_shape = img.size  # PIL返回(width, height)
                else:
                    print(f"Warning: Image path does not exist: {img_path}")
            except Exception as e:
                print(f"Error reading image {cam_info.get('data_path', 'unknown')}: {e}")
        
        # 执行投影
        valid_mask, projected_points, depths = project_lidar_to_camera(
            lidar_data, lidar2cam, cam_intrinsic, img_shape
        )
        
        # 存储投影结果
        camera_projections[cam_name] = {
            'valid_mask': valid_mask,
            'projected_points': projected_points,
            'depths': depths,
            'cam_id': CAM_NUMBER_DICT[cam_name]
        }
    
    return {
        'lidar_points': lidar_data,
        'camera_projections': camera_projections
    }

def process_camera_extrinces(camera: dict, save_path: str):
    """
    处理相机外参，保存到Waymo兼容的文件夹结构
    
    Args:
        camera: 包含相机数据的字典
        save_path: 保存路径
    """
    sensor2lidar_rotation = np.array(camera['sensor2lidar_rotation'])
    sensor2lidar_translation = np.array(camera['sensor2lidar_translation'])
    
    # 构建从sensor到lidar的变换矩阵
    sensor2lidar = np.eye(4)
    sensor2lidar[:3, :3] = sensor2lidar_rotation
    sensor2lidar[:3, 3] = sensor2lidar_translation
    
    # 保存为Waymo格式的外参文件 (4x4矩阵，每行一行)
    # 确保目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 按照Waymo格式保存：每行4个数字，用空格分隔，科学计数法格式
    with open(save_path, 'w') as f:
        for row in sensor2lidar:
            # 格式化为科学计数法，保持与Waymo一致的精度
            formatted_row = ' '.join([f'{val:.18e}' for val in row])
            f.write(formatted_row + '\n')
    
def process_camera_intrinsics(camera: dict, save_path: str):
    """
    处理相机内参，保存到Waymo兼容的文件夹结构
    
    Args:
        camera: 包含相机数据的字典
        save_path: 保存路径
    """
    cam_intrinsic = np.array(camera['cam_intrinsic'])
    
    # 确保目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 按照Waymo格式保存：每行一个参数，科学计数法格式
    # Waymo格式包含9个参数：fx, fy, cx, cy, k1, k2, p1, p2, k3
    # nuScenes的cam_intrinsic通常是3x3矩阵或者[fx, fy, cx, cy]格式
    
    if cam_intrinsic.shape == (3, 3):
        # 如果是3x3矩阵，提取fx, fy, cx, cy
        fx = cam_intrinsic[0, 0]
        fy = cam_intrinsic[1, 1] 
        cx = cam_intrinsic[0, 2]
        cy = cam_intrinsic[1, 2]
    elif len(cam_intrinsic) == 4:
        # 如果是4个参数的数组 [fx, fy, cx, cy]
        fx, fy, cx, cy = cam_intrinsic
    else:
        raise ValueError(f"Unsupported intrinsic format: {cam_intrinsic.shape}")
    
    # 构建完整的9参数格式，畸变参数设为0（nuScenes通常不包含畸变参数）
    intrinsic_params = [
        fx,    # fx (焦距 x 方向)
        fy,    # fy (焦距 y 方向)  
        cx,    # cx (主点 x 坐标)
        cy,    # cy (主点 y 坐标)
        0.0,   # k1 (径向畸变系数1)
        0.0,   # k2 (径向畸变系数2)
        0.0,   # p1 (切向畸变系数1)
        0.0,   # p2 (切向畸变系数2)
        0.0    # k3 (径向畸变系数3)
    ]
    
    # 保存为Waymo格式：每行一个参数，科学计数法格式
    with open(save_path, 'w') as f:
        for param in intrinsic_params:
            f.write(f'{param:.18e}\n')

def create_camera_projection_array(projection_data):
    """
    创建类似Waymo格式的相机投影数组
    
    Returns:
        camera_projection: (N, 6*num_cameras) 数组，每6列对应一个相机的投影信息
                          格式: [cam_id, x, y, depth, valid, reserved] * num_cameras
    """
    lidar_points = projection_data['lidar_points']
    num_points = len(lidar_points)
    num_cameras = len(CAMERA_NAMES)
    
    # 初始化投影数组 (N, 6*num_cameras)
    camera_projection = np.full((num_points, 6 * num_cameras), -1, dtype=np.float32)
    
    for i, cam_name in enumerate(CAMERA_NAMES):
        if cam_name not in projection_data['camera_projections']:
            continue
            
        cam_proj = projection_data['camera_projections'][cam_name]
        valid_mask = cam_proj['valid_mask']
        projected_points = cam_proj['projected_points']
        depths = cam_proj['depths']
        cam_id = cam_proj['cam_id']
        
        # 填充投影数组
        start_col = i * 6
        camera_projection[valid_mask, start_col] = cam_id  # 相机ID
        camera_projection[valid_mask, start_col + 1] = projected_points[valid_mask, 0]  # x坐标
        camera_projection[valid_mask, start_col + 2] = projected_points[valid_mask, 1]  # y坐标
        camera_projection[valid_mask, start_col + 3] = depths[valid_mask]  # 深度
        camera_projection[valid_mask, start_col + 4] = 1  # 有效标志
        # start_col + 5 保留为-1
    
    return camera_projection


def process_one_camera_data(camera: dict, save_path: str):
    """
    处理相机图像，保存到Waymo兼容的文件夹结构
    
    Args:
        cameras: 包含所有相机数据的字典
        save_path: 保存路径
    """
    data_path = camera['data_path']
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Image file not found: {data_path}")
    img = cv2.imread(data_path)
    cv2.imwrite(save_path, img)

def process_cameras_in_sample(scene: dict, sample_idx: int, save_dir: str):
    for cam_name in CAMERA_NAMES:
        if cam_name not in scene['cams']:
            raise ValueError(f"Camera {cam_name} not found in sample {sample_idx}")
        camera_id = CAM_NUMBER_DICT[cam_name]
        
        cam_info = scene['cams'][cam_name]
        
        # 处理图像数据
        image_save_path = os.path.join(save_dir, "images", f"{sample_idx:06d}_{camera_id}.png")
        process_one_camera_data(cam_info, image_save_path)

def process_calibration_params(sample_info: dict, save_dir: str):
    for cam_name in CAMERA_NAMES:
        cam_info = sample_info['cams'][cam_name]
        camera_id = CAM_NUMBER_DICT[cam_name]
        # 处理外参数据
        extrinsics_save_path = os.path.join(save_dir, "extrinsics", f"{camera_id}.txt")
        process_camera_extrinces(cam_info, extrinsics_save_path)

        intrinsics_save_path = os.path.join(save_dir, "intrinsics", f"{camera_id}.txt")
        process_camera_intrinsics(cam_info, intrinsics_save_path)


def load_vggt_result(vggt_result_path):
    vggt_result = np.load(vggt_result_path, allow_pickle=True)
    return vggt_result.item()
def process_sequence(data_infos, save_dir, start_idx=0, end_idx=None, allowed_classes=None):
    """
    处理一个序列的数据
    
    Args:
        data_infos: 数据信息列表
        save_dir: 保存目录
        start_idx: 开始索引
        end_idx: 结束索引
        allowed_classes: 允许参与跟踪的类别集合（如 {"vehicle"}）；为 None 时不过滤
    """
    if end_idx is None:
        end_idx = len(data_infos)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建与Waymo相同的文件夹结构，便于后续处理流程的兼容性
    folders_to_create = [
        'dynamic_mask',    # 动态物体掩码
        'ego_pose',        # 车辆位姿信息
        'extrinsics',      # 相机外参
        'images',          # 图像数据
        'intrinsics',      # 相机内参
        'lidar_depth',     # 激光雷达深度图
        'sky_mask',        # 天空掩码
        'track'            # 轨迹跟踪数据
    ]

    save_dirs = {folder: os.path.join(save_dir, folder) for folder in folders_to_create}
    
    for folder in folders_to_create:
        folder_path = os.path.join(save_dir, folder)
        os.makedirs(folder_path, exist_ok=True)
    
    print(f"Created Waymo-compatible folder structure in {save_dir}")


    # 存储所有帧的数据
    pts_3d_all = {}
    pts_2d_all = {}
    
    print(f"Processing {end_idx - start_idx} frames...")

    # 跟踪输出所需的缓存结构
    track_dir = save_dirs['track']
    track_images_dir = os.path.join(track_dir, 'images')
    object_ids_map = {}  # instance_token -> track_id
    next_track_id = 0
    visibility_dict = {}  # track_id -> {frame_id: [cam_indices]}
    track_rows = []
    # 写入表头
    header = (
        'frame_id track_id object_class alpha '
        'box_height box_width box_length '
        'box_center_x box_center_y box_center_z box_heading speed'
    )
    track_rows.append(header)
    prev_state = {}  # instance_token -> {center:(3,), ts_sec:float}
    vis_frames = []  # BGR frames for video
    vggt_results = None
    # vggt_results = load_vggt_result('/home/zhao/nas/media/dataset_backup/vggt_result/nuscenes_infos_val.npy')

    for frame_idx in tqdm(range(start_idx, end_idx)):
        sample_info = data_infos[frame_idx]

        # 处理相机图像
        process_cameras_in_sample(sample_info, frame_idx, save_dir)
        # 第一帧时保存相机内外参数据到相应文件夹
        if frame_idx == start_idx:
            process_calibration_params(sample_info, save_dir)
        
        # 处理ego pose数据
        ego_pose_matrix = process_ego_poses(sample_info, frame_idx, save_dir)
        
        # 处理相机pose数据
        camera_poses = process_camera_poses(sample_info, frame_idx, save_dir)
        
        # 处理激光雷达投影
        projection_data = process_lidar_projections(sample_info, save_dir, vggt_results, frame_idx)


        # 创建投影数组
        camera_projection = create_camera_projection_array(projection_data)
        
        # 存储数据
        pts_3d_all[frame_idx] = projection_data['lidar_points']
        pts_2d_all[frame_idx] = camera_projection

        # 处理跟踪注释与可视化
        frame_id_str = f"{frame_idx}"
        # 帧时间戳（秒）
        try:
            ts_sec = float(sample_info.get('timestamp', 0)) / 1e6
        except Exception:
            ts_sec = None

        objs = load_annotations_for_frame(sample_info)
        # 统一在使用任何输出/绘图之前进行类别过滤
        if allowed_classes is not None:
            try:
                objs = [o for o in objs if o.get('class_name') in allowed_classes]
            except Exception:
                objs = []
        # 读取六路相机可视化用图像
        def _read_saved_image(cam_id):
            img_path = os.path.join(save_dir, 'images', f"{frame_idx:06d}_{cam_id}.png")
            img = cv2.imread(img_path)
            return img
        vis_images = {}
        for cam_id in range(6):
            vis_images[cam_id] = _read_saved_image(cam_id)

        # 若任一图像缺失则跳过视频帧生成
        compose_needed = all(vis_images[cid] is not None for cid in range(6))

        # 相机标定
        cam_infos = sample_info.get('cams', {})
        cam_data = {}
        for cam_name in CAMERA_NAMES:
            if cam_name in cam_infos:
                cam_info = cam_infos[cam_name]
                cam_id = CAM_NUMBER_DICT[cam_name]
                lidar2cam = get_lidar2cam_transform(cam_info)
                K = np.array(cam_info.get('cam_intrinsic'))
                img_shape = _safe_get_image_shape(os.path.join(save_dir, 'images', f"{frame_idx:06d}_{cam_id}.png"))
                cam_data[cam_id] = (lidar2cam, K, img_shape)

        # 绘制与可见性计算
        if compose_needed:
            # 为每个相机创建副本用于绘制
            for cid in range(6):
                vis_images[cid] = vis_images[cid].copy()

        for obj in objs:
            # 类别过滤：仅处理允许的类别
            if allowed_classes is not None:
                try:
                    if obj.get('class_name') not in allowed_classes:
                        continue
                except Exception:
                    continue
            inst = obj.get('instance_token')
            if inst not in object_ids_map:
                object_ids_map[inst] = next_track_id
                next_track_id += 1
            tid = object_ids_map[inst]

            # 可见性字典初始化
            if tid not in visibility_dict:
                visibility_dict[tid] = {}
            if frame_id_str not in visibility_dict[tid]:
                visibility_dict[tid][frame_id_str] = []

            # 框角点
            corners, _pose = build_box_corners(
                obj['length'], obj['width'], obj['height'],
                [obj['center_x'], obj['center_y'], obj['center_z']],
                obj['heading']
            )

            # 逐相机可见性
            for cam_id, (lidar2cam, K, img_shape) in cam_data.items():
                try:
                    uv, valid = project_box_to_camera(corners, lidar2cam, K, img_shape)
                except Exception:
                    uv, valid = None, None
                if uv is None or valid is None:
                    continue
                if np.any(valid):
                    visibility_dict[tid][frame_id_str].append(int(cam_id))
                # 绘制线框（六个相机；仅连接可见边，避免部分角点无效造成错误线段）
                if compose_needed and cam_id in vis_images:
                    canvas = vis_images[cam_id]
                    if uv is not None and valid is not None:
                        pts = uv.astype(np.int32)
                        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
                        for a,b in edges:
                            if valid[a] and valid[b]:
                                cv2.line(canvas, (pts[a,0], pts[a,1]), (pts[b,0], pts[b,1]), (0,255,0), 2)

            # 速度估计
            prev = prev_state.get(inst)
            if obj.get('velocity', 0.0) and obj['velocity'] > 0:
                speed = float(obj['velocity'])
            else:
                speed = estimate_speed(prev['center'] if prev else None,
                                        np.array([obj['center_x'], obj['center_y'], obj['center_z']]),
                                        ts_sec - prev['ts'] if (prev and ts_sec is not None and prev.get('ts') is not None) else None)
            prev_state[inst] = {'center': np.array([obj['center_x'], obj['center_y'], obj['center_z']]), 'ts': ts_sec}

            # 写入一行信息
            line = (
                f"{frame_id_str} {tid} {obj['class_name']} -10 "
                f"{obj['height']:.6f} {obj['width']:.6f} {obj['length']:.6f} "
                f"{obj['center_x']:.6f} {obj['center_y']:.6f} {obj['center_z']:.6f} "
                f"{obj['heading']:.6f} {speed:.6f}"
            )
            track_rows.append(line)

        # 组合六相机图，加入视频帧
        if compose_needed:
            try:
                frame_vis = compose_six_camera_frame(vis_images)
                if frame_vis is not None:
                    vis_frames.append(frame_vis)
                    # 写出单帧可视化图片到 track/images
                    save_track_frame_image(track_images_dir, frame_id_str, frame_vis)
            except Exception:
                pass

        # 生成并保存当前帧的动态掩码
        # 汇总该帧内每个实例的速度，供掩码函数使用
        speeds_by_inst = {}
        for obj in objs:
            inst = obj.get('instance_token')
            prev = prev_state.get(inst)
            if obj.get('velocity', 0.0) and obj['velocity'] > 0:
                speed = float(obj['velocity'])
            else:
                speed = estimate_speed(prev['center'] if prev else None,
                                        np.array([obj['center_x'], obj['center_y'], obj['center_z']]),
                                        ts_sec - prev['ts'] if (prev and ts_sec is not None and prev.get('ts') is not None) else None)
            speeds_by_inst[inst] = speed

        try:
            generate_dynamic_masks_for_frame(frame_idx, objs, cam_data, save_dir, speeds_by_inst, speed_threshold=1.0)
        except Exception as e:
            # 保持主流程健壮性，出错不影响其他产物
            pass
    
    # 收集并保存时间戳数据
    timestamps_data = collect_timestamps(data_infos, start_idx, end_idx)
    save_timestamps(timestamps_data, save_dir)
    
    # 保存数据
    np.savez_compressed(
        os.path.join(save_dir, 'pointcloud.npz'),
        pointcloud=pts_3d_all,
        camera_projection=pts_2d_all
    )
    
    print(f"Saved pointcloud data to {os.path.join(save_dir, 'pointcloud.npz')}")
    print(f"Saved ego pose and camera pose data to {os.path.join(save_dir, 'ego_pose')}")
    print(f"Saved timestamps data to {os.path.join(save_dir, 'ego_pose', 'timestamps.json')}")
    print(f"Saved camera calibration data to {os.path.join(save_dir, 'extrinsics')} and {os.path.join(save_dir, 'intrinsics')}")
    print(f"Saved camera images to {os.path.join(save_dir, 'images')}")
    
    # 生成lidar深度图，按照Waymo的方式
    print("Generating lidar depth maps...")
    generate_lidar_depth(save_dir)
    print(f"Saved lidar depth maps to {os.path.join(save_dir, 'lidar_depth')}")
    print("Generated front camera depth visualization")

    # 写出 track 相关产物
    write_track_outputs(track_dir, track_rows, visibility_dict, object_ids_map, vis_frames)

def extract_ego_pose(sample_info):
    """
    从nuScenes样本信息中提取ego vehicle的位姿信息
    
    Args:
        sample_info: nuScenes样本信息字典
        
    Returns:
        ego_pose_matrix: 4x4变换矩阵，表示ego vehicle在全局坐标系中的位姿
    """
    # 获取ego2global的translation和rotation
    ego2global_translation = np.array(sample_info['ego2global_translation'])
    ego2global_rotation = np.array(sample_info['ego2global_rotation'])
    
    # 将四元数转换为旋转矩阵
    rotation_matrix = R.from_quat(ego2global_rotation).as_matrix()
    
    # 构建4x4变换矩阵
    ego_pose_matrix = np.eye(4)
    ego_pose_matrix[:3, :3] = rotation_matrix
    ego_pose_matrix[:3, 3] = ego2global_translation
    
    return ego_pose_matrix

def extract_camera_pose(camera_info):
    """
    从nuScenes相机信息中提取相机的位姿信息
    
    Args:
        camera_info: nuScenes相机信息字典
        
    Returns:
        camera_pose_matrix: 4x4变换矩阵，表示相机在全局坐标系中的位姿
    """
    # 获取相机的ego2global的translation和rotation
    ego2global_translation = np.array(camera_info['ego2global_translation'])
    ego2global_rotation = np.array(camera_info['ego2global_rotation'])
    
    # 将四元数转换为旋转矩阵
    rotation_matrix = R.from_quat(ego2global_rotation).as_matrix()
    
    # 构建4x4变换矩阵
    camera_pose_matrix = np.eye(4)
    camera_pose_matrix[:3, :3] = rotation_matrix
    camera_pose_matrix[:3, 3] = ego2global_translation
    
    return camera_pose_matrix

def save_pose_data(pose_matrix, save_path):
    """
    保存位姿矩阵到文件
    
    Args:
        pose_matrix: 4x4位姿变换矩阵
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savetxt(save_path, pose_matrix, fmt='%.6f')

def process_ego_poses(sample_info, frame_idx, save_dir):
    """
    处理并保存ego vehicle的位姿数据
    
    Args:
        sample_info: nuScenes样本信息
        frame_idx: 帧索引
        save_dir: 保存目录
    """
    # 提取ego pose
    ego_pose_matrix = extract_ego_pose(sample_info)
    
    # 保存ego pose
    ego_pose_save_path = os.path.join(save_dir, 'ego_pose', f'{frame_idx:06d}.txt')
    save_pose_data(ego_pose_matrix, ego_pose_save_path)
    
    return ego_pose_matrix

def process_camera_poses(sample_info, frame_idx, save_dir):
    """
    处理并保存所有相机的位姿数据
    
    Args:
        sample_info: nuScenes样本信息
        frame_idx: 帧索引
        save_dir: 保存目录
        
    Returns:
        camera_poses: 字典，包含所有相机的位姿矩阵
    """
    camera_poses = {}
    
    for cam_name in CAMERA_NAMES:
        if cam_name in sample_info['cams']:
            camera_info = sample_info['cams'][cam_name]
            
            # 提取相机pose
            camera_pose_matrix = extract_camera_pose(camera_info)
            camera_poses[cam_name] = camera_pose_matrix
            
            # 保存相机pose，使用与Waymo相同的命名格式
            cam_id = CAM_NUMBER_DICT[cam_name]
            camera_pose_save_path = os.path.join(save_dir, 'ego_pose', f'{frame_idx:06d}_{cam_id}.txt')
            save_pose_data(camera_pose_matrix, camera_pose_save_path)
    
    return camera_poses

def collect_timestamps(data_infos, start_idx, end_idx):
    """
    收集所有帧和相机的时间戳信息，格式与Waymo兼容
    
    Args:
        data_infos: 数据信息列表
        start_idx: 开始索引
        end_idx: 结束索引
        
    Returns:
        timestamps_data: 包含时间戳信息的字典，格式与Waymo兼容
    """
    # 初始化Waymo格式的时间戳数据结构
    timestamps_data = {
        'FRAME': {},
        'FRONT': {},
        'FRONT_LEFT': {},
        'FRONT_RIGHT': {},
        'BACK_LEFT': {},
        'BACK_RIGHT': {},
        'BACK': {},
    }
    
    # nuScenes到Waymo相机名称映射
    nuscenes_to_waymo_cam = {
        'CAM_FRONT': 'FRONT',
        'CAM_FRONT_LEFT': 'FRONT_LEFT', 
        'CAM_FRONT_RIGHT': 'FRONT_RIGHT',
        'CAM_BACK_LEFT': 'BACK_LEFT',
        'CAM_BACK_RIGHT': 'BACK_RIGHT',
        'CAM_BACK': 'BACK',
    }

    def convert_microseconds_to_seconds(microseconds_timestamp):
        """
        使用Python标准库将微秒时间戳转换为秒.微秒格式
        
        Args:
            microseconds_timestamp (int): 微秒时间戳，例如 1533201470448696
            
        Returns:
            float: 秒.微秒格式的时间戳，例如 1533201470.448696
        """
        import time
        # 使用标准库进行微秒到秒的转换
        seconds_timestamp = microseconds_timestamp / 1000000.0
        # 验证时间戳的有效性
        time.gmtime(seconds_timestamp)  # 这会验证时间戳是否有效
        return seconds_timestamp
    
    for frame_idx in range(start_idx, end_idx):
        sample_info = data_infos[frame_idx]
        
        # 生成6位零填充的帧ID
        frame_id = f"{frame_idx:06d}"
        
        # 收集帧时间戳（转换为微秒级整数）
        frame_timestamp = sample_info['timestamp']
        timestamps_data['FRAME'][frame_id] = convert_microseconds_to_seconds(frame_timestamp)  # 转换为微秒级整数
        
        # 收集相机时间戳
        # 检查是使用 'images' 还是 'cams' 字段
        camera_data = sample_info.get('images', sample_info.get('cams', {}))
        
        for nuscenes_cam, waymo_cam in nuscenes_to_waymo_cam.items():
            if nuscenes_cam in camera_data:
                camera_info = camera_data[nuscenes_cam]
                cam_timestamp = camera_info['timestamp']  # 秒级浮点数
                timestamps_data[waymo_cam][frame_id] = convert_microseconds_to_seconds(cam_timestamp)  # 转换为微秒级整数
    
    return timestamps_data

def save_timestamps(timestamps_data, save_dir):
    """
    保存时间戳数据到JSON文件
    
    Args:
        timestamps_data: 时间戳数据字典
        save_dir: 保存目录
    """
    timestamps_save_path = os.path.join(save_dir, 'timestamps.json')
    with open(timestamps_save_path, 'w') as f:
        json.dump(timestamps_data, f, indent=2)

def load_calibration(datadir):
    """
    加载相机标定参数，按照Waymo的格式
    """
    extrinsics_dir = os.path.join(datadir, 'extrinsics')
    intrinsics_dir = os.path.join(datadir, 'intrinsics')
    
    intrinsics = []
    extrinsics = []
    
    # nuScenes有6个相机，按照CAMERA_NAMES的顺序
    for i in range(6):
        # 加载内参
        intrinsic_file = os.path.join(intrinsics_dir, f"{i}.txt")
        if os.path.exists(intrinsic_file):
            intrinsic = np.loadtxt(intrinsic_file)
            if intrinsic.shape == (4,):  # Waymo格式 [fx, fy, cx, cy]
                fx, fy, cx, cy = intrinsic[0], intrinsic[1], intrinsic[2], intrinsic[3]
                intrinsic_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            else:  # 已经是3x3矩阵
                intrinsic_matrix = intrinsic
            intrinsics.append(intrinsic_matrix)
        
        # 加载外参
        extrinsic_file = os.path.join(extrinsics_dir, f"{i}.txt")
        if os.path.exists(extrinsic_file):
            cam_to_ego = np.loadtxt(extrinsic_file)
            extrinsics.append(cam_to_ego)
    
    return extrinsics, intrinsics

def generate_lidar_depth(datadir):
    """
    生成lidar深度图，按照Waymo的实现方式
    """
    save_dir = os.path.join(datadir, 'lidar_depth')
    os.makedirs(save_dir, exist_ok=True)
    
    image_dir = os.path.join(datadir, 'images')
    image_files = []
    for ext in ['*.png']:
        image_files.extend(glob(os.path.join(image_dir, ext)))
    image_files = sorted(image_files)
    
    # 加载点云数据
    pointcloud_path = os.path.join(datadir, 'pointcloud.npz')
    if not os.path.exists(pointcloud_path):
        print(f"Warning: {pointcloud_path} not found, skipping lidar depth generation")
        return
        
    pts3d_dict = np.load(pointcloud_path, allow_pickle=True)['pointcloud'].item()
    pts2d_dict = np.load(pointcloud_path, allow_pickle=True)['camera_projection'].item()
    
    # 加载标定参数
    extrinsics, intrinsics = load_calibration(datadir)
    
    # 处理每张图像
    for image_filename in tqdm(image_files, desc="Generating lidar depth"):
        # 解析文件名获取frame和camera信息
        image_basename = os.path.basename(image_filename)
        name_parts = image_basename.split('.')[0].split('_')
        if len(name_parts) >= 2:
            frame = int(name_parts[0])
            cam = int(name_parts[1])
        else:
            continue
            
        # 检查是否有对应的点云数据
        if frame not in pts3d_dict or frame not in pts2d_dict:
            continue
            
        # 读取图像获取尺寸
        try:
            image = cv2.imread(image_filename)
        except:
            raise FileNotFoundError(f"Image file not found: {image_filename}")
        if image is None:
            continue
        h, w = image.shape[:2]
        
        # 设置保存路径
        depth_path = os.path.join(save_dir, f'{image_basename.split(".")[0]}.npy')
        depth_vis_path = os.path.join(save_dir, f'{image_basename.split(".")[0]}.png')
        
        # 获取点云数据
        raw_3d = pts3d_dict[frame]
        raw_2d = pts2d_dict[frame]
        
        # 处理投影数据，按照Waymo的方式
        num_pts = raw_3d.shape[0]
        raw_2d = raw_2d.reshape(-1, 3)  # reshape to (N, 3)
        mask = (raw_2d[:, 0] == cam)
        
        if not mask.any():
            # 如果没有投影到当前相机的点，创建空的深度图
            depth_file = dict()
            depth_file['mask'] = np.zeros((h, w), dtype=bool)
            depth_file['value'] = np.array([])
            np.save(depth_path, depth_file)
            continue
        
        # 获取投影到当前相机的点的索引
        # raw_2d原始形状是(num_pts, 36)，重塑后是(num_pts * 12, 3)
        # 每个3D点对应12个2D投影记录，所以需要除以12
        masked_indices = np.where(mask)[0]
        
        # 计算每个3D点对应的投影数量
        projections_per_point = raw_2d.shape[0] // num_pts
        
        pts_indices = masked_indices // projections_per_point  # 转换回3D点索引
        pts_indices = np.unique(pts_indices)  # 去重，因为同一个3D点可能有多个投影
        
        # 获取投影到当前相机的3D点
        points_xyz = raw_3d[pts_indices]
        points_xyz = np.concatenate([points_xyz, np.ones_like(points_xyz[..., :1])], axis=-1)
        
        # 变换到相机坐标系
        if cam < len(extrinsics):
            c2w = extrinsics[cam]
            w2c = np.linalg.inv(c2w)
            points_xyz_cam = points_xyz @ w2c.T
            points_depth = points_xyz_cam[..., 2]
            
            # 过滤有效深度
            valid_mask = points_depth > 0.
            
            # 获取2D投影坐标
            # 从mask中获取对应的2D投影坐标
            points_xyz_pixel = raw_2d[mask][:, 1:3]
            
            # 由于我们可能有重复的点索引，需要确保2D坐标与3D点正确对应
            # 重新构建对应关系
            valid_2d_coords = []
            for i, pt_idx in enumerate(pts_indices):
                 if i < len(points_depth) and valid_mask[i]:
                     # 找到对应的2D投影
                     pt_2d_mask = (masked_indices // projections_per_point) == pt_idx
                     if pt_2d_mask.any():
                         # 取第一个匹配的2D投影
                         first_match_idx = np.where(pt_2d_mask)[0][0]
                         coord_2d = raw_2d[masked_indices[first_match_idx], 1:3]
                         valid_2d_coords.append(coord_2d)
            
            if len(valid_2d_coords) > 0:
                points_coord = np.array(valid_2d_coords).round().astype(np.int32)
            else:
                points_coord = np.array([]).reshape(0, 2).astype(np.int32)
            points_coord[:, 0] = np.clip(points_coord[:, 0], 0, w-1)
            points_coord[:, 1] = np.clip(points_coord[:, 1], 0, h-1)
            
            # 创建深度图
            depth = (np.ones((h, w)) * np.finfo(np.float32).max).reshape(-1)
            
            if len(points_coord) > 0:
                u, v = points_coord[:, 0], points_coord[:, 1]
                indices = v * w + u
                
                # 获取对应的有效深度值
                valid_depths = []
                for i, pt_idx in enumerate(pts_indices):
                    if i < len(points_depth) and valid_mask[i]:
                        valid_depths.append(points_depth[i])
                
                if len(valid_depths) > 0:
                    valid_depths = np.array(valid_depths)
                    np.minimum.at(depth, indices, valid_depths)
            depth[depth >= np.finfo(np.float32).max - 1e-5] = 0
            valid_depth_pixel = (depth != 0)
            valid_depth_value = depth[valid_depth_pixel]
            valid_depth_pixel = valid_depth_pixel.reshape(h, w).astype(bool)
            
            # 保存深度数据
            depth_file = dict()
            depth_file['mask'] = valid_depth_pixel
            depth_file['value'] = valid_depth_value
            np.save(depth_path, depth_file)
            
            # 可视化前置相机的深度图
            try:
                if cam == 0:  # CAM_FRONT
                    depth_2d = depth.reshape(h, w).astype(np.float32)
                    depth_vis, _ = visualize_depth_numpy(depth_2d)
                    depth_on_img = image[..., [2, 1, 0]]  # BGR to RGB
                    depth_on_img[depth_2d > 0] = depth_vis[depth_2d > 0]
                    cv2.imwrite(depth_vis_path, depth_on_img)
            except Exception as e:
                print(f'Error in visualizing depth of {image_filename}: {e}')
        else:
            # 如果相机索引超出范围，创建空的深度图
            depth_file = dict()
            depth_file['mask'] = np.zeros((h, w), dtype=bool)
            depth_file['value'] = np.array([])
            np.save(depth_path, depth_file)

def main():
    parser = argparse.ArgumentParser(description='nuScenes LiDAR projection converter')
    parser.add_argument('--pickle_file', type=str, 
                       default='/home/zhao/workspace/street_gaussians/data/infos/nuscenes_infos_val.pkl',
                       help='Path to nuScenes info pickle file')
    parser.add_argument('--save_dir', type=str, default='./data/nuscenes/gs_scenes',
                       help='Directory to save processed data')
    parser.add_argument('--start_idx', type=int, default=0,
                       help='Start frame index')
    parser.add_argument('--end_idx', type=int, default=None,
                       help='End frame index')
    parser.add_argument('--max_samples', type=int, default=40,
                       help='Maximum number of samples to process for testing')
    parser.add_argument('--track_classes', type=str, default='vehicle',
                       help='Comma-separated classes to include in tracking, e.g., "vehicle,pedestrian,cyclist,misc"')
    
    args = parser.parse_args()
    
    # 加载数据
    print(f"Loading data from {args.pickle_file}")
    data = load_pickle(args.pickle_file)
    data_infos = data['infos']
    
    print(f"Total samples: {len(data_infos)}")
    
    # 限制处理的样本数量（用于测试）
    end_idx = args.end_idx
    if end_idx is None:
        end_idx = min(args.start_idx + args.max_samples, len(data_infos))
    
    # 处理序列
    # 解析允许的跟踪类别集合
    track_classes_set = None
    if args.track_classes:
        track_classes_set = set([c.lower().strip() for c in args.track_classes.split(',') if c.strip()])

    process_sequence(data_infos, args.save_dir, args.start_idx, end_idx, allowed_classes=track_classes_set)

if __name__ == '__main__':
    main()