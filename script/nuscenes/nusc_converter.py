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

def load_pickle(file_path):
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    return data

def load_lidar_data(lidar_path):
    """加载激光雷达数据"""
    lidar_data = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
    return lidar_data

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

def process_lidar_projections(sample_info, save_dir):
    """
    处理单个样本的激光雷达投影
    
    Args:
        sample_info: 包含激光雷达和相机信息的字典
        save_dir: 保存目录
    
    Returns:
        projection_data: 包含所有相机投影信息的字典
    """
    # 加载激光雷达数据
    lidar_data = load_lidar_data(sample_info['lidar_path'])
    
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
    shutil.copy2(data_path, save_path)

def process_cameras_in_sample(scene: dict, sample_idx: int, save_dir: str):
    for cam_name in CAMERA_NAMES:
        if cam_name not in scene['cams']:
            raise ValueError(f"Camera {cam_name} not found in sample {sample_idx}")
        camera_id = CAM_NUMBER_DICT[cam_name]
        
        cam_info = scene['cams'][cam_name]
        
        # 处理图像数据
        image_save_path = os.path.join(save_dir, "images", f"{sample_idx:06d}_{camera_id}.jpg")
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

def process_sequence(data_infos, save_dir, start_idx=0, end_idx=None):
    """
    处理一个序列的数据
    
    Args:
        data_infos: 数据信息列表
        save_dir: 保存目录
        start_idx: 开始索引
        end_idx: 结束索引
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
    
    for frame_idx in tqdm(range(start_idx, end_idx)):
        sample_info = data_infos[frame_idx]

        # 第一帧时保存相机内外参数据到相应文件夹
        if frame_idx == start_idx:
            process_calibration_params(sample_info, save_dir)
        
        # 处理ego pose数据
        ego_pose_matrix = process_ego_poses(sample_info, frame_idx, save_dir)
        
        # 处理相机pose数据
        camera_poses = process_camera_poses(sample_info, frame_idx, save_dir)
        
        # 处理激光雷达投影
        projection_data = process_lidar_projections(sample_info, save_dir)

        # 处理相机图像
        process_cameras_in_sample(sample_info, frame_idx, save_dir)

        # 创建投影数组
        camera_projection = create_camera_projection_array(projection_data)
        
        # 存储数据
        pts_3d_all[frame_idx] = projection_data['lidar_points']
        pts_2d_all[frame_idx] = camera_projection
    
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
    for ext in ['*.jpg', '*.png']:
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
        image = cv2.imread(image_filename)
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
                       default='/home/zhao/workspace/SparseDrive/data/infos/nuscenes_infos_val.pkl',
                       help='Path to nuScenes info pickle file')
    parser.add_argument('--save_dir', type=str, default='./data/nuscenes/gs_scenes',
                       help='Directory to save processed data')
    parser.add_argument('--start_idx', type=int, default=0,
                       help='Start frame index')
    parser.add_argument('--end_idx', type=int, default=None,
                       help='End frame index')
    parser.add_argument('--max_samples', type=int, default=10,
                       help='Maximum number of samples to process for testing')
    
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
    process_sequence(data_infos, args.save_dir, args.start_idx, end_idx)

if __name__ == '__main__':
    main()