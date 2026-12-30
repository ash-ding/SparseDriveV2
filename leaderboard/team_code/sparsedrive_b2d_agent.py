import os
import json
import datetime
import pathlib
import time
import copy

import math
from scipy.optimize import fsolve
from pyquaternion import Quaternion

from PIL import Image
import cv2
import numpy as np
import torch
import pickle

import carla
from team_code.pid_controller import PIDController
from team_code.planner import RoutePlanner
from leaderboard.autoagents import autonomous_agent
from leaderboard.utils.route_manipulation import _get_latlon_ref
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.parallel.collate import collate as mm_collate_to_batch_form
from mmdet.models import build_detector
from mmdet.datasets.pipelines import Compose

from tools.visualization.visualize import Visualizer

IS_BENCH2DRIVE = os.environ.get('IS_BENCH2DRIVE', None)
CAMERAS = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
frame_rate = 10
resize_scale = 0.44
save_interval = 200

lefthand_ego_to_lidar = np.array([[ 0, 1, 0, 0],
                                  [ 1, 0, 0, 0],
                                  [ 0, 0, 1, 0],
                                  [ 0, 0, 0, 1]])

left2right = np.eye(4)
left2right[1,1] = -1

# [PHASE1_RL] privileged GT logging / RL input cache (both default off)
PRIVILEGED_GT_RADIUS = 50.0
EMERGENCY_KEYWORDS = ("ambulance", "firetruck", "police", "charger_police")


def _env_on(name):
    return os.environ.get(name, "0") == "1"


def get_entry_point():
    return 'SparseDriveAgent'

class Clock():
    def __init__(self):
        self.time =  time.time()
        self.verbose = False

    def count(self, tag):
        if self.verbose:
            prev_time = self.time
            self.time = time.time()
            print(tag, self.time - prev_time)
        else:
            pass
    

class SparseDriveAgent(autonomous_agent.AutonomousAgent):
    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steer = 0
        self.config_path = path_to_conf_file.split('+')[0]
        self.ckpt_path = path_to_conf_file.split('+')[1]
        self.save_name = path_to_conf_file.split('+')[2]
        self.gpu_rank = int(path_to_conf_file.split('+')[3])
        self.step = -1
        # [PHASE0_SOFT_SAFETY] previous selected trajectory (prev lidar frame) for temporal smoothness
        self.prev_traj_final = None
        self.prev_lidar2global = None
        self.wall_start = time.time()
        self.initialized = False
        cfg = Config.fromfile(self.config_path)
        self.cfg = cfg
        self.pidcontroller = PIDController(cfg.get("pid_config"))
        if cfg.get("save_interval") is not None:
            self.save_interval = cfg.get("save_interval")
        else:
            self.save_interval = save_interval

        if hasattr(cfg, "plugin"):
            if cfg.plugin:
                import importlib

                if hasattr(cfg, "plugin_dir"):
                    plugin_dir = cfg.plugin_dir
                    _module_dir = os.path.dirname(plugin_dir)
                    _module_dir = _module_dir.split("/")
                    _module_path = _module_dir[0]

                    for m in _module_dir[1:]:
                        _module_path = _module_path + "." + m
                    print(_module_path)
                    plg_lib = importlib.import_module(_module_path)
                else:
                    # import dir is the dirpath for the config file
                    _module_dir = os.path.dirname(args.config)
                    _module_dir = _module_dir.split("/")
                    _module_path = _module_dir[0]
                    for m in _module_dir[1:]:
                        _module_path = _module_path + "." + m
                    print(_module_path)
                    plg_lib = importlib.import_module(_module_path)
  
        model = build_detector(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
        strict_load = not _env_on("SPARSEDRIVE_LON_VISUAL")
        checkpoint = load_checkpoint(model, self.ckpt_path, map_location='cpu', strict=strict_load)
        self.model = MMDataParallel(model, device_ids=[self.gpu_rank])
        self.device = next(self.model.module.parameters()).device
        self.model.eval()
        self.test_pipeline = []
        for test_pipeline in cfg.test_pipeline:
            if test_pipeline["type"] not in ['LoadMultiViewImageFromFilesInCeph','LoadMultiViewImageFromFiles',]:
                self.test_pipeline.append(test_pipeline)
        self.test_pipeline = Compose(self.test_pipeline)
        self.data_aug_conf = cfg.data_aug_conf

        self.save_path = pathlib.Path(f'close_loop_log/save/{self.save_name}')
        self.save_path.mkdir(parents=True, exist_ok=True)
        (self.save_path / 'meta').mkdir(exist_ok=True)
        # [FAILURE_ANALYSIS_LOGGER]
        (self.save_path / 'front_imgs').mkdir(exist_ok=True)
        self.trace_frames = []
        # [PHASE1_RL]
        self.log_privileged_gt = _env_on("SPARSEDRIVE_LOG_PRIVILEGED_GT")
        self.log_rl_cache = _env_on("SPARSEDRIVE_LOG_RL_CACHE")
        if self.log_rl_cache:
            (self.save_path / "rl_cache").mkdir(exist_ok=True)

        plot_choices = dict(
            bev_pred = False,
            bev_gt = False,
            cam_pred = True,
            cam_gt = False,
            bevcam_pred = True,
            det = True,
            track = False,
            motion = True,
            map = True,
            planning = True,
            path = False,
            target_point = False,
            route = False,
            speed = True,
            det_attn_weight = True,
            map_attn_weight = True,
        )
        self.visualizer = Visualizer(plot_choices, self.save_path, planning_key=cfg.get("anchor_reference_group", "spatial"))
   
        self.lidar2cam = {
        'CAM_FRONT':np.array([[ 1.  ,  0.  ,  0.  ,  0.  ],
                                [ 0.  ,  0.  ,  1.  ,  0.  ],
                                [ 0.  , -1.  ,  0.  ,  0.  ],
                                [ 0.  , -0.24, -1.19,  1.  ]]),
        'CAM_FRONT_RIGHT':np.array([[ 0.57357644,  0.        ,  0.81915204,  0.        ],
                                    [-0.81915204,  0.        ,  0.57357644,  0.        ],
                                    [ 0.        , -1.        ,  0.        ,  0.        ],
                                    [ 0.22517331, -0.24      , -0.82909407,  1.        ]]),
        'CAM_FRONT_LEFT':np.array([[ 0.57357644,  0.        , -0.81915204,  0.        ],
                                    [ 0.81915204,  0.        ,  0.57357644,  0.        ],
                                    [ 0.        , -1.        ,  0.        ,  0.        ],
                                    [-0.22517331, -0.24      , -0.82909407,  1.        ]]),
        'CAM_BACK':np.array([[-1.00000000e+00,  0.00000000e+00,  1.22464680e-16, 0.00000000e+00],
                            [-1.22464680e-16,  0.00000000e+00, -1.00000000e+00, 0.00000000e+00],
                            [ 0.00000000e+00, -1.00000000e+00,  0.00000000e+00, 0.00000000e+00],
                            [-1.97168135e-16, -2.40000000e-01, -1.61000000e+00, 1.00000000e+00]]),
        'CAM_BACK_LEFT':np.array([[-0.34202014,  0.        , -0.93969262,  0.        ],
                                    [ 0.93969262,  0.        , -0.34202014,  0.        ],
                                    [ 0.        , -1.        ,  0.        ,  0.        ],
                                    [-0.25388956, -0.24      , -0.49288953,  1.        ]]),
        'CAM_BACK_RIGHT':np.array([[-0.34202014,  0.        ,  0.93969262,  0.        ],
                                    [-0.93969262,  0.        , -0.34202014,  0.        ],
                                    [ 0.        , -1.        ,  0.        ,  0.        ],
                                    [ 0.25388956, -0.24      , -0.49288953,  1.        ]])
        }
        self.cam_intrinsic = {
        'CAM_FRONT': np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                            [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                            [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        'CAM_FRONT_RIGHT': np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                                    [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                                    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        'CAM_FRONT_LEFT': np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                                    [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                                    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        'CAM_BACK':np.array([[560.16603057,   0.        , 800.        ],
                            [  0.        , 560.16603057, 450.        ],
                            [  0.        ,   0.        ,   1.        ]]),
        'CAM_BACK_LEFT':np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                                    [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                                    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        'CAM_BACK_RIGHT':np.array([[1.14251841e+03, 0.00000000e+00, 8.00000000e+02],
                                    [0.00000000e+00, 1.14251841e+03, 4.50000000e+02],
                                    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
        }

        self.lidar2img = {}
        for key, value in self.cam_intrinsic.items():
            transform_matrix = np.eye(3)
            transform_matrix[:2, :2] *= resize_scale
            intrinsic = transform_matrix @ value
            self.cam_intrinsic[key] = intrinsic

            viewpad = np.eye(4)
            viewpad[: intrinsic.shape[0], : intrinsic.shape[1]] = intrinsic
            lidar2cam = self.lidar2cam[key]
            self.lidar2img[key] = viewpad @ lidar2cam.T

        self.lidar2ego = np.array([[ 0. ,  1. ,  0. , -0.39],
                                   [-1. ,  0. ,  0. ,  0.  ],
                                   [ 0. ,  0. ,  1. ,  1.84],
                                   [ 0. ,  0. ,  0. ,  1.  ]])
        
        self.bev_extrinsic = np.array([[1.0,  0.0,  0.0,  0.0], 
                                      [0.0, -1.0,  0.0,  0.0], 
                                      [0.0,  0.0, -1.0, 50.0], 
                                      [0.0,  0.0,  0.0,  1.0]])
        self.bev_intrinsic = np.array([[548.993771650447, 0.0, 256.0, 0], [0.0, 548.993771650447, 256.0, 0], [0.0, 0.0, 1.0, 0], [0, 0, 0, 1.0]])
        self.bev2img = self.bev_intrinsic @ self.bev_extrinsic

        self.clock = Clock() 

        self.stuck_detector = 0
        self.forced_move = 0

    def _init(self):
        # try:
        #     locx, locy = self._global_plan_world_coord[0][0].location.x, self._global_plan_world_coord[0][0].location.y
        #     lon, lat = self._global_plan[0][0]['lon'], self._global_plan[0][0]['lat']
        #     EARTH_RADIUS_EQUA = 6378137.0
        #     def equations(vars):
        #         x, y = vars
        #         eq1 = lon * math.cos(x * math.pi / 180) - (locx * x * 180) / (math.pi * EARTH_RADIUS_EQUA) - math.cos(x * math.pi / 180) * y
        #         eq2 = math.log(math.tan((lat + 90) * math.pi / 360)) * EARTH_RADIUS_EQUA * math.cos(x * math.pi / 180) + locy - math.cos(x * math.pi / 180) * EARTH_RADIUS_EQUA * math.log(math.tan((90 + x) * math.pi / 360))
        #         return [eq1, eq2]
        #     initial_guess = [0, 0]
        #     solution = fsolve(equations, initial_guess)
        #     self.lat_ref, self.lon_ref = solution[0], solution[1]
        # except Exception as e:
        #     print(e, flush=True)
        #     self.lat_ref, self.lon_ref = 0, 0     
        self.lat_ref, self.lon_ref = _get_latlon_ref(CarlaDataProvider.get_world()) 
        self._route_planner = RoutePlanner(4.0, 50.0, lat_ref=self.lat_ref, lon_ref=self.lon_ref)
        self._route_planner.set_route(self._global_plan, True)
        self._route_planner_far = RoutePlanner(4.0, 50.0, lat_ref=self.lat_ref, lon_ref=self.lon_ref)
        self._route_planner_far.set_route(self._global_plan_far, True)
        self.initialized = True
        self.metric_info = {}

    def sensors(self):
        W = 1600 * resize_scale
        H = 900 * resize_scale

        sensors =[
                # camera rgb
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.80, 'y': 0.0, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_FRONT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.27, 'y': -0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': -55.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_FRONT_LEFT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': 0.27, 'y': 0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 55.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_FRONT_RIGHT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': -2.0, 'y': 0.0, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 180.0,
                    'width': W, 'height': H, 'fov': 110,
                    'id': 'CAM_BACK'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': -0.32, 'y': -0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': -110.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_BACK_LEFT'
                },
                {
                    'type': 'sensor.camera.rgb',
                    'x': -0.32, 'y': 0.55, 'z': 1.60,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 110.0,
                    'width': W, 'height': H, 'fov': 70,
                    'id': 'CAM_BACK_RIGHT'
                },
                # imu
                {
                    'type': 'sensor.other.imu',
                    'x': -1.4, 'y': 0.0, 'z': 0.0,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'sensor_tick': 0.05,
                    'id': 'IMU'
                },
                # gps
                {
                    'type': 'sensor.other.gnss',
                    'x': -1.4, 'y': 0.0, 'z': 0.0,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'sensor_tick': 0.01,
                    'id': 'GPS'
                },
                # speed
                {
                    'type': 'sensor.speedometer',
                    'reading_frequency': 20,
                    'id': 'SPEED'
                },
                # lidar
                {   'type': 'sensor.lidar.ray_cast',
                    'x': -0.39, 'y': 0.0, 'z': 1.84,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                    'range': 85,
                    'rotation_frequency': 10,
                    'channels': 64,
                    'points_per_second': 600000,
                    'dropoff_general_rate': 0.0,
                    'dropoff_intensity_limit': 0.0,
                    'dropoff_zero_intensity': 0.0,
                    'id': 'LIDAR_TOP'
                },
            ]
        if IS_BENCH2DRIVE:
            sensors += [
                    {	
                        'type': 'sensor.camera.rgb',
                        'x': 0.0, 'y': 0.0, 'z': 50.0,
                        'roll': 0.0, 'pitch': -90.0, 'yaw': 0.0,
                        'width': 512, 'height': 512, 'fov': 5 * 10.0,
                        'id': 'bev'
                    }]
        return sensors

    def tick(self, input_data):
        self.step += 1
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 20]
        imgs = {}
        for cam in CAMERAS:
            img = input_data[cam][1][:, :, :3]
            _, img = cv2.imencode('.jpg', img, encode_param)
            img = cv2.imdecode(img, cv2.IMREAD_COLOR)
            imgs[cam] = img

        bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)
        gps = input_data['GPS'][1][:2]
        speed = input_data['SPEED'][1]['speed']
        compass = input_data['IMU'][1][-1]
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]
  
        lidar = CarlaDataProvider.get_world().get_actors().filter('*sensor.lidar.ray_cast*')[0]
        world2lidar = lidar.get_transform().get_inverse_matrix()
        world2lidar = lefthand_ego_to_lidar @ world2lidar @ left2right
        lidar2global =  self.invert_pose(world2lidar)
        ego2global = self.invert_pose(world2lidar) @ self.invert_pose(self.lidar2ego)
        global2ego = self.lidar2ego @ world2lidar
        pos = np.copy(ego2global[0:2, 3])
        pos[1] *= -1

        # pos_ = self.gps_to_location(gps)
        near_node, near_command = self._route_planner.run_step(pos)
        far_node, far_command = self._route_planner_far.run_step(pos)

        if (math.isnan(compass) == True): #It can happen that the compass sends nan for a few frames
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)

        result = {
            'imgs': imgs,
            'gps': gps,
            'pos':pos,
            'speed': speed,
            'compass': compass,
            'bev': bev,
            'acceleration':acceleration,
            'angular_velocity':angular_velocity,
            'command_near':near_command,
            'command_near_xy':near_node,
            'command_far':far_command,
            'command_far_xy':far_node,
            'lidar2global': lidar2global,
            'global2lidar': world2lidar,
            'ego2global': ego2global,
            'global2ego': global2ego,
        }
        
        return result
    
    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        self.clock.count("start")
        tick_data = self.tick(input_data)
        self.clock.count("tick")

        results = {}
        results['timestamp'] = self.step / frame_rate
        results['img'] = []
        results['lidar2img'] = []
        results['lidar2cam'] = []
        results['cam_intrinsic'] = []
        for cam in CAMERAS:
            results['img'].append(tick_data['imgs'][cam])
            results['lidar2img'].append(self.lidar2img[cam])
            results['lidar2cam'].append(self.lidar2cam[cam])
            results['cam_intrinsic'].append(copy.deepcopy(self.cam_intrinsic[cam]))

        results["bev_img"] = tick_data["bev"]        
        results["bev2img"] = self.bev2img
        results["bev_extrinsic"] = self.bev_extrinsic
        results["bev_intrinsic"] = self.bev_intrinsic
        results["lidar2global"] = tick_data["lidar2global"]
        
        raw_theta = tick_data['compass']   if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta + np.pi/2
        rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))
        can_bus = np.zeros(18)
        can_bus[0] = tick_data['pos'][0]
        can_bus[1] = -tick_data['pos'][1]
        can_bus[3:7] = rotation
        can_bus[7] = tick_data['speed']
        can_bus[10:13] = tick_data['acceleration']
        can_bus[11] *= -1
        can_bus[13:16] = -tick_data['angular_velocity']
        can_bus[16] = ego_theta
        can_bus[17] = ego_theta / np.pi * 180 
        results['can_bus'] = can_bus
        
        ego_status = np.zeros(10, dtype=np.float32)
        ego_status[:3] = np.array([tick_data['acceleration'][0],-tick_data['acceleration'][1],tick_data['acceleration'][2]])
        ego_status[3:6] = -np.array(tick_data['angular_velocity'])
        ego_status[6:9] = np.array([tick_data['speed'],0,0])
        results["ego_status"] = ego_status
        
        command = tick_data['command_near']
        if command < 0:
            command = 4
        command -= 1
        command_onehot = np.zeros(6)
        command_onehot[command] = 1

        results['gt_ego_fut_cmd'] = command_onehot
        theta_to_lidar = raw_theta

        def global2ego(point):
            ego2global = tick_data["ego2global"]
            ego_trans = ego2global[:3,3]
            point = np.array([point[0]-ego_trans[0],-point[1]-ego_trans[1]])
            rotation_matrix = np.array([[np.cos(theta_to_lidar),-np.sin(theta_to_lidar)],[np.sin(theta_to_lidar),np.cos(theta_to_lidar)]])
            local_point = rotation_matrix @ point
            return local_point

        local_command_xy = global2ego(tick_data['command_near_xy'])
        results['tp_near'] = local_command_xy
        local_command_xy_far = global2ego(tick_data['command_far_xy'])
        results['tp_far'] = local_command_xy_far

        local_route = []
        # for (global_point, _) in self._route_planner.pop_route:
        #     local_point = global2ego(global_point)
        #     local_route.append(local_point)
        for (global_point, _) in self._route_planner.route:
            local_point = global2ego(global_point)
            local_route.append(local_point)
        results["route"] = np.array(local_route)

        stacked_img = np.stack(results['img'], axis=-1)
        results['img_shape'] = stacked_img.shape
        results['ori_shape'] = stacked_img.shape
        results['pad_shape'] = stacked_img.shape

        aug_config = self.get_augmentation()
        results["aug_config"] = aug_config
        self.data = copy.deepcopy(results)
        results = self.test_pipeline(results)
        if "route" in results:
            self.data["route"] = results["route"]
        input_data_batch = mm_collate_to_batch_form([results], samples_per_gpu=1)

        for key, data in input_data_batch.items():
            if key != 'img_metas':
                if torch.is_tensor(data):
                    data = data.to(self.device)
        if self.log_rl_cache:
            try:
                self._save_rl_cache(tick_data, command, local_command_xy)
            except Exception as _e:
                print(f"[RLCache Warning] step={self.step}: {_e}")
        if os.environ.get("SPARSEDRIVE_SOFT_SAFETY", "0") == "1":
            prev_local = self._get_prev_traj_local(tick_data["lidar2global"])
            if prev_local is not None:
                # [1, T, 2]: batch dim of 1, consumed by V13LatLonTrajDecoder.decode_v2
                input_data_batch["prev_traj_local"] = torch.from_numpy(prev_local).float().unsqueeze(0).cuda(self.gpu_rank)
        self.clock.count("data")
        output_data_batch = self.model(**input_data_batch)
        self.clock.count("model")

        # out_truck = output_data_batch[0]['img_bbox']['final_planning'].numpy()
        # out_truck = output_data_batch[0]['img_bbox']['temporal_2hz_reg_final'].numpy()
        output = output_data_batch[0]['img_bbox']
        
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(output, tick_data['speed'], local_command_xy)
        if brake_traj < 0.05: brake_traj = 0.0
        if throttle_traj > brake_traj: brake_traj = 0.0

        control = carla.VehicleControl()
        self.pid_metadata = metadata_traj
        self.pid_metadata['agent'] = 'only_traj'
        control.steer = np.clip(float(steer_traj), -1, 1)
        control.throttle = np.clip(float(throttle_traj), 0, 1)
        control.brake = np.clip(float(brake_traj), 0, 1)     
        self.pid_metadata['steer'] = control.steer
        self.pid_metadata['throttle'] = control.throttle
        self.pid_metadata['brake'] = control.brake
        self.pid_metadata['steer_traj'] = float(steer_traj)
        self.pid_metadata['throttle_traj'] = float(throttle_traj)
        self.pid_metadata['brake_traj'] = float(brake_traj)
        # self.pid_metadata['plan'] = out_truck.tolist()
        self.pid_metadata['command'] = command
        self.pid_metadata['local_command_xy'] = local_command_xy
        self.result = output_data_batch[0]['img_bbox']
        self.result["control"] = control
        self.result["pid_metadata"] = self.pid_metadata

        traj_final = self.result.get("traj_final", None)
        if traj_final is not None:
            self.prev_traj_final = np.asarray(
                traj_final.detach().cpu().numpy() if torch.is_tensor(traj_final) else traj_final
            )
            self.prev_lidar2global = np.array(tick_data["lidar2global"], copy=True)
        else:
            self.prev_traj_final = None
            self.prev_lidar2global = None

        metric_info = self.get_metric_info()
        self.metric_info[self.step] = metric_info

        # [FAILURE_ANALYSIS_LOGGER] Record full per-step intermediates
        try:
            self._record_trace_frame(tick_data, metric_info)
            if self.step > 0 and self.step % 100 == 0:
                self._flush_trace()
        except Exception as _e:
            print(f"[TraceLogger Warning] step={self.step}: {_e}")

        if self.step % self.save_interval == 0:
            self.save(tick_data)

        return control

    def _get_prev_traj_local(self, cur_lidar2global, max_ego_shift=5.0):
        """Transform the previous frame's selected trajectory ([T, 2], previous
        lidar frame) into the current lidar frame. Returns None if unavailable
        or if the ego moved >= ``max_ego_shift`` meters (stale / reset)."""
        if self.prev_traj_final is None or self.prev_lidar2global is None:
            return None
        T_prev2cur = np.linalg.inv(cur_lidar2global) @ self.prev_lidar2global
        if np.linalg.norm(T_prev2cur[:3, 3]) >= max_ego_shift:
            return None
        pts = np.asarray(self.prev_traj_final, dtype=np.float64).reshape(-1, 2)
        pts_h = np.concatenate(
            [pts, np.zeros((pts.shape[0], 1)), np.ones((pts.shape[0], 1))], axis=1
        )  # [T, 4] homogeneous [x, y, 0, 1]
        return (pts_h @ T_prev2cur.T)[:, :2].astype(np.float32)

    def save(self, tick_data):
        frame = self.step // self.save_interval
        self.data["index"] = self.step
        self.visualizer.add_vis(frame, self.data, self.result)

        # outfile = open(self.save_path / 'meta' / ('%04d.pkl' % frame), 'wb')
        # pickle.dump(self.pid_metadata, outfile)
        # outfile.close()

        # metric info
        outfile = open(self.save_path / 'metric_info.json', 'w')
        json.dump(self.metric_info, outfile, indent=4)
        outfile.close()

    def _record_trace_frame(self, tick_data, metric_info):
        res = self.result
        dbg = res.get("debug_intermediates", {})
        # Extract perception/motion/map filtered by score > 0.1
        det_info = {}
        if "scores_3d" in res and res["scores_3d"] is not None:
            sc = res["scores_3d"].detach().cpu() if torch.is_tensor(res["scores_3d"]) else torch.as_tensor(res["scores_3d"])
            keep = sc > 0.1
            det_info["scores_3d"] = sc[keep].half()
            if "boxes_3d" in res and res["boxes_3d"] is not None:
                bx = res["boxes_3d"].tensor if hasattr(res["boxes_3d"], "tensor") else res["boxes_3d"]
                bx = bx.detach().cpu() if torch.is_tensor(bx) else torch.as_tensor(bx)
                det_info["boxes_3d"] = bx[keep].half()
            if "labels_3d" in res and res["labels_3d"] is not None:
                lb = res["labels_3d"].detach().cpu() if torch.is_tensor(res["labels_3d"]) else torch.as_tensor(res["labels_3d"])
                det_info["labels_3d"] = lb[keep].to(torch.int16)
            if "trajs_3d" in res and res["trajs_3d"] is not None:
                tr = res["trajs_3d"].detach().cpu() if torch.is_tensor(res["trajs_3d"]) else torch.as_tensor(res["trajs_3d"])
                det_info["trajs_3d"] = tr[keep].half()
        map_info = {}
        map_pts_key = "vectors" if "vectors" in res else ("pts_3d" if "pts_3d" in res else None)
        if "scores" in res and map_pts_key is not None:
            msc = res["scores"].detach().cpu() if torch.is_tensor(res["scores"]) else torch.as_tensor(res["scores"])
            mkeep = msc > 0.1
            map_info["scores"] = msc[mkeep].half()
            mpts = res[map_pts_key].detach().cpu() if torch.is_tensor(res[map_pts_key]) else torch.as_tensor(res[map_pts_key])
            map_info["vectors"] = mpts[mkeep].half()
            if "labels" in res and res["labels"] is not None:
                mlb = res["labels"].detach().cpu() if torch.is_tensor(res["labels"]) else torch.as_tensor(res["labels"])
                map_info["labels"] = mlb[mkeep].to(torch.int16)

        traj_final = res.get("traj_final", None)
        if torch.is_tensor(traj_final):
            traj_final = traj_final.detach().cpu().float()

        frame_rec = {
            "step": int(self.step),
            "timestamp": float(self.step / frame_rate),
            "ego": {
                "pos": np.asarray(tick_data["pos"], dtype=np.float32),
                "speed": float(tick_data["speed"]),
                "compass": float(tick_data["compass"]) if not np.isnan(tick_data["compass"]) else 0.0,
                "acceleration": np.asarray(tick_data["acceleration"], dtype=np.float32),
                "angular_velocity": np.asarray(tick_data["angular_velocity"], dtype=np.float32),
                "ego2global": np.asarray(tick_data["ego2global"], dtype=np.float32),
                "lidar2global": np.asarray(tick_data["lidar2global"], dtype=np.float32),
                "command_near": int(tick_data["command_near"]),
                "command_near_xy": np.asarray(tick_data["command_near_xy"], dtype=np.float32),
                "command_far": int(tick_data["command_far"]),
                "command_far_xy": np.asarray(tick_data["command_far_xy"], dtype=np.float32),
            },
            "pid_metadata": copy.deepcopy(self.pid_metadata),
            "metric_info": metric_info,
            "traj_final": traj_final,
            "planning_intermediates": dbg,
            "det": det_info,
            "map": map_info,
        }
        if self.log_privileged_gt:
            try:
                frame_rec["privileged_gt"] = self._collect_privileged_gt()
            except Exception as _e:
                print(f"[PrivilegedGT Warning] step={self.step}: {_e}")
                frame_rec["privileged_gt"] = None
        self.trace_frames.append(frame_rec)

        # Save lightweight CAM_FRONT JPEG every 5 steps (2 FPS) for visual failure inspection
        if self.step % 5 == 0 and "CAM_FRONT" in tick_data["imgs"]:
            front_img = tick_data["imgs"]["CAM_FRONT"]
            cv2.imwrite(
                str(self.save_path / "front_imgs" / f"{self.step:04d}.jpg"),
                front_img,
                [int(cv2.IMWRITE_JPEG_QUALITY), 80],
            )

    @staticmethod
    def _actor_state(actor):
        """Pose / velocity / half-extents in global CARLA coordinates
        (left-handed, yaw in radians)."""
        tf = actor.get_transform()
        vel = actor.get_velocity()
        ext = actor.bounding_box.extent
        return {
            "x": float(tf.location.x),
            "y": float(tf.location.y),
            "z": float(tf.location.z),
            "yaw": float(math.radians(tf.rotation.yaw)),
            "vx": float(vel.x),
            "vy": float(vel.y),
            "extent_x": float(ext.x),
            "extent_y": float(ext.y),
        }

    def _collect_privileged_gt(self):
        """[PHASE1_RL] Privileged simulator state for hindsight reward labelling.

        All positions/velocities are in global CARLA coordinates (left-handed;
        ``lidar2global`` in the trace uses y-flipped coordinates, see
        ``tools/rl/build_hindsight_preferences.py``)."""
        world = CarlaDataProvider.get_world()
        hero = CarlaDataProvider.get_hero_actor()
        if world is None or hero is None:
            return None
        hero_loc = hero.get_location()

        actors = []
        for pattern in ("vehicle.*", "walker.*"):
            for actor in world.get_actors().filter(pattern):
                if actor.id == hero.id:
                    continue
                if actor.get_location().distance(hero_loc) > PRIVILEGED_GT_RADIUS:
                    continue
                type_id = actor.type_id.lower()
                if any(k in type_id for k in EMERGENCY_KEYWORDS):
                    category = "emergency"
                elif "vehicle." in type_id:
                    category = "vehicle"
                else:
                    category = "walker"
                rec = {"id": int(actor.id), "category": category}
                rec.update(self._actor_state(actor))
                actors.append(rec)

        tl = hero.get_traffic_light()
        if tl is not None:
            tl_loc = tl.get_location()
            traffic_light = {
                "is_at_tl": bool(hero.is_at_traffic_light()),
                "state": str(tl.get_state()),
                "tl_xy": [float(tl_loc.x), float(tl_loc.y)],
            }
        else:
            traffic_light = {
                "is_at_tl": bool(hero.is_at_traffic_light()),
                "state": "None",
                "tl_xy": None,
            }

        # world.get_map() re-serialises the OpenDRIVE map on every call; use the
        # CarlaDataProvider cache (fetched once per route).
        carla_map = CarlaDataProvider.get_map(world)
        waypoint = None
        wp = carla_map.get_waypoint(hero_loc, project_to_road=True) if carla_map is not None else None
        if wp is not None:
            waypoint = {
                "lane_x": float(wp.transform.location.x),
                "lane_y": float(wp.transform.location.y),
                "lane_yaw": float(math.radians(wp.transform.rotation.yaw)),
                "lane_width": float(wp.lane_width),
                "is_junction": bool(wp.is_junction),
            }

        return {
            "ego_gt": self._actor_state(hero),
            "actors": actors,
            "traffic_light": traffic_light,
            "waypoint": waypoint,
        }

    def _save_rl_cache(self, tick_data, command, local_command_xy):
        """[PHASE1_RL] Minimal per-step CPU inputs to re-run ``self.model``
        offline (see ``tools/rl/train_scorer_rl.py``). Uses the pre-pipeline
        copy ``self.data`` so ``lidar2img`` / ``cam_intrinsic`` are
        un-augmented (the pipeline re-applies the deterministic crop)."""
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        imgs_jpeg = {}
        for cam in CAMERAS:
            ok, buf = cv2.imencode('.jpg', tick_data['imgs'][cam], encode_param)
            if not ok:
                raise RuntimeError(f"JPEG encoding failed for {cam}")
            imgs_jpeg[cam] = buf.tobytes()
        data = self.data
        metas = {
            "cams": list(CAMERAS),
            "timestamp": float(data["timestamp"]),
            "lidar2img": np.stack([np.asarray(m, dtype=np.float32) for m in data["lidar2img"]]),
            "lidar2cam": np.stack([np.asarray(m, dtype=np.float32) for m in data["lidar2cam"]]),
            "cam_intrinsic": np.stack([np.asarray(m, dtype=np.float32) for m in data["cam_intrinsic"]]),
            "lidar2global": np.asarray(tick_data["lidar2global"], dtype=np.float32),
            "ego2global": np.asarray(tick_data["ego2global"], dtype=np.float32),
            "command": int(command),
            "local_command_xy": np.asarray(local_command_xy, dtype=np.float32),
            "tp_far": np.asarray(data["tp_far"], dtype=np.float32),
            "ego_status": np.asarray(data["ego_status"], dtype=np.float32),
            "can_bus": np.asarray(data["can_bus"], dtype=np.float32),
            "aug_config": copy.deepcopy(data["aug_config"]),
        }
        dst = self.save_path / "rl_cache" / f"step_{self.step:04d}.pt"
        tmp = dst.with_suffix(".pt.tmp")
        torch.save({"step": int(self.step), "imgs_jpeg": imgs_jpeg, "metas": metas}, str(tmp))
        os.replace(str(tmp), str(dst))

    def _flush_trace(self):
        if not getattr(self, "trace_frames", None):
            return
        tmp_path = self.save_path / "full_trace.pt.tmp"
        dst_path = self.save_path / "full_trace.pt"
        torch.save({
            "save_name": self.save_name,
            "config_path": self.config_path,
            "num_frames": len(self.trace_frames),
            "frames": self.trace_frames,
        }, str(tmp_path))
        os.replace(str(tmp_path), str(dst_path))
        with open(self.save_path / "metric_info.json", "w") as outfile:
            json.dump(self.metric_info, outfile, indent=4)

    def destroy(self):
        try:
            self._flush_trace()
        except Exception as _e:
            print(f"[TraceLogger Warning] destroy flush: {_e}")
        if hasattr(self, "model"):
            del self.model
        torch.cuda.empty_cache()
        self.visualizer.image2video()

    def gps_to_location(self, gps):
        EARTH_RADIUS_EQUA = 6378137.0
        # gps content: numpy array: [lat, lon, alt]
        lat, lon = gps
        scale = math.cos(self.lat_ref * math.pi / 180.0)
        my = math.log(math.tan((lat+90) * math.pi / 360.0)) * (EARTH_RADIUS_EQUA * scale)
        mx = (lon * (math.pi * EARTH_RADIUS_EQUA * scale)) / 180.0
        y = scale * EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + self.lat_ref) * math.pi / 360.0)) - my
        x = mx - scale * self.lon_ref * math.pi * EARTH_RADIUS_EQUA / 180.0
        return np.array([x, y])

    def get_augmentation(self):
        H = 900 * resize_scale
        W = 1600 * resize_scale
        fH, fW = self.data_aug_conf["final_dim"]
        resize = max(fH / H, fW / W)
        resize_dims = (int(W * resize), int(H * resize))
        newW, newH = resize_dims
        crop_h = (
            int((1 - np.mean(self.data_aug_conf["bot_pct_lim"])) * newH)
            - fH
        )
        crop_w = int(max(0, newW - fW) / 2)
        crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
        flip = False
        rotate = 0
        rotate_3d = 0
        aug_config = {
            "resize": resize,
            "resize_dims": resize_dims,
            "crop": crop,
            "flip": flip,
            "rotate": rotate,
            "rotate_3d": rotate_3d,
        }
        return aug_config

    def invert_pose(self, pose):
        inv_pose = np.eye(4)
        inv_pose[:3, :3] = np.transpose(pose[:3, :3])
        inv_pose[:3, -1] = - inv_pose[:3, :3] @ pose[:3, -1]
        return inv_pose

def draw(input, step, cfg):
    img = input['img'].data[0][0, 0]
    projection_mat = input['projection_mat'].data[0, 0]
    key_points = torch.tensor([0, 10, -1.8])
    pts_extend = torch.cat(
        [key_points, torch.ones_like(key_points[..., :1])], dim=-1
    )
    points_2d = torch.matmul(
        projection_mat, pts_extend[..., None]
    ).squeeze(-1)
    points_2d = points_2d[..., :2] / torch.clamp(
        points_2d[..., 2:3], min=1e-5
    )
    print(points_2d)
    print(points_2d[0]/img.shape[2], points_2d[1]/img.shape[1])
    points_2d = points_2d.numpy()
    img = img.numpy().transpose(1, 2, 0).astype(np.uint8)
    img = img.copy()
    cv2.circle(img, (int(points_2d[0]), int(points_2d[1])), 5, (0, 0, 255))
    cv2.imwrite(f'vis/{resize_scale}_{cfg.data_aug_conf["final_dim"]}{step}.jpg', img)