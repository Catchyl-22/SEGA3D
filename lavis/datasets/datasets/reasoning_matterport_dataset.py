"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import os
import re
import json
import torch
import numpy as np
import os.path as osp
from lavis.common.deferred_import import DeferredModule
pointgroup_ops = DeferredModule("pointgroup_ops")
import math
from PIL import Image
from PIL import ImageFile
import torch_scatter
from typing import Dict, Sequence, Tuple, Union
from torch_scatter import scatter_mean
from lavis.datasets.datasets.base_dataset import BaseDataset
import glob
import random
import scipy.ndimage as ndimage
from scipy import interpolate
from scipy.spatial.distance import cdist
from torch_scatter import scatter_mean

class SEGA3DReasoningDataset(BaseDataset):
    def __init__(self, text_processor, pts_root, ann_paths, candidate_cfg=None, split=None):
        """
        vis_root (string): Root directory of images (e.g. coco/images/)
        ann_root (string): directory to store the annotation file
        """
        super().__init__(text_processor, pts_root, ann_paths)
        candidate_cfg = dict(candidate_cfg or {})
        self.scene_ids = {}
        self.source_mode = "mp3d"
        n = 0
        self.use_xyz = True
        self.mode = 4
        new_annotation = []
        for ann in self.annotation:
            scene_id = ann.get("scene_id", ann.get("scene_name"))
            if scene_id is None:
                continue

            ann_type = self._infer_ann_type(ann, scene_id)

            if ann_type not in ["scannet", "mp3d"]:
                continue

            if self.source_mode != "all" and ann_type != self.source_mode:
                continue

            if scene_id not in self.scene_ids:
                self.scene_ids[scene_id] = n
                n += 1

            ann["scene_id"] = scene_id
            ann["type"] = ann_type
            new_annotation.append(ann)


        if split is None:
            split = "train" if "train" in ann_paths[0] else "val"
        self.training = split == "train"
        self.prefix = "train" if self.training else "val"

        self.with_label = True
        self.annotation = new_annotation

        # ScanNet scenes
        self.scannet_sp_filenames = sorted(
            glob.glob(osp.join(self.pts_root, "scannetv2", self.prefix, "*_reason.pth"))
        )

        # Matterport3D scenes
        self.mp3d_root = osp.join(self.pts_root, "matterport")
        self.mp3d_sp_filenames = []
        split_name = "train" if self.training else "val"
        mp3d_scene_txt = osp.join(self.mp3d_root, f"scenes_{split_name}.txt")
        mp3d_data_root = osp.join(self.mp3d_root, "mp3d_data")

        if osp.exists(mp3d_scene_txt) and osp.isdir(mp3d_data_root):
            with open(mp3d_scene_txt, "r") as f:
                mp3d_scene_list = [x.strip() for x in f.readlines() if x.strip()]
            for scene in mp3d_scene_list:
                self.mp3d_sp_filenames += glob.glob(osp.join(mp3d_data_root, scene + "*"))

        self.sp_filenames = sorted(self.scannet_sp_filenames + self.mp3d_sp_filenames)
        assert len(self.sp_filenames) > 0, "Empty dataset."

        # Index scene files by scene ID.
        self.sp_map = {}
        for p in self.sp_filenames:
            stem = osp.splitext(osp.basename(p))[0]
            if stem.endswith("_reason"):
                sid = stem.replace("_reason", "")
            else:
                sid = stem
            self.sp_map[sid] = p

        self.short_question_list = QUESTION_LIST
        self.answer_list = ANSWER_LIST
        self.with_elastic = True
        self.aug = True     


        # ScanNet instance metadata
        self.inst_map = {}
        self.inst_dir = osp.join(self.pts_root, "scannetv2", f"{self.prefix}_instance")
        if osp.isdir(self.inst_dir):
            print(f"[INFO] ScanNet instance meta dir: {self.inst_dir}")
            self.inst_filenames = sorted(glob.glob(osp.join(self.inst_dir, "*.*")))
            for p in self.inst_filenames:
                base = osp.basename(p)
                m = re.search(r"(scene\d{4}_\d{2})", base)
                if m:
                    sid = m.group(1)
                else:
                    sid = base.replace("_instmeta.pt", "").replace("_instance.pt", "").replace("_instance.pth", "")
                self.inst_map[sid] = p
        else:
            print(f"[WARN] ScanNet instance meta dir not found: {self.inst_dir}")
            self.inst_filenames = []

        self.gt_prob = 0.0 if self.training else 0.0
        self.use_prediction = True
        self.pred_root = candidate_cfg.get("scannet_semantic", osp.join(pts_root, "candidates", "reasoning", "scannet_semantic"))

        self.copy_paste_prob = 0.5 if self.training else 0.0
        self.tem = 0
        self.tem2 = 0

        # Optional MP3D room type
        self.mp3d_room_type = {}
        mp3d_room_type_json = candidate_cfg.get("room_types", osp.join(pts_root, "matterport", "mp3d_room_type.json"))
        if osp.exists(mp3d_room_type_json):
            with open(mp3d_room_type_json, "r") as f:
                self.mp3d_room_type = json.load(f)

        # Directory for MP3D instance predictions
        self.mp3d_inst_pred_root = candidate_cfg.get("matterport_instances", osp.join(pts_root, "candidates", "reasoning", "matterport_instances"))

        self.mp3d_inst_map = {}
        if osp.isdir(self.mp3d_inst_pred_root):
            mp3d_inst_files = sorted(glob.glob(osp.join(self.mp3d_inst_pred_root, "*.pt")))
            for p in mp3d_inst_files:
                sid = osp.splitext(osp.basename(p))[0]   # e.g. 17DRP5sb8fy_region0
                self.mp3d_inst_map[sid] = p
            print(f"[INFO] MP3D instance pred root: {self.mp3d_inst_pred_root}")
            print(f"[INFO] MP3D instance files: {len(self.mp3d_inst_map)}")
        else:
            print(f"[WARN] MP3D instance pred root not found: {self.mp3d_inst_pred_root}")

        # MP3D semantic candidate root
        self.use_mp3d_sem_candidates = True
        self.mp3d_sem_pred_root = candidate_cfg.get("matterport_semantic", osp.join(pts_root, "candidates", "reasoning", "matterport_semantic"))
        self.mp3d_sem_min_points = 20
        self.mp3d_sem_dedup_iou = 0.95

        self.mp3d_sem_pred_map = {}
        if osp.isdir(self.mp3d_sem_pred_root):
            sem_files = sorted(glob.glob(osp.join(self.mp3d_sem_pred_root, "*.npy")))
            for p in sem_files:
                key = self._normalize_mp3d_scene_key(p)
                self.mp3d_sem_pred_map[key] = p

            print(f"[INFO] MP3D semantic pred root: {self.mp3d_sem_pred_root}")
            print(f"[INFO] MP3D semantic pred files: {len(self.mp3d_sem_pred_map)}")
            print(f"[INFO] MP3D semantic key head: {list(self.mp3d_sem_pred_map.keys())[:10]}")
        else:
            print(f"[WARN] MP3D semantic pred root not found: {self.mp3d_sem_pred_root}")

        self.debug_oracle = True
        self.oracle_print_freq = 50

    def parse_mp3d_pred_inst(self, meta, xyz_middle=None, orig_idx_keep=None):
        """Extract known MP3D instance fields and retain the original metadata."""
        out = {
            "raw_meta": meta,
            "inst_masks_full": None,
            "inst_bbox_full": None,
            "inst_sem_mode_full": None,
            "inst_scores_full": None,
            "inst2p_offsets_full": None,
            "inst2p_indices_full": None,
        }

        if isinstance(meta, dict):
            # Accept alternative field names used by different exporters.
            for k in ["pred_masks", "inst_masks", "masks"]:
                if k in meta:
                    out["inst_masks_full"] = meta[k]
                    break

            for k in ["pred_boxes", "inst_bbox", "bboxes", "boxes"]:
                if k in meta:
                    out["inst_bbox_full"] = meta[k]
                    break

            for k in ["pred_classes", "inst_sem_mode", "classes", "labels"]:
                if k in meta:
                    out["inst_sem_mode_full"] = meta[k]
                    break

            for k in ["pred_scores", "scores", "conf"]:
                if k in meta:
                    out["inst_scores_full"] = meta[k]
                    break

            for k in ["inst2p_offsets", "offsets"]:
                if k in meta:
                    out["inst2p_offsets_full"] = meta[k]
                    break

            for k in ["inst2p_indices", "indices"]:
                if k in meta:
                    out["inst2p_indices_full"] = meta[k]
                    break

        elif isinstance(meta, (list, tuple)):
            # Preserve positional metadata without assuming a field order.
            out["raw_meta"] = meta

        return out
    
    def load_mp3d_pred_inst(self, filename: str):
        """Load the raw MP3D prediction payload on the CPU."""
        meta = torch.load(filename, map_location="cpu")
        return meta
    
    def get_sp_filenames(self):
        filenames = glob.glob(osp.join(self.pts_root, 'scannetv2', self.prefix, '*' + '_reason.pth'))
        assert len(filenames) > 0, 'Empty dataset.'
        filenames = sorted(filenames)
        return filenames

    def _normalize_mp3d_scene_key(self, name: str) -> str:
        """Normalize MP3D region names to HOUSE_regionIDX.

        Accept numeric suffixes such as _00 and optional _pred suffixes.
        """
        stem = osp.splitext(osp.basename(str(name)))[0]

        if stem.endswith("_pred"):
            stem = stem[:-5]

        m = re.match(r"^([A-Za-z0-9]+)_region(\d+)$", stem)
        if m:
            house, rid = m.group(1), int(m.group(2))
            return f"{house}_region{rid}"

        m = re.match(r"^([A-Za-z0-9]+)_(\d+)$", stem)
        if m:
            house, rid = m.group(1), int(m.group(2))
            return f"{house}_region{rid}"

        return stem

    def _infer_ann_type(self, ann, scene_id):
        ann_type = str(ann.get("type", "")).lower()
        if ann_type in ["scannet", "mp3d"]:
            return ann_type
        sid = str(scene_id)
        if sid.startswith("scene"):
            return "scannet"
        if "_region" in sid:
            return "mp3d"
        return "scannet"

    def _extract_room_type(self, question_raw, scan_id=None, ann_type=None):
        q = str(question_raw).lower()
        for room_type in ROOM_TYPE_LIST:
            if room_type in q:
                return room_type

        if ann_type == "mp3d" and hasattr(self, "mp3d_room_type"):
            if scan_id in self.mp3d_room_type:
                return self.mp3d_room_type[scan_id]

        return "the room"
      
    def load(self, filename):

        
        data = torch.load(filename)

        if isinstance(data, (list, tuple)):
            if len(data) == 5:
                xyz, rgb, superpoint, sem_labels, instance_labels = data
            elif len(data) == 4:
                # MP3D stores per-point instance IDs in the fourth field.
                xyz, rgb, superpoint, instance_labels = data
                sem_labels = np.full(xyz.shape[0], -1, dtype=np.int64)
            elif len(data) == 3:
                xyz, rgb, superpoint = data
                sem_labels = np.full(xyz.shape[0], -1, dtype=np.int64)
                instance_labels = np.full(xyz.shape[0], -1, dtype=np.int64)
            else:
                raise ValueError(f"Unsupported tuple length: {len(data)} in {filename}")
        elif isinstance(data, dict):
            xyz = data["xyz"]
            rgb = data["rgb"]
            superpoint = data["superpoint"]
            sem_labels = data.get("sem_labels", np.zeros(xyz.shape[0], dtype=np.float32))
            instance_labels = data.get("instance_labels", np.zeros(xyz.shape[0], dtype=np.float32))
        else:
            raise TypeError(f"Unrecognized refer file format: {type(data)} in {filename}")

        # Convert to NumPy for point cloud augmentation.
        if torch.is_tensor(xyz):
            xyz = xyz.cpu().numpy()
        if torch.is_tensor(rgb):
            rgb = rgb.cpu().numpy()
        if torch.is_tensor(superpoint):
            superpoint = superpoint.cpu().numpy()
        if torch.is_tensor(sem_labels):
            sem_labels = sem_labels.cpu().numpy()
        if torch.is_tensor(instance_labels):
            instance_labels = instance_labels.cpu().numpy()
        return xyz, rgb, superpoint, sem_labels, instance_labels

    def transform_train(self, xyz, rgb, superpoint, semantic_label, instance_label, desc=None, camera=None):
        xyz_world = xyz.copy()

        # Check for view-dependent expressions before flipping or rotating the scene.
        view_dep = self._is_view_dependent(desc) if desc is not None else False

        if self.aug:
            flip_flag = (not view_dep)
            rot_flag  = (not view_dep)
            xyz_middle, m = self.data_aug(xyz, jitter=True, flip=flip_flag, rot=rot_flag, view=True)
        else:
            xyz_middle = xyz.copy()
            m = np.eye(3, dtype=np.float32)

        # Transform the camera and points in the same coordinate frame.
        cam_pos = np.zeros((3,), dtype=np.float32)
        cam_lookat = np.zeros((3,), dtype=np.float32)
        cam_dir = np.zeros((3,), dtype=np.float32)
        cam_valid = False

        if camera is not None:
            pos = np.array(camera["position"], dtype=np.float32)
            lookat = np.array(camera["lookat"], dtype=np.float32)

            # Apply the same right multiplication as for the point coordinates.
            cam_pos = pos @ m
            cam_lookat = lookat @ m

            d = cam_lookat - cam_pos
            cam_dir = d / (np.linalg.norm(d) + 1e-6)
            cam_valid = True

        rgb += np.random.randn(3) * 0.1
        xyz = xyz_middle * 50
        if self.with_elastic:
            xyz = self.elastic(xyz, 6, 40.)
            xyz = self.elastic(xyz, 20, 160.)
        xyz = xyz - xyz.min(0)

        valid_idxs = xyz.min(1) >= 0
        xyz_middle = xyz_middle[valid_idxs]
        xyz = xyz[valid_idxs]
        rgb = rgb[valid_idxs]
        semantic_label = semantic_label[valid_idxs]

        sp_valid = superpoint[valid_idxs].astype(np.int64)
        uniq_sp_ids, sp_new = np.unique(sp_valid, return_inverse=True)
        superpoint = sp_new

        instance_label = self.get_cropped_inst_label(instance_label, valid_idxs)
        orig_idx_keep = np.nonzero(valid_idxs)[0].astype(np.int64)

        xyz_world = xyz_world[valid_idxs]

        return (xyz, xyz_middle, rgb, superpoint, semantic_label, instance_label,
                uniq_sp_ids, xyz_world, orig_idx_keep,
                cam_pos, cam_lookat, cam_dir, cam_valid, view_dep)

    def transform_test(self, xyz, rgb, superpoint, semantic_label, instance_label, camera=None, desc=None):
        xyz_world = xyz.copy()

        xyz_middle = xyz  # Original scan coordinates

        # Use the original camera pose at evaluation time.
        cam_pos = np.zeros((3,), np.float32)
        cam_lookat = np.zeros((3,), np.float32)
        cam_dir = np.zeros((3,), np.float32)
        cam_valid = False
        view_dep = self._is_view_dependent(desc) if desc is not None else False

        if camera is not None:
            pos = np.array(camera["position"], dtype=np.float32)
            lookat = np.array(camera["lookat"], dtype=np.float32)
            cam_pos = pos
            cam_lookat = lookat
            d = cam_lookat - cam_pos
            cam_dir = d / (np.linalg.norm(d) + 1e-6)
            cam_valid = True

        xyz = xyz_middle * 50
        xyz -= xyz.min(0)
        valid_idxs = np.ones(xyz.shape[0], dtype=bool)

        sp_valid = superpoint[valid_idxs].astype(np.int64)
        uniq_sp_ids, sp_new = np.unique(sp_valid, return_inverse=True)
        superpoint = sp_new

        instance_label = self.get_cropped_inst_label(instance_label, valid_idxs)
        xyz_world = xyz_world[valid_idxs]
        orig_idx_keep = np.nonzero(valid_idxs)[0].astype(np.int64)

        return (xyz, xyz_middle, rgb, superpoint, semantic_label, instance_label, uniq_sp_ids, xyz_world, orig_idx_keep,
                cam_pos, cam_lookat, cam_dir, cam_valid, view_dep)


    def data_aug(self, xyz, jitter=False, flip=False, rot=False, view=False):
        m = np.eye(3)
        if jitter:
            m += np.random.randn(3, 3) * 0.1
        '''
        if rot:
            theta = (np.random.rand() - 0.5) * 2 * np.pi / 18
            m = np.matmul(
                m,
                [[math.cos(theta), math.sin(theta), 0], [-math.sin(theta), math.cos(theta), 0], [0, 0, 1]])  # rotation
        '''
        if flip:
            m[0][0] *= np.random.randint(0, 2) * 2 - 1  # flip x randomly
        if rot:
            theta = np.random.rand() * 2 * math.pi
            m = np.matmul(
                m,
                [[math.cos(theta), math.sin(theta), 0], [-math.sin(theta), math.cos(theta), 0], [0, 0, 1]])  # rotation
        xyz2 = np.matmul(xyz, m) 
        if view:
            return (xyz2, m) 
        else:
            return np.matmul(xyz, m) 


    def elastic(self, xyz, gran, mag):
        """Elastic distortion (from point group)

        Args:
            xyz (np.ndarray): input point cloud
            gran (float): distortion param
            mag (float): distortion scalar

        Returns:
            xyz: point cloud with elastic distortion
        """
        blur0 = np.ones((3, 1, 1)).astype('float32') / 3
        blur1 = np.ones((1, 3, 1)).astype('float32') / 3
        blur2 = np.ones((1, 1, 3)).astype('float32') / 3

        bb = np.abs(xyz).max(0).astype(np.int32) // gran + 3
        noise = [np.random.randn(bb[0], bb[1], bb[2]).astype('float32') for _ in range(3)]
        noise = [ndimage.filters.convolve(n, blur0, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur1, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur2, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur0, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur1, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur2, mode='constant', cval=0) for n in noise]
        ax = [np.linspace(-(b - 1) * gran, (b - 1) * gran, b) for b in bb]
        interp = [interpolate.RegularGridInterpolator(ax, n, bounds_error=0, fill_value=0) for n in noise]

        def g(xyz_):
            return np.hstack([i(xyz_)[:, None] for i in interp])

        return xyz + g(xyz) * mag

    def get_cropped_inst_label(self, instance_label: np.ndarray, valid_idxs: np.ndarray) -> np.ndarray:
        r"""
        get the instance labels after crop operation and recompact

        Args:
            instance_label (np.ndarray, [N]): instance label ids of point cloud
            valid_idxs (np.ndarray, [N]): boolean valid indices

        Returns:
            np.ndarray: processed instance labels
        """
        instance_label = instance_label[valid_idxs]
        j = 0
        while j < instance_label.max():
            if len(np.where(instance_label == j)[0]) == 0:
                instance_label[instance_label == instance_label.max()] = j
            j += 1
        return instance_label

    def get_cropped_inst_label(
        self,
        instance_label: np.ndarray,
        valid_idxs: np.ndarray,
        return_mapping: bool = False,
    ):
        instance_label = instance_label[valid_idxs].astype(np.int64).copy()

        valid_inst_ids = np.unique(instance_label)
        valid_inst_ids = valid_inst_ids[valid_inst_ids >= 0]

        new_instance_label = np.full_like(instance_label, fill_value=-1)
        old2new = {}

        for new_id, old_id in enumerate(valid_inst_ids.tolist()):
            new_instance_label[instance_label == old_id] = new_id
            old2new[int(old_id)] = int(new_id)

        if return_mapping:
            return new_instance_label, old2new
        return new_instance_label
    def get_ref_mask(self, instance_label, superpoint, object_id):
        ref_lbl = instance_label == object_id
        gt_spmask = torch_scatter.scatter_mean(ref_lbl.float(), superpoint, dim=-1)
        gt_spmask = (gt_spmask > 0.5).float()
        gt_pmask = ref_lbl.float()
        return gt_pmask, gt_spmask

    def get_ref_mask_region(self, ref_lbl, superpoint):
        gt_spmask = torch_scatter.scatter_mean(ref_lbl.float(), superpoint, dim=-1)
        gt_spmask = (gt_spmask > 0.5).float()
        gt_pmask = ref_lbl.float()
        return gt_pmask, gt_spmask
    

    def __getitem__(self, index: int) -> Tuple:
        # Prepare the question and annotations.
        candidate_oracle = None
        data = self.annotation[index]
        scan_id = data.get("scene_id", data.get("scene_name"))
        ann_type = self._infer_ann_type(data, scan_id)
        object_id = int(data["object_id"])
        ann_id = int(data.get("ann_id", index))
        instance_id = data.get("instance_id", None)

        question_raw = data["question"]
        question_text = self.text_processor(question_raw)

        question = random.choice(self.short_question_list).format(description=question_text)

        obj_cat = data.get("object_name", "unknown")
        camera = None
        
        room_target = self._extract_room_type(question_raw, scan_id=scan_id, ann_type=ann_type)
        answers = [random.choice(self.answer_list).format(location=room_target)]

        # Load the uncropped scene.
        sp_filename = self.sp_map.get(scan_id)
        if sp_filename is None:
             sp_filename = os.path.join(self.pts_root, "scannetv2", self.prefix, f"{scan_id}_reason.pth")
             print(f"no no no no :{sp_filename}")
             if not os.path.exists(sp_filename):
                 raise FileNotFoundError(f"Missing refer file for {scan_id}")

        mp3d_inst_filename = None
        if ann_type == "mp3d":
            mp3d_inst_filename = self.mp3d_inst_map.get(scan_id, None)
        # data_loaded: (xyz, rgb, superpoint, sem_labels, instance_labels)
        data_loaded = self.load(sp_filename)
        # Keep the original point labels to recover local MP3D object IDs.
        raw_instance_labels_full = data_loaded[4].copy() if data_loaded[4] is not None else None
        
        # Select the source of instance masks.
        use_prediction_global = getattr(self, "use_prediction", False)
        pred_filename = os.path.join(self.pred_root, f"{scan_id}_pred.npy") if use_prediction_global else None
        mode_switch = "gt"

        if use_prediction_global and os.path.exists(pred_filename):
            if self.training:
                # Sample the mask source during training.
                if random.random() < self.gt_prob:
                    mode_switch = "gt"
                else:
                    mode_switch = "pred"
            else:
                # Use predictions at evaluation time when available.
                mode_switch = "pred"
        else:
            mode_switch = "gt"

        is_pred_mode = (ann_type == "scannet") and (mode_switch == "pred")

        # Apply the same crop and augmentation pipeline to both sources.

        if self.training:
            data_trans = self.transform_train(*data_loaded, desc=data["question"], camera=camera)
            (xyz, xyz_middle, feat, superpoint_aug, semantic_label, instance_label, uniq_sp_ids_full, xyz_world, orig_idx_keep,
            cam_pos, cam_lookat, cam_dir, cam_valid, view_dep) = data_trans
        else:
            data_trans = self.transform_test(*data_loaded, camera=camera, desc=data["question"])
            (xyz, xyz_middle, feat, superpoint_aug, semantic_label, instance_label, uniq_sp_ids_full, xyz_world, orig_idx_keep,
            cam_pos, cam_lookat, cam_dir, cam_valid, view_dep) = data_trans
        # Build the ScanNet semantic ground truth.
        sem_gt_mask_np = None
        gt_pmask = None
        gt_spmask = None

        if ann_type == "scannet":
            sem_gt_mask_np, gt_pmask, gt_spmask = self._build_scannet_sem_gt(
                semantic_label=semantic_label,
                superpoint_aug=superpoint_aug,
                object_id=object_id,
            )
        
        # Construct the target mask and resolve the local object ID.
        object_id_local = int(object_id)
        best_iou_local = -1.0

        raw_inst_crop = None
        raw_gt_mask_np = None

        if raw_instance_labels_full is not None:
            raw_inst_crop = raw_instance_labels_full[orig_idx_keep].astype(np.int64)
            raw_gt_mask_np = (raw_inst_crop == int(object_id))   # [N_new] bool

        if ann_type == "mp3d":
            # Map the original MP3D instance ID to the cropped scene.
            if raw_inst_crop is not None:
                old2new_inst = {}
                valid_old_ids = np.unique(raw_inst_crop)
                valid_old_ids = valid_old_ids[valid_old_ids >= 0]

                for old_id in valid_old_ids.tolist():
                    new_ids = np.unique(instance_label[raw_inst_crop == old_id])
                    new_ids = new_ids[new_ids >= 0]
                    if new_ids.size > 0:
                        old2new_inst[int(old_id)] = int(new_ids[0])

                object_id_local = old2new_inst.get(int(object_id), -1)

        else:
            object_id_local = -1
            raw_gt_mask_np = None

        # Prepare instance indices, bounding boxes and reference labels.
        inst2p_offsets_full = None
        inst2p_indices_full = None
        inst_bbox_full = None
        inst_sem_mode_full = None
        inst_ref_labels = None
        inst_masks = None
        inst_class_ids = None
        target_quality = 0.0
  
        if ann_type == "mp3d":
            # MP3D instance predictions
            if mp3d_inst_filename is None:
                raise FileNotFoundError(f"Missing MP3D inst file for {scan_id}")

            pred_data = torch.load(mp3d_inst_filename, map_location="cpu")

            pt_masks = pred_data["pred_masks"]
            pt_scores = pred_data["pred_scores"]
            pt_classes = pred_data["pred_classes"]

            if torch.is_tensor(pt_masks):
                pt_masks = pt_masks.cpu().numpy()
            if torch.is_tensor(pt_scores):
                pt_scores = pt_scores.cpu().numpy()
            if torch.is_tensor(pt_classes):
                pt_classes = pt_classes.cpu().numpy()

            pt_masks = (pt_masks > 0).astype(np.bool_)   # [M, N_orig]

            # Restrict the masks to retained points.

            cropped_masks = pt_masks[:, orig_idx_keep]   # [M, N_new]
            valid_inst = (cropped_masks.sum(axis=1) > 0)

            final_masks = cropped_masks[valid_inst]
            final_scores = pt_scores[valid_inst]
            final_classes = pt_classes[valid_inst]

            # merge semantic candidates into MP3D candidate pool
            final_masks, final_classes, num_sem_added = self._merge_mp3d_sem_candidates(
                scan_id=scan_id,
                base_masks=final_masks,
                base_classes=final_classes,
                orig_idx_keep=orig_idx_keep,
                num_points_new=xyz.shape[0],
                num_points_orig=data_loaded[0].shape[0],
            )

            num_pred = final_masks.shape[0]

            inst2p_offsets_full, inst2p_indices_full = self.mask_to_csr_overlapping(
                final_masks, xyz.shape[0]
            )
            inst2p_offsets_full = torch.from_numpy(inst2p_offsets_full).long()
            inst2p_indices_full = torch.from_numpy(inst2p_indices_full).long()

            inst_bbox_full = torch.from_numpy(
                self.compute_bbox_from_mask(final_masks, xyz_middle)
            ).float()

            inst_sem_mode_full = torch.from_numpy(final_classes).long()
            inst_masks = torch.from_numpy(final_masks).float()
            inst_class_ids = torch.from_numpy(final_classes).long()

            inst_ref_labels, target_quality = self._build_mp3d_merged_candidate_labels(
                final_masks=final_masks,
                target_mask_np=raw_gt_mask_np,
                pos_iou_thr=0.25,
                weak_iou_thr=0.10,
            )

            num_base = int(valid_inst.sum())

            candidate_oracle = self._compute_candidate_oracle_stats(
                candidate_masks=final_masks,
                gt_mask=raw_gt_mask_np,
                ref_labels=inst_ref_labels,
                split_idx=num_base,
            )

            # Target quality is the best IoU attainable with a single candidate.
            target_quality = float(candidate_oracle["best_iou"])


            num_total = int(final_masks.shape[0])  # Number of candidates after merging
            num_sem = int(num_total - num_base)

            pos_idx = torch.nonzero(inst_ref_labels > 0.5).view(-1).cpu().tolist()
            num_pos_total = len(pos_idx)
            num_pos_sem = sum(i >= num_base for i in pos_idx)

            best_ious = []
            if raw_gt_mask_np is not None and raw_gt_mask_np.sum() > 0 and final_masks.shape[0] > 0:
                inter = np.logical_and(final_masks, raw_gt_mask_np[None, :]).sum(axis=1)
                union = np.logical_or(final_masks, raw_gt_mask_np[None, :]).sum(axis=1)
                ious = inter / (union + 1e-6)
                best_idx = int(np.argmax(ious))
                best_iou = float(ious[best_idx])
                best_is_sem = (best_idx >= num_base)
            else:
                best_idx = -1
                best_iou = 0.0
                best_is_sem = False

            inst_filename = mp3d_inst_filename

        elif is_pred_mode:
            # ScanNet semantic predictions
            # Build one mask per predicted class present in the scene.
            pred_sem = np.load(pred_filename)   # [N_orig], int

            # Restrict the masks to retained points.
            pred_sem_crop = pred_sem[orig_idx_keep].astype(np.int64)   # [N_new]

            # Exclude ignored labels.
            valid_cls = np.unique(pred_sem_crop)
            valid_cls = valid_cls[valid_cls >= 0]

            if valid_cls.size == 0:
                final_masks = np.zeros((0, xyz.shape[0]), dtype=np.bool_)
                inst_sem_mode_full = np.zeros((0,), dtype=np.int64)
            else:
                final_masks = []
                final_classes = []

                for cls in valid_cls.tolist():
                    m = (pred_sem_crop == cls)
                    # Discard small semantic regions.
                    if m.sum() < 20:
                        continue
                    final_masks.append(m)
                    final_classes.append(cls)

                if len(final_masks) == 0:
                    final_masks = np.zeros((0, xyz.shape[0]), dtype=np.bool_)
                    inst_sem_mode_full = np.zeros((0,), dtype=np.int64)
                else:
                    final_masks = np.stack(final_masks, axis=0).astype(np.bool_)   # [M, N_new]
                    inst_sem_mode_full = np.array(final_classes, dtype=np.int64)   # [M]

            inst2p_offsets_full, inst2p_indices_full = self.mask_to_csr_overlapping(
                final_masks, xyz.shape[0]
            )
            inst2p_offsets_full = torch.from_numpy(inst2p_offsets_full).long()
            inst2p_indices_full = torch.from_numpy(inst2p_indices_full).long()

            inst_bbox_full = torch.from_numpy(
                self.compute_bbox_from_mask(final_masks, xyz_middle)
            ).float()

            num_pred = final_masks.shape[0]

            inst_ref_labels, target_quality = self._build_scannet_sem_candidate_labels(
                final_masks=final_masks,
                final_classes=inst_sem_mode_full,
                sem_gt_mask_np=sem_gt_mask_np,
                object_id=int(object_id),
            )

            inst_masks = torch.from_numpy(final_masks).float()
            inst_class_ids = torch.from_numpy(inst_sem_mode_full).long()
            inst_sem_mode_full = torch.from_numpy(inst_sem_mode_full).long()
            inst_filename = pred_filename
        else:
            # ScanNet ground-truth instances
            inst_filename = self.inst_map.get(scan_id)
            if inst_filename is None:
                raise FileNotFoundError(f"Missing instmeta file for {scan_id}")

            off_orig, idx_orig, _, inst_sem_mode_full = self.load_instmeta(inst_filename)

            max_idx = int(idx_orig.max().item()) if idx_orig.numel() > 0 else -1
            orig2new = torch.full((max_idx + 1,), -1, dtype=torch.long)

            orig_idx_keep_t = torch.as_tensor(orig_idx_keep, dtype=torch.long)
            if orig_idx_keep_t.numel() > 0 and max_idx >= 0:
                valid_mask = (orig_idx_keep_t <= max_idx)
                orig2new[orig_idx_keep_t[valid_mask]] = torch.arange(valid_mask.sum(), dtype=torch.long)

            inst2p_offsets_full, inst2p_indices_full = self.remap_csr_indices(off_orig, idx_orig, orig2new)

            num_inst = int(instance_label.max().item()) + 1

            inst_ref_labels, inst_class_ids = self._build_scannet_gt_inst_labels(
                instance_label=instance_label,
                semantic_label=semantic_label,
                object_id=object_id,
            )

            inst_bbox_full = torch.zeros((num_inst, 6), dtype=torch.float32)
            for i in range(num_inst):
                pts_i = xyz_middle[instance_label == i]
                if pts_i.shape[0] > 0:
                    inst_bbox_full[i, :3] = torch.from_numpy(pts_i.min(axis=0)).float()
                    inst_bbox_full[i, 3:] = torch.from_numpy(pts_i.max(axis=0)).float()

            if torch.is_tensor(inst_sem_mode_full) and inst_sem_mode_full.numel() >= num_inst:
                inst_sem_mode_full = inst_sem_mode_full[:num_inst]

            num_sp = int(superpoint_aug.max().item()) + 1
            inst_masks = torch.zeros(num_inst, num_sp, dtype=torch.float32)
            inst_masks[instance_label, superpoint_aug] = 1.0
            if ann_type == "scannet" and raw_gt_mask_np is not None and raw_gt_mask_np.sum() > 0 and object_id_local >= 0:
                cur_mask = (instance_label == object_id_local)
                inter = np.logical_and(cur_mask, raw_gt_mask_np).sum()
                union = np.logical_or(cur_mask, raw_gt_mask_np).sum()
                target_quality = float(inter / (union + 1e-6))
            else:
                target_quality = 1.0

            inst_class_ids = torch.full((num_inst,), -1, dtype=torch.long)
            for i in range(num_inst):
                m = (instance_label == i)
                if m.any():
                    s = semantic_label[m]
                    valid_s = s[s >= 0]
                    if valid_s.size > 0:
                        inst_class_ids[i] = torch.bincount(torch.from_numpy(valid_s).long()).argmax()

        # Ground-truth masks for auxiliary losses
        # ScanNet uses the semantic mask computed above.
        # MP3D uses the object mask.
        instance_label_tensor = torch.from_numpy(instance_label).long()
        superpoint_tensor = torch.from_numpy(superpoint_aug).long()

        if ann_type == "mp3d":
            if raw_gt_mask_np is not None and raw_gt_mask_np.sum() > 0:
                gt_pmask = torch.from_numpy(raw_gt_mask_np.astype(np.float32)).float()
                gt_spmask = torch_scatter.scatter_mean(gt_pmask, superpoint_tensor, dim=-1)
                gt_spmask = (gt_spmask > 0.5).float()
            else:
                gt_pmask = torch.zeros(instance_label_tensor.shape[0], dtype=torch.float32)
                num_sp = int(superpoint_aug.max()) + 1 if superpoint_aug.size > 0 else 0
                gt_spmask = torch.zeros(num_sp, dtype=torch.float32)

        elif ann_type == "scannet":
            if gt_pmask is None or gt_spmask is None:
                raise RuntimeError(
                    f"[SCANNET-GT-ERROR] semantic gt not built | "
                    f"scan_id={scan_id} object_id={object_id}"
                )

        else:
            raise RuntimeError(f"[GT-ERROR] unknown ann_type={ann_type}")

        if gt_pmask is None or gt_spmask is None:
            raise RuntimeError(
                f"[GT-ERROR] gt_pmask/gt_spmask is None | "
                f"scan_id={scan_id} ann_type={ann_type} object_id={object_id}"
            )
        
        # Region supervision
        object_points = xyz_middle[gt_pmask.bool().numpy()]
        
        if object_points.shape[0] > 0:
            min_c = object_points.min(axis=0)
            max_c = object_points.max(axis=0)
            center = (min_c + max_c) / 2

            size = max_c - min_c
            scene_center = xyz_middle.mean(axis=0) 
            # Express the object center relative to the scene center.
            rel_center = center - scene_center 
            target_bbox = torch.from_numpy(np.concatenate([center, size])).float()

            # obj_mask_np: [N] bool
            obj_mask_np = gt_pmask.bool().numpy()

            # Adapt the region size by expanding the axis-aligned bounding box.
            region_label = self._compute_region_aabb_adaptive(
                xyz_middle=xyz_middle,        # numpy [N,3]
                obj_mask=obj_mask_np,         # numpy [N]
                min_c=min_c,
                max_c=max_c,
                frac_min=0.10,
                frac_max=0.40,
                expand_init=0.5,
                max_iter=8,
                hard_max=0.85,
            )
            region_label_tensor = torch.from_numpy(region_label)
            gt_pmask_region, gt_spmask_region = self.get_ref_mask_region(region_label_tensor, superpoint_tensor)
        else:
            gt_pmask_region = torch.zeros_like(gt_pmask)
            gt_spmask_region = torch.zeros_like(gt_spmask)
            target_bbox = torch.zeros(6, dtype=torch.float32)
        
        scene_xyz_t = torch.from_numpy(xyz_middle).float()

        all_inst_centers_t = None
        if inst_bbox_full is not None and torch.is_tensor(inst_bbox_full) and inst_bbox_full.numel() > 0:
            all_inst_centers_t = inst_bbox_full[:, :3].float()

        # Choose a camera target from predicted candidates.
        cam_target_bbox = None
        cam_source = "none"

        if ann_type == "scannet" and is_pred_mode:
            cam_target_bbox, cam_score = self._select_cam_target_from_candidates(
                object_id=int(object_id),
                inst_bbox_full=inst_bbox_full,
                inst_class_ids=inst_class_ids,
                inst_masks=inst_masks,
                xyz_middle=xyz_middle,
            )
            if cam_target_bbox is not None:
                cam_source = "pred_sem"

        # Ground-truth fallback is disabled by default.
        use_gt_cam_fallback = False
        if cam_target_bbox is None and use_gt_cam_fallback:
            if gt_pmask.sum().item() > 0 and target_bbox.abs().sum().item() > 1e-6:
                cam_target_bbox = target_bbox.float()
                cam_source = "gt"

        if cam_target_bbox is not None:
            cam_pos_t, cam_dir_t, cam_valid_t = build_pseudo_cam_from_box_and_text(
                question=question_raw,
                target_bbox=cam_target_bbox.float(),
                scene_xyz=scene_xyz_t,
                all_inst_centers=all_inst_centers_t,
            )
            cam_lookat_t = cam_target_bbox[:3].float()
        else:
            cam_pos_t = torch.zeros(3, dtype=torch.float32)
            cam_dir_t = torch.zeros(3, dtype=torch.float32)
            cam_lookat_t = torch.zeros(3, dtype=torch.float32)
            cam_valid_t = torch.tensor(0, dtype=torch.long)

        view_dep_t = torch.tensor(int(self._is_view_dependent(question_raw)), dtype=torch.long)
        gt_sem_pmask = None
        if ann_type == "scannet" and gt_pmask is not None:
            gt_sem_pmask = gt_pmask.clone()

        gt_inst_pmask_raw = None
        if ann_type == "scannet" and instance_id is not None and raw_instance_labels_full is not None:
            raw_inst_crop = raw_instance_labels_full[orig_idx_keep].astype(np.int64)
            gt_inst_pmask_raw = torch.from_numpy(
                (raw_inst_crop == int(instance_id)).astype(np.float32)
            )

        if ann_type == "mp3d" and raw_gt_mask_np is not None and raw_gt_mask_np.sum() > 0:
            num_inst_only = int(cropped_masks[valid_inst].shape[0])

            # instance-only oracle
            if num_inst_only > 0:
                inst_only_masks = cropped_masks[valid_inst].astype(np.bool_)
                inter0 = np.logical_and(inst_only_masks, raw_gt_mask_np[None, :]).sum(axis=1)
                union0 = np.logical_or(inst_only_masks, raw_gt_mask_np[None, :]).sum(axis=1)
                iou0 = inter0 / (union0 + 1e-6)
                best_iou_inst_only = float(iou0.max())
                best_idx_inst_only = int(np.argmax(iou0))
            else:
                best_iou_inst_only = 0.0
                best_idx_inst_only = -1

            # merged oracle
            if final_masks.shape[0] > 0:
                inter1 = np.logical_and(final_masks.astype(np.bool_), raw_gt_mask_np[None, :]).sum(axis=1)
                union1 = np.logical_or(final_masks.astype(np.bool_), raw_gt_mask_np[None, :]).sum(axis=1)
                iou1 = inter1 / (union1 + 1e-6)
                best_iou_merged = float(iou1.max())
                best_idx_merged = int(np.argmax(iou1))
                merged_best_is_sem = (best_idx_merged >= num_inst_only)
            else:
                best_iou_merged = 0.0
                best_idx_merged = -1
                merged_best_is_sem = False

            # after label assignment
            num_pos_total = int((inst_ref_labels > 0.5).sum().item()) if inst_ref_labels is not None else 0
            num_pos_sem = int((inst_ref_labels[num_inst_only:] > 0.5).sum().item()) if (
                inst_ref_labels is not None and final_masks.shape[0] > num_inst_only
            ) else 0

        return {
            'ann_ids': ann_id,
            'scan_ids': scan_id,
            'coord': torch.from_numpy(xyz).long(),
            'coord_float': torch.from_numpy(xyz_middle).float(),
            'xyz_world': torch.from_numpy(xyz_world).float(),
            'feat': torch.from_numpy(feat).float(),
            'superpoint': superpoint_tensor,
            'object_id': object_id,
            'gt_pmask': gt_pmask,
            'gt_spmask': gt_spmask,
            'sp_ref_mask': None,
            'lang_tokens': None,
            'answers': answers,
            "text_input": question,
            "sp_filename": sp_filename,
            
            'gt_pmask_region': gt_pmask_region,
            'gt_spmask_region': gt_spmask_region,
            'obj_cat': obj_cat,

            # Instance data
            'inst_masks': inst_masks,           
            'inst_ref_labels': inst_ref_labels, 
            'inst_class_ids': inst_class_ids,   
            'inst2p_offsets_full': inst2p_offsets_full, 
            'inst2p_indices_full': inst2p_indices_full, 
            'inst_bbox_full': inst_bbox_full,           
            'inst_sem_mode_full': inst_sem_mode_full,
            'inst_filename': inst_filename if not is_pred_mode else "PRED_MODE",
            'target_quality': target_quality,
            'target_bbox': target_bbox,
            'meta_id': f"{scan_id}|{object_id}|{ann_id}",
            'cam_pos': cam_pos_t.float(),
            'cam_lookat': cam_lookat_t.float(),
            'cam_dir': cam_dir_t.float(),
            'cam_valid': cam_valid_t.long(),
            'view_dep': view_dep_t,
            'gt_sem_pmask': gt_sem_pmask,
            'gt_inst_pmask_raw': gt_inst_pmask_raw,
            'candidate_oracle': candidate_oracle,
            'oracle_best_iou': float(candidate_oracle["best_iou"]) if candidate_oracle is not None else 0.0,
            'oracle_pos_union_iou': float(candidate_oracle["pos_union_iou"]) if candidate_oracle is not None else 0.0,
            'oracle_best_acc25': float(candidate_oracle["best_acc25"]) if candidate_oracle is not None else 0.0,
            'oracle_best_acc50': float(candidate_oracle["best_acc50"]) if candidate_oracle is not None else 0.0,
            'oracle_pos_union_acc25': float(candidate_oracle["pos_union_acc25"]) if candidate_oracle is not None else 0.0,
            'oracle_pos_union_acc50': float(candidate_oracle["pos_union_acc50"]) if candidate_oracle is not None else 0.0,
            'oracle_num_cands': int(candidate_oracle["num_cands"]) if candidate_oracle is not None else 0,
            'oracle_num_pos': int(candidate_oracle["num_pos"]) if candidate_oracle is not None else 0,
            'oracle_best_is_sem': bool(candidate_oracle["best_is_sem"]) if candidate_oracle is not None else False,
            'oracle_best_iou_inst': float(candidate_oracle["best_iou_inst"]) if candidate_oracle is not None else 0.0,
            'oracle_best_iou_sem': float(candidate_oracle["best_iou_sem"]) if candidate_oracle is not None else 0.0,
        }

    
    def collater(self, batch):
        ann_ids, scan_ids, coords, coords_float,xyz_worlds, feats, superpoints, object_ids, \
        gt_pmasks, gt_spmasks, sp_ref_masks, lang_tokenss, lang_masks, lang_words, \
        answerss, text_input_list, sp_filename_list, gt_pmasks_region, gt_spmasks_region, \
        obj_cats = [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],[]
        gt_vs_sem_stats = []
        sem_dbg_rows = []
        inst_vs_sem_stats = []
        inst_masks_list = []
        inst_ref_labels_list = []
        inst_class_ids_list = []
        batch_offsets = [0]
        inst2p_offsets_full_list = []
        inst2p_indices_full_list = []
        inst_bbox_full_list = []
        inst_sem_mode_full_list = []
        inst_filename_list2 = []
        point_offsets = [0]  
        superpoint_bias = 0
        global_unique_class_ids = set()
        target_quality_list = []    
        target_bboxes_list = []
        n_answers = []
        meta_ids = []
        cam_pos_list, cam_lookat_list, cam_dir_list = [], [], []
        cam_valid_list, view_dep_list = [], []
        oracle_rows = []
        nonmatch_rows = []
        upper_tq_rows = []

        for i, data in enumerate(batch):
            try:
                ann_id = data['ann_ids']
                scan_id = data['scan_ids']
                coord = data['coord']
                coord_float = data['coord_float']
                xyz_world = data['xyz_world']
                feat = data['feat']
                src_superpoint = data['superpoint']
                object_id = data['object_id']
                gt_pmask = data['gt_pmask']
                gt_spmask = data['gt_spmask']
                sp_ref_mask = data['sp_ref_mask']
                answers = data['answers']
                captions = data['text_input']
                sp_filename = data['sp_filename']
                gt_pmask_region = data['gt_pmask_region']
                gt_spmask_region = data['gt_spmask_region']
                obj_cat = data['obj_cat']

                inst_masks_b = data['inst_masks']
                inst_ref_labels_b = data['inst_ref_labels']
                inst_class_ids_b = data['inst_class_ids']
                inst2p_offsets_full = data['inst2p_offsets_full']
                inst2p_indices_full = data['inst2p_indices_full']
                inst_bbox_full = data['inst_bbox_full']
                inst_sem_mode_full = data['inst_sem_mode_full']
                inst_filename = data['inst_filename']
                t_qual = data['target_quality']
                target_bbox = data['target_bbox']
                # Camera parameters
                meta_id = data.get('meta_id', f"{scan_id}|{object_id}|{ann_id}")
                cam_pos = data.get('cam_pos', torch.zeros(3))
                cam_lookat = data.get('cam_lookat', torch.zeros(3))
                cam_dir = data.get('cam_dir', torch.zeros(3))
                cam_valid = data.get('cam_valid', torch.tensor(0, dtype=torch.long))
                view_dep = data.get('view_dep', torch.tensor(0, dtype=torch.long))

                gt_sem_pmask = data.get('gt_sem_pmask', None)
                gt_inst_pmask_raw = data.get('gt_inst_pmask_raw', None)

                oracle_row = data.get("candidate_oracle", None)

                if oracle_row is None:
                    oracle_row = {
                        "best_iou": float(data.get("oracle_best_iou", t_qual)),
                        "pos_union_iou": float(data.get("oracle_pos_union_iou", 0.0)),
                        "best_acc25": float(data.get("oracle_best_acc25", 0.0)),
                        "best_acc50": float(data.get("oracle_best_acc50", 0.0)),
                        "pos_union_acc25": float(data.get("oracle_pos_union_acc25", 0.0)),
                        "pos_union_acc50": float(data.get("oracle_pos_union_acc50", 0.0)),
                        "num_cands": int(data.get("oracle_num_cands", 0)),
                        "num_pos": int(data.get("oracle_num_pos", 0)),
                        "best_iou_inst": float(data.get("oracle_best_iou_inst", 0.0)),
                        "best_iou_sem": float(data.get("oracle_best_iou_sem", 0.0)),
                        "best_is_sem": bool(data.get("oracle_best_is_sem", False)),
                    }
                oracle_rows.append(oracle_row)
                # ScanNet semantic coverage
                # Compare candidate coverage against the semantic ground truth.
                if str(scan_id).startswith("scene"):
                    gt_mask_dbg = (gt_pmask > 0.5)

                    gt_ratio = float(gt_mask_dbg.float().mean().item())
                    region_ratio = float((gt_pmask_region > 0.5).float().mean().item())

                    num_cands = 0
                    num_cls_match = 0
                    num_pos = 0

                    cls_cover_gt = 0.0
                    cls_precision = 0.0
                    cls_iou = 0.0
                    cls_ratio = 0.0

                    pos_cover_gt = 0.0
                    pos_precision = 0.0
                    pos_iou = 0.0
                    pos_ratio = 0.0

                    # Compute coverage only for point-level masks of shape [M, N_points].
                    if (
                        inst_masks_b is not None
                        and torch.is_tensor(inst_masks_b)
                        and inst_masks_b.ndim == 2
                        and inst_masks_b.shape[1] == gt_mask_dbg.numel()
                    ):
                        num_cands = int(inst_masks_b.shape[0])

                        if inst_class_ids_b is not None and torch.is_tensor(inst_class_ids_b):
                            cls_match_mask = (inst_class_ids_b == int(object_id))
                        else:
                            cls_match_mask = torch.zeros(num_cands, dtype=torch.bool, device=inst_masks_b.device)

                        if inst_ref_labels_b is not None and torch.is_tensor(inst_ref_labels_b):
                            pos_mask = (inst_ref_labels_b > 0.5)
                        else:
                            pos_mask = torch.zeros(num_cands, dtype=torch.bool, device=inst_masks_b.device)

                        num_cls_match = int(cls_match_mask.sum().item())
                        num_pos = int(pos_mask.sum().item())

                        # Union of same-class candidates
                        if num_cls_match > 0:
                            cls_union = (inst_masks_b[cls_match_mask].sum(dim=0) > 0)
                            inter = (cls_union & gt_mask_dbg).sum().item()
                            union = (cls_union | gt_mask_dbg).sum().item()
                            pred_sum = cls_union.sum().item()
                            gt_sum = gt_mask_dbg.sum().item()

                            cls_cover_gt = inter / (gt_sum + 1e-6)
                            cls_precision = inter / (pred_sum + 1e-6)
                            cls_iou = inter / (union + 1e-6)
                            cls_ratio = pred_sum / (gt_mask_dbg.numel() + 1e-6)

                        # Union of positive candidates
                        if num_pos > 0:
                            pos_union = (inst_masks_b[pos_mask].sum(dim=0) > 0)
                            inter = (pos_union & gt_mask_dbg).sum().item()
                            union = (pos_union | gt_mask_dbg).sum().item()
                            pred_sum = pos_union.sum().item()
                            gt_sum = gt_mask_dbg.sum().item()

                            pos_cover_gt = inter / (gt_sum + 1e-6)
                            pos_precision = inter / (pred_sum + 1e-6)
                            pos_iou = inter / (union + 1e-6)
                            pos_ratio = pred_sum / (gt_mask_dbg.numel() + 1e-6)

                    sem_dbg_rows.append({
                        "scan_id": str(scan_id),
                        "ann_id": int(ann_id),
                        "object_id": int(object_id),
                        "gt_ratio": gt_ratio,
                        "region_ratio": region_ratio,
                        "num_cands": num_cands,
                        "num_cls_match": num_cls_match,
                        "num_pos": num_pos,
                        "cls_cover_gt": cls_cover_gt,
                        "cls_precision": cls_precision,
                        "cls_iou": cls_iou,
                        "cls_ratio": cls_ratio,
                        "pos_cover_gt": pos_cover_gt,
                        "pos_precision": pos_precision,
                        "pos_iou": pos_iou,
                        "pos_ratio": pos_ratio,
                        "target_quality": float(t_qual),
                    })
            except ValueError:
                print("[FATAL ERROR] Mismatched field counts in collater and __getitem__.")
                print("data.keys() =", data.keys())
                raise
            
            # Offset superpoint IDs across scenes in the batch.
            superpoint = src_superpoint + superpoint_bias
            superpoint_bias = superpoint.max().item() + 1
            batch_offsets.append(superpoint_bias)
            meta_ids.append(meta_id)
            cam_pos_list.append(cam_pos)
            cam_lookat_list.append(cam_lookat)
            cam_dir_list.append(cam_dir)
            cam_valid_list.append(cam_valid)
            view_dep_list.append(view_dep)

            ann_ids.append(ann_id)
            scan_ids.append(scan_id)
            coords.append(torch.cat([torch.LongTensor(coord.shape[0], 1).fill_(i), coord], 1))
            coords_float.append(coord_float)
            point_offsets.append(point_offsets[-1] + int(coord_float.shape[0]))

            xyz_worlds.append(xyz_world)
            feats.append(feat)
            superpoints.append(superpoint)
            
            object_ids.append(object_id)
            obj_cats.append(obj_cat) 
            
            gt_pmasks.append(gt_pmask)
            gt_pmasks_region.append(gt_pmask_region)

            # Compare the reference mask with the stored semantic mask.
            if gt_sem_pmask is not None:
                a = (gt_pmask > 0.5)
                b = (gt_sem_pmask > 0.5)

                inter = (a & b).sum().item()
                union = (a | b).sum().item()

                cover_a_by_b = inter / (a.sum().item() + 1e-6)
                cover_b_by_a = inter / (b.sum().item() + 1e-6)
                iou_ab = inter / (union + 1e-6)

                gt_vs_sem_stats.append([cover_a_by_b, cover_b_by_a, iou_ab])


            # Compare the original instance mask with the semantic mask.
            if gt_inst_pmask_raw is not None and gt_sem_pmask is not None:
                a = (gt_inst_pmask_raw > 0.5)
                b = (gt_sem_pmask > 0.5)

                inter = (a & b).sum().item()
                union = (a | b).sum().item()

                cover_inst_by_sem = inter / (a.sum().item() + 1e-6)
                cover_sem_by_inst = inter / (b.sum().item() + 1e-6)
                iou_inst_sem = inter / (union + 1e-6)

                inst_vs_sem_stats.append([cover_inst_by_sem, cover_sem_by_inst, iou_inst_sem])

            # Track the upper bound on IoU and count unmatched samples.
            upper_tq_rows.append(float(t_qual))

            if str(scan_id).startswith("scene"):
                gt_ratio_dbg = float((gt_pmask > 0.5).float().mean().item())
                region_ratio_dbg = float((gt_pmask_region > 0.5).float().mean().item())

                num_cands_dbg = 0
                cls_match_num_dbg = 0

                if inst_masks_b is not None and torch.is_tensor(inst_masks_b):
                    num_cands_dbg = int(inst_masks_b.shape[0])

                if inst_class_ids_b is not None and torch.is_tensor(inst_class_ids_b):
                    cls_match_num_dbg = int((inst_class_ids_b == int(object_id)).sum().item())

                # No candidate of the target class
                if cls_match_num_dbg == 0:
                    nonmatch_rows.append({
                        "scan_id": str(scan_id),
                        "ann_id": int(ann_id),
                        "object_id": int(object_id),
                        "obj_cat": str(obj_cat),
                        "is_scannet200_only": bool(int(object_id) > 19),
                        "cand": num_cands_dbg,
                        "gt": gt_ratio_dbg,
                        "region": region_ratio_dbg,
                    })
            gt_spmasks.append(gt_spmask)
            gt_spmasks_region.append(gt_spmask_region)
            
            sp_ref_masks.append(sp_ref_mask)

            answerss.extend(answers)
            text_input_list.append(captions)
            sp_filename_list.append(sp_filename)
            n_answers.append(len(answers))
            inst_masks_list.append(inst_masks_b)
            inst_ref_labels_list.append(inst_ref_labels_b)
            inst_class_ids_list.append(inst_class_ids_b)

            inst2p_offsets_full_list.append(inst2p_offsets_full)
            inst2p_indices_full_list.append(inst2p_indices_full)
            inst_bbox_full_list.append(inst_bbox_full)
            inst_sem_mode_full_list.append(inst_sem_mode_full)
            inst_filename_list2.append(inst_filename)
            target_quality_list.append(t_qual)

            target_bboxes_list.append(target_bbox)

            # Count instance classes across the full scene before cropping.
            if inst_sem_mode_full is not None:
                if torch.is_tensor(inst_sem_mode_full):
                    full_sem_ids = inst_sem_mode_full.cpu().numpy()
                else:
                    full_sem_ids = inst_sem_mode_full
                
                # Exclude ignored labels.
                valid_ids = full_sem_ids[full_sem_ids >= 0] 
                
                global_unique_class_ids.update(valid_ids.tolist())

        
        # Batch-level semantic diagnostics
        def _is_rank0():
            try:
                import torch.distributed as dist
                return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0
            except Exception:
                return True
        if _is_rank0() and getattr(self, "debug_oracle", True) and len(oracle_rows) > 0 and False:
            self._oracle_collate_step = getattr(self, "_oracle_collate_step", 0) + 1
            freq = int(getattr(self, "oracle_print_freq", 50))

            should_print = (
                self._oracle_collate_step <= 5
                or self._oracle_collate_step % freq == 0
            )

            if should_print :
                n_oracle = len(oracle_rows)

                mean_best_iou = sum(x["best_iou"] for x in oracle_rows) / max(n_oracle, 1)
                mean_best_acc25 = sum(x["best_acc25"] for x in oracle_rows) / max(n_oracle, 1)
                mean_best_acc50 = sum(x["best_acc50"] for x in oracle_rows) / max(n_oracle, 1)

                mean_pos_union_iou = sum(x["pos_union_iou"] for x in oracle_rows) / max(n_oracle, 1)
                mean_pos_union_acc25 = sum(x["pos_union_acc25"] for x in oracle_rows) / max(n_oracle, 1)
                mean_pos_union_acc50 = sum(x["pos_union_acc50"] for x in oracle_rows) / max(n_oracle, 1)

                mean_cands = sum(x["num_cands"] for x in oracle_rows) / max(n_oracle, 1)
                mean_pos = sum(x["num_pos"] for x in oracle_rows) / max(n_oracle, 1)

                mean_inst_best = sum(x["best_iou_inst"] for x in oracle_rows) / max(n_oracle, 1)
                mean_sem_best = sum(x["best_iou_sem"] for x in oracle_rows) / max(n_oracle, 1)
                sem_best_ratio = sum(1.0 for x in oracle_rows if x["best_is_sem"]) / max(n_oracle, 1)

                print(
                    "[CAND-ORACLE] "
                    f"step={self._oracle_collate_step} "
                    f"bs={n_oracle} "
                    f"best_mIoU={mean_best_iou:.4f} "
                    f"best_Acc25={mean_best_acc25:.4f} "
                    f"best_Acc50={mean_best_acc50:.4f} "
                    f"posUnion_mIoU={mean_pos_union_iou:.4f} "
                    f"posUnion_Acc25={mean_pos_union_acc25:.4f} "
                    f"posUnion_Acc50={mean_pos_union_acc50:.4f} "
                    f"cand={mean_cands:.2f} "
                    f"pos={mean_pos:.2f} "
                    f"instBest={mean_inst_best:.4f} "
                    f"semBest={mean_sem_best:.4f} "
                    f"semBestRatio={sem_best_ratio:.4f}"
                )
        batch_offsets = torch.tensor(batch_offsets, dtype=torch.int)
        point_offsets = torch.tensor(point_offsets, dtype=torch.int)
        coords = torch.cat(coords, 0)
        coords_float = torch.cat(coords_float, 0)
        xyz_world = torch.cat(xyz_worlds, 0)
        feats = torch.cat(feats, 0)
        superpoints = torch.cat(superpoints, 0).long()

        sp_centroids = torch_scatter.scatter_mean(coords_float, superpoints, dim=0)

        if self.use_xyz:
            feats = torch.cat((feats, coords_float), dim=1)

        spatial_shape = np.clip((coords.max(0)[0][1:] + 1).numpy(), 128, None)
        voxel_coords, p2v_map, v2p_map = pointgroup_ops.voxelization_idx(coords, len(batch), self.mode)

        out = {
            'ann_ids': ann_ids,
            'scan_ids': scan_ids,
            'voxel_coords': voxel_coords,
            'p2v_map': p2v_map,
            'v2p_map': v2p_map,
            'spatial_shape': spatial_shape,
            'feats': feats,
            'superpoints': superpoints,
            'batch_offsets': batch_offsets,
            'object_ids': object_ids,
            'object_cats': obj_cats,
            'gt_pmasks': gt_pmasks,
            'gt_pmasks_region': gt_pmasks_region,
            'sp_ref_masks': sp_ref_masks,
            "answer": answerss,
            "text_input": text_input_list,
            'lang_tokenss': None,
            'lang_masks': None,
            'n_answers': torch.LongTensor(n_answers),
            'sp_filenames': sp_filename_list,
            'coord_float': coords_float,
            'xyz_world': xyz_world,
            # Keep variable-length instance data in per-scene lists.
            'inst_masks': inst_masks_list,  # [N_inst_b, N_sp_b] per scene
            'inst_ref_labels': inst_ref_labels_list,  # [N_inst_b] per scene
            'inst_class_ids': inst_class_ids_list,  # [N_inst_b] per scene
            'inst2p_offsets_full': inst2p_offsets_full_list,
            'inst2p_indices_full': inst2p_indices_full_list,
            'inst_bbox_full': inst_bbox_full_list,
            'inst_sem_mode_full': inst_sem_mode_full_list,
            'instmeta_filenames': inst_filename_list2,
            'point_offsets': point_offsets,
            'sp_centroids': sp_centroids,  
            'target_quality': torch.tensor(target_quality_list, dtype=torch.float32),
            'target_bboxes': torch.stack(target_bboxes_list, dim=0),
            'meta_ids': meta_ids,
            'cam_pos': torch.stack(cam_pos_list,dim=0).float(), 
            'cam_lookat': torch.stack(cam_lookat_list,dim=0).float(),
            'cam_dir': torch.stack(cam_dir_list,dim=0).float(),
            'cam_valid': torch.stack(cam_valid_list,dim=0).long(),
            'view_dep': torch.stack(view_dep_list,dim=0).long(),
        }
        if len(gt_vs_sem_stats) > 0:
            out['debug_gt_vs_sem_stats'] = torch.tensor(gt_vs_sem_stats, dtype=torch.float32)

        if len(inst_vs_sem_stats) > 0:
            out['debug_inst_vs_sem_stats'] = torch.tensor(inst_vs_sem_stats, dtype=torch.float32)
        return out 
    
    def __len__(self):
        return len(self.annotation)


    def _select_cam_target_from_candidates(
        self,
        object_id: int,
        inst_bbox_full,
        inst_class_ids,
        inst_masks=None,
        xyz_middle=None,
    ):
        """Select a camera target from candidate boxes of the requested class."""
        if inst_bbox_full is None or inst_class_ids is None:
            return None, 0.0

        if torch.is_tensor(inst_bbox_full):
            bbox = inst_bbox_full.detach().cpu().numpy()
        else:
            bbox = np.asarray(inst_bbox_full)

        if torch.is_tensor(inst_class_ids):
            cls_ids = inst_class_ids.detach().cpu().numpy()
        else:
            cls_ids = np.asarray(inst_class_ids)

        if bbox.shape[0] == 0 or cls_ids.shape[0] == 0:
            return None, 0.0

        # Restrict camera targets to candidates of the requested class.
        cand_idx = np.where(cls_ids == int(object_id))[0]
        if cand_idx.size == 0:
            return None, 0.0

        # Score candidates by size.
        if inst_masks is not None:
            if torch.is_tensor(inst_masks):
                area = inst_masks.float().sum(dim=1).detach().cpu().numpy()
            else:
                area = inst_masks.sum(axis=1)
        else:
            size = np.maximum(bbox[:, 3:6], 1e-3)
            area = np.prod(size, axis=1)

        area_score = area[cand_idx] / (area[cand_idx].max() + 1e-6)

        # Favor candidates near the scene center.
        if xyz_middle is not None:
            scene_center = xyz_middle.mean(axis=0)
            dist = np.linalg.norm(bbox[cand_idx, :3] - scene_center[None, :], axis=1)
            dist_score = 1.0 - dist / (dist.max() + 1e-6)
        else:
            dist_score = np.ones_like(area_score)

        # Give size more weight than centrality.
        score = 0.7 * area_score + 0.3 * dist_score
        best_idx = cand_idx[int(score.argmax())]

        return torch.from_numpy(bbox[best_idx]).float(), float(score.max())
    def load_instmeta(self, filename: str):
        """Read instance offsets, point indices, boxes and dominant classes.

        Accept a dictionary or a positional tuple or list.
        """
        meta = torch.load(filename, map_location="cpu")

        if isinstance(meta, dict):
            inst2p_offsets = meta["inst2p_offsets"]
            inst2p_indices = meta["inst2p_indices"]
            inst_bbox = meta.get("inst_bbox", None)
            inst_sem_mode = meta.get("inst_sem_mode", None)
        elif isinstance(meta, (list, tuple)):
            # (inst2p_offsets, inst2p_indices, inst_bbox, inst_sem_mode)
            inst2p_offsets, inst2p_indices = meta[0], meta[1]
            inst_bbox = meta[2] if len(meta) > 2 else None
            inst_sem_mode = meta[3] if len(meta) > 3 else None
        else:
            raise TypeError(f"Unrecognized instmeta format: {type(meta)} in {filename}")

        if not torch.is_tensor(inst2p_offsets):
            inst2p_offsets = torch.as_tensor(inst2p_offsets, dtype=torch.long)
        else:
            inst2p_offsets = inst2p_offsets.long()

        if not torch.is_tensor(inst2p_indices):
            inst2p_indices = torch.as_tensor(inst2p_indices, dtype=torch.long)
        else:
            inst2p_indices = inst2p_indices.long()

        if inst_bbox is not None and (not torch.is_tensor(inst_bbox)):
            inst_bbox = torch.as_tensor(inst_bbox, dtype=torch.float32)
        elif torch.is_tensor(inst_bbox):
            inst_bbox = inst_bbox.float()

        if inst_sem_mode is not None and (not torch.is_tensor(inst_sem_mode)):
            inst_sem_mode = torch.as_tensor(inst_sem_mode, dtype=torch.long)
        elif torch.is_tensor(inst_sem_mode):
            inst_sem_mode = inst_sem_mode.long()

        return inst2p_offsets, inst2p_indices, inst_bbox, inst_sem_mode
    
    def _to_numpy(self, x):
        if x is None:
            return None
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)
    
    def _dedup_masks_by_iou(self, masks, classes=None, iou_thr=0.95):
        """Keep the first of each group of duplicate candidates.

        Instance candidates take precedence when they precede semantic masks.
        """
        if masks is None or masks.shape[0] <= 1:
            return masks, classes

        keep = []
        areas = masks.sum(axis=1).astype(np.float32)

        for i in range(masks.shape[0]):
            if areas[i] <= 0:
                continue

            duplicate = False
            for j in keep:
                inter = np.logical_and(masks[i], masks[j]).sum()
                union = areas[i] + areas[j] - inter
                iou = inter / (union + 1e-6)
                if iou > iou_thr:
                    duplicate = True
                    break

            if not duplicate:
                keep.append(i)

        keep = np.asarray(keep, dtype=np.int64)
        masks = masks[keep]
        if classes is not None:
            classes = classes[keep]
        return masks, classes

    def load_pointcept_instmeta(self, filename, xyz_coords):
        """Load Pointcept predictions and compute boxes from the original [N, 3] coordinates.

        Return dense masks so a point can belong to multiple instances.
        """
        data = torch.load(filename, map_location="cpu")
        
        # Backbone features [N, C]
        # Convert stored features to float32 for computation.
        feat = data['feat'].float() if data['feat'] is not None else None
        
        # Instance masks [M, N]
        pred_masks = data['pred_masks']
        if torch.is_tensor(pred_masks):
            pred_masks = pred_masks.bool()
        else:
            pred_masks = torch.from_numpy(pred_masks).bool()

        # Semantic class IDs [M]
        inst_sem_mode = data['pred_classes']
        if not torch.is_tensor(inst_sem_mode):
            inst_sem_mode = torch.from_numpy(inst_sem_mode).long()
        
        # Confidence scores [M]
        inst_scores = data['pred_scores']
        if not torch.is_tensor(inst_scores):
            inst_scores = torch.from_numpy(inst_scores).float()

        # Derive each bounding box from the points in its predicted mask.
        # pred_masks: [M, N], xyz: [N, 3]
        num_inst = pred_masks.shape[0]
        inst_bbox = torch.zeros((num_inst, 6), dtype=torch.float32)
        
        if not torch.is_tensor(xyz_coords):
            xyz_t = torch.from_numpy(xyz_coords).float()
        else:
            xyz_t = xyz_coords.float()

        for i in range(num_inst):
            mask = pred_masks[i] # [N]
            if mask.any():
                pts = xyz_t[mask] # [K, 3]
                mn = pts.min(dim=0)[0]
                mx = pts.max(dim=0)[0]
                center = (mn + mx) / 2.0
                size = (mx - mn).clamp(min=1e-3)
                inst_bbox[i, :3] = center
                inst_bbox[i, 3:] = size
            else:
                # Empty masks retain a zero box.
                pass

        # Keep overlapping predictions as dense masks.
        inst2p_offsets = None 
        inst2p_indices = None

        return {
            "feat": feat,
            "inst_masks_full": pred_masks,  # [M, N]
            "inst_bbox_full": inst_bbox,    # [M, 6]
            "inst_sem_mode_full": inst_sem_mode, # [M]
            "inst_scores_full": inst_scores # [M]
        }

    def pointcept_mask_to_csr(self, pred_masks, num_points):
        """Convert [M, N] masks to CSR offsets and indices, preserving overlaps."""
        # pred_masks: [M, N] (Bool or 0/1)
        M, N = pred_masks.shape
        
        inst_label = np.full((N,), -1, dtype=np.int64)

        # A point can appear in the index lists of multiple instances.
        
        indices_list = []
        offsets = [0]
        
        for i in range(M):
            pts_idx = np.nonzero(pred_masks[i])[0]
            indices_list.append(pts_idx)
            offsets.append(offsets[-1] + len(pts_idx))
            
        indices = np.concatenate(indices_list) if indices_list else np.array([], dtype=np.int64)
        offsets = np.array(offsets, dtype=np.int64)
        
        return offsets, indices

    # Encode overlapping masks as CSR with repeated point indices.
    
    def _build_scannet_sem_gt(self, semantic_label, superpoint_aug, object_id):
        semantic_label_t = torch.from_numpy(semantic_label).long()
        superpoint_t = torch.from_numpy(superpoint_aug).long()

        gt_pmask, gt_spmask = self.get_ref_mask(semantic_label_t, superpoint_t, int(object_id))
        sem_gt_mask_np = gt_pmask.bool().cpu().numpy()

        return sem_gt_mask_np, gt_pmask, gt_spmask


    def _build_scannet_gt_inst_labels(self, instance_label, semantic_label, object_id):
        num_inst = int(instance_label.max()) + 1 if instance_label.size > 0 else 0

        inst_ref_labels = torch.zeros(num_inst, dtype=torch.float32)
        inst_class_ids = torch.full((num_inst,), -1, dtype=torch.long)

        for i in range(num_inst):
            m = (instance_label == i)
            if not m.any():
                continue

            s = semantic_label[m]
            s = s[s >= 0].astype(np.int64)
            if s.size == 0:
                continue

            cls_i = int(np.bincount(s).argmax())
            inst_class_ids[i] = cls_i

            # Match instances by their dominant semantic class.
            if cls_i == int(object_id):
                inst_ref_labels[i] = 1.0

        return inst_ref_labels, inst_class_ids
    
    def _build_scannet_pred_inst_labels(self, final_masks, sem_gt_mask_np):
        num_pred = final_masks.shape[0]
        inst_ref_labels = torch.zeros(num_pred, dtype=torch.float32)

        if num_pred == 0 or sem_gt_mask_np is None or sem_gt_mask_np.sum() == 0:
            return inst_ref_labels, 0.0

        inter = np.logical_and(final_masks, sem_gt_mask_np[None, :]).sum(axis=1)
        pred_area = final_masks.sum(axis=1)
        cover = inter / (pred_area + 1e-6)  # Fraction of the proposal inside the semantic target mask

        # Multiple proposals may qualify as positives.
        pos_mask = cover > 0.5
        if pos_mask.any():
            inst_ref_labels[pos_mask] = 1.0
        else:
            best_idx = int(np.argmax(cover))
            best_cover = float(cover[best_idx])
            if best_cover > 0.25:
                inst_ref_labels[best_idx] = 1.0

        return inst_ref_labels, float(cover.max())
    def mask_to_csr_overlapping(self, masks, num_points):
        """Encode M point masks as M + 1 offsets and a flat array of point indices.

        Shared points appear in the index range of each matching instance.
        """
        indices_list = []
        offsets = [0]
        
        M = masks.shape[0]
        for i in range(M):
            pts_idx = np.nonzero(masks[i])[0] 
            indices_list.append(pts_idx)
            offsets.append(offsets[-1] + len(pts_idx))
            
        if len(indices_list) > 0:
            indices = np.concatenate(indices_list)
        else:
            indices = np.array([], dtype=np.int64)
            
        offsets = np.array(offsets, dtype=np.int64)
        return offsets, indices

    def compute_bbox_from_mask(self, masks: np.ndarray, xyz: np.ndarray) -> np.ndarray:
        """Compute [cx, cy, cz, sx, sy, sz] for each mask in the coord_float frame.

        The masks have shape [M, N] and the coordinates have shape [N, 3].
        """
        M = masks.shape[0]
        bbox = np.zeros((M, 6), dtype=np.float32)
        for i in range(M):
            pts_idx = np.nonzero(masks[i])[0]
            if pts_idx.size == 0:
                continue
            pts = xyz[pts_idx]
            mn = pts.min(axis=0)
            mx = pts.max(axis=0)
            center = (mn + mx) / 2.0
            size = (mx - mn)
            bbox[i, :3] = center
            bbox[i, 3:] = size
        return bbox
    def remap_csr_indices(self, offsets_orig, indices_orig, orig2new_map):
        """Remap full-scene CSR point indices to the cropped point cloud."""
        offsets_orig = offsets_orig.cpu().numpy()
        indices_orig = indices_orig.cpu().numpy()
        orig2new_map = orig2new_map.cpu().numpy()
        
        I = offsets_orig.shape[0] - 1
        new_indices_list = []
        new_offsets = [0]
        
        for i in range(I):
            s, e = offsets_orig[i], offsets_orig[i+1]
            pts = indices_orig[s:e]  # Original point indices
            
            # A mapping of -1 marks points removed by cropping.
            valid_pts = pts[(pts >= 0) & (pts < len(orig2new_map))]
            new_pts_idx = orig2new_map[valid_pts]
            new_pts_idx = new_pts_idx[new_pts_idx >= 0]
            
            new_indices_list.append(new_pts_idx)
            new_offsets.append(new_offsets[-1] + len(new_pts_idx))
            
        if new_indices_list:
            new_indices = np.concatenate(new_indices_list)
        else:
            new_indices = np.array([], dtype=np.int64)
            
        return torch.from_numpy(np.array(new_offsets)).long(), torch.from_numpy(new_indices).long()
    
    def _save_region_debug_png(
        self,
        out_dir: str,
        scan_id: str,
        ann_id: str,
        xyz: np.ndarray,          # [N,3] float32
        gt_obj: np.ndarray,       # [N] bool/0-1
        gt_region: np.ndarray,    # [N] bool/0-1
        max_pts: int = 20000,
    ):
        # Use a noninteractive backend for rendering on headless machines.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs(out_dir, exist_ok=True)

        xyz = xyz.astype(np.float32)
        gt_obj = gt_obj.astype(bool)
        gt_region = gt_region.astype(bool)

        N = xyz.shape[0]
        if N > max_pts:
            idx = np.random.choice(N, max_pts, replace=False)
            xyz = xyz[idx]
            gt_obj = gt_obj[idx]
            gt_region = gt_region[idx]

        pos_frac = float(gt_region.mean())
        obj_frac = float(gt_obj.mean())

        # Draw object points over region points and the background.
        cls = np.zeros(xyz.shape[0], dtype=np.int32)
        cls[gt_region] = 1
        cls[gt_obj] = 2

        # XY, XZ and YZ projections
        proj = [("XY", 0, 1), ("XZ", 0, 2), ("YZ", 1, 2)]
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for ax, (name, a, b) in zip(axes, proj):
            # Background
            m0 = (cls == 0)
            ax.scatter(xyz[m0, a], xyz[m0, b], s=1, alpha=0.03)

            # Region outside the object
            m1 = (cls == 1)
            ax.scatter(xyz[m1, a], xyz[m1, b], s=2, alpha=0.15)

            # Target object
            m2 = (cls == 2)
            ax.scatter(xyz[m2, a], xyz[m2, b], s=3, alpha=0.9)

            ax.set_title(name)
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")

        fig.suptitle(
            f"{scan_id} | {ann_id} | region_pos={pos_frac:.3f} obj_pos={obj_frac:.3f} | N={N}",
            fontsize=12
        )

        fn = f"{scan_id}_{ann_id}_region{pos_frac:.3f}_obj{obj_frac:.3f}_N{xyz.shape[0]}.png"
        out_path = os.path.join(out_dir, fn)
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close(fig)

        return out_path

    def _is_view_dependent(self, desc: str) -> bool:
        if desc is None:
            return False
        return DIR_REGEX.search(desc) is not None
    
    def _compute_candidate_oracle_stats(
        self,
        candidate_masks,
        gt_mask,
        ref_labels=None,
        split_idx=None,
        eps=1e-6,
    ):
        """Measure candidate coverage against the ground-truth point mask.

        Each row of candidate_masks is a point mask. Optional ref_labels mark
        positive candidates. Rows before split_idx represent instances and the
        remaining rows represent semantic regions.
        """
        stats = {
            "num_cands": 0,
            "num_gt_points": 0,
            "num_pos": 0,

            "best_iou": 0.0,
            "best_idx": -1,
            "best_acc25": 0.0,
            "best_acc50": 0.0,

            "pos_union_iou": 0.0,
            "pos_union_acc25": 0.0,
            "pos_union_acc50": 0.0,

            "best_iou_inst": 0.0,
            "best_iou_sem": 0.0,
            "best_is_sem": False,

            "shape_ok": True,
        }

        if candidate_masks is None or gt_mask is None:
            return stats

        masks = self._to_numpy(candidate_masks)
        gt = self._to_numpy(gt_mask)

        if masks is None or gt is None:
            return stats

        masks = np.asarray(masks)
        gt = np.asarray(gt).reshape(-1)

        if masks.ndim != 2:
            stats["shape_ok"] = False
            return stats

        M, N = masks.shape
        stats["num_cands"] = int(M)

        if M == 0:
            return stats

        if gt.shape[0] != N:
            print(
                "[ORACLE-SHAPE-ERR] "
                f"candidate_masks={masks.shape} gt={gt.shape}"
            )
            stats["shape_ok"] = False
            return stats

        masks_bool = masks.astype(np.bool_) if masks.dtype == np.bool_ else (masks > 0.5)
        gt_bool = gt.astype(np.bool_) if gt.dtype == np.bool_ else (gt > 0.5)

        gt_sum = int(gt_bool.sum())
        stats["num_gt_points"] = gt_sum

        if gt_sum == 0:
            return stats

        inter = np.logical_and(masks_bool, gt_bool[None, :]).sum(axis=1).astype(np.float64)
        union = np.logical_or(masks_bool, gt_bool[None, :]).sum(axis=1).astype(np.float64)
        ious = inter / (union + eps)

        best_idx = int(np.argmax(ious))
        best_iou = float(ious[best_idx])

        stats["best_iou"] = best_iou
        stats["best_idx"] = best_idx
        stats["best_acc25"] = float(best_iou >= 0.25)
        stats["best_acc50"] = float(best_iou >= 0.50)

        if split_idx is not None:
            split_idx = int(max(0, min(int(split_idx), M)))

            if split_idx > 0:
                stats["best_iou_inst"] = float(ious[:split_idx].max())

            if split_idx < M:
                stats["best_iou_sem"] = float(ious[split_idx:].max())

            stats["best_is_sem"] = bool(best_idx >= split_idx)

        if ref_labels is not None:
            ref = self._to_numpy(ref_labels)
            ref = np.asarray(ref).reshape(-1)

            if ref.shape[0] == M:
                pos = ref > 0.5
                stats["num_pos"] = int(pos.sum())

                if pos.any():
                    pos_union = masks_bool[pos].any(axis=0)

                    inter_u = np.logical_and(pos_union, gt_bool).sum()
                    union_u = np.logical_or(pos_union, gt_bool).sum()
                    pos_union_iou = float(inter_u / (union_u + eps))

                    stats["pos_union_iou"] = pos_union_iou
                    stats["pos_union_acc25"] = float(pos_union_iou >= 0.25)
                    stats["pos_union_acc50"] = float(pos_union_iou >= 0.50)

        return stats

    def _compute_region_aabb_adaptive(
        self,
        xyz_middle: np.ndarray,   # [N,3] numpy
        obj_mask: np.ndarray,     # [N] bool numpy (gt_pmask)
        min_c: np.ndarray,        # [3]
        max_c: np.ndarray,        # [3]
        frac_min: float = 0.05,  # Minimum fraction of scene points
        frac_max: float = 0.60,  # Maximum fraction of scene points
        expand_init: float = 0.25,
        max_iter: int = 8,
        hard_max: float = 0.85,  # Fall back to the object mask if the region is too large.
    ) -> np.ndarray:
        """Expand the target box adaptively to control the fraction of points in the region."""
        assert xyz_middle.ndim == 2 and xyz_middle.shape[1] == 3
        assert obj_mask.ndim == 1 and obj_mask.shape[0] == xyz_middle.shape[0]

        size = (max_c - min_c).astype(np.float32)
        size = np.maximum(size, 1e-6)

        expand = float(expand_init)
        region = None
        frac = None

        for _ in range(max_iter):
            lo = min_c - expand * size
            hi = max_c + expand * size
            region = np.all((xyz_middle >= lo) & (xyz_middle <= hi), axis=1)

            # Always include all target points.
            region = np.logical_or(region, obj_mask)

            frac = float(region.mean())
            if frac > frac_max:
                expand *= 0.5
            elif frac < frac_min:
                expand *= 1.5
            else:
                break

        # Use the object mask if the region covers too much of the scene.
        if frac is not None and frac > hard_max:
            region = obj_mask.copy()

        return region

    def _build_scannet_sem_candidate_labels(
        self,
        final_masks: np.ndarray,      # [M, N] bool
        final_classes: np.ndarray,    # [M]
        sem_gt_mask_np: np.ndarray,   # [N] bool
        object_id: int,
        pos_iou_thr: float = 0.25,
        weak_iou_thr: float = 0.10,
    ):
        """Label ScanNet candidates by matching their class to the target class.

        Return the reference labels and the best IoU of a matching candidate
        against the semantic ground-truth mask.
        """
        num_pred = int(final_masks.shape[0])
        inst_ref_labels = torch.zeros(num_pred, dtype=torch.float32)

        if num_pred == 0 or sem_gt_mask_np is None or sem_gt_mask_np.sum() == 0:
            return inst_ref_labels, 0.0

        if torch.is_tensor(final_classes):
            final_classes = final_classes.cpu().numpy()
        else:
            final_classes = np.asarray(final_classes)

        final_classes = final_classes.astype(np.int64)
        sem_gt_mask_np = sem_gt_mask_np.astype(np.bool_)

        # Match candidates by semantic class.
        class_match = (final_classes == int(object_id))
        if not class_match.any():
            return inst_ref_labels, 0.0

        match_indices = np.nonzero(class_match)[0]
        match_masks = final_masks[match_indices]   # [K, N]

        # Measure each match against the semantic ground truth.
        inter = np.logical_and(match_masks, sem_gt_mask_np[None, :]).sum(axis=1)
        union = np.logical_or(match_masks, sem_gt_mask_np[None, :]).sum(axis=1)
        ious = inter / (union + 1e-6)

        best_local = int(np.argmax(ious))
        best_idx = int(match_indices[best_local])
        best_iou = float(ious[best_local])

        # Keep all matches above the threshold.
        # If none qualify, use the best match as a weak positive.
        strong_pos = (ious >= pos_iou_thr)
        if strong_pos.any():
            pos_global = match_indices[strong_pos]
            inst_ref_labels[pos_global] = 1.0
        elif best_iou >= weak_iou_thr:
            inst_ref_labels[best_idx] = 1.0

        return inst_ref_labels, best_iou
    
    def _load_mp3d_sem_point_labels(self, filename, num_points_expected=None):
        """Read per-point semantic predictions as an int64 array of length N.

        Accept NumPy labels or PyTorch files containing labels or logits in
        [N, C] or [C, N] layout.
        """
        ext = osp.splitext(filename)[1].lower()

        if ext == ".npy":
            arr = np.load(filename)
        else:
            data = torch.load(filename, map_location="cpu")

            if isinstance(data, dict):
                x = None
                for k in [
                    "pred", "pred_sem", "semantic_pred", "pred_labels",
                    "semantic_labels", "labels", "sem_labels", "seg_logits", "logits"
                ]:
                    if k in data:
                        x = data[k]
                        break
                if x is None:
                    raise KeyError(f"[MP3D-SEM] no semantic key found in {filename}, keys={list(data.keys())}")
                arr = self._to_numpy(x)
            else:
                arr = self._to_numpy(data)

        arr = np.asarray(arr)

        if arr.ndim == 1:
            sem_pred = arr.astype(np.int64)

        elif arr.ndim == 2:
            if num_points_expected is not None:
                if arr.shape[0] == num_points_expected:
                    sem_pred = arr.argmax(axis=1).astype(np.int64)   # [N, C]
                elif arr.shape[1] == num_points_expected:
                    sem_pred = arr.argmax(axis=0).astype(np.int64)   # [C, N]
                else:
                    raise RuntimeError(
                        f"[MP3D-SEM] cannot infer logits layout: shape={arr.shape}, "
                        f"num_points_expected={num_points_expected}, file={filename}"
                    )
            else:
                # Infer the class axis assuming more points than classes.
                if arr.shape[0] > arr.shape[1]:
                    sem_pred = arr.argmax(axis=1).astype(np.int64)
                else:
                    sem_pred = arr.argmax(axis=0).astype(np.int64)
        else:
            raise RuntimeError(f"[MP3D-SEM] unsupported semantic pred ndim={arr.ndim} in {filename}")

        return sem_pred

    def _build_mp3d_merged_candidate_labels(
        self,
        final_masks: np.ndarray,      # [M, N] bool
        target_mask_np: np.ndarray,   # [N] bool
        pos_iou_thr: float = 0.25,
        weak_iou_thr: float = 0.10,
    ):
        """Label merged MP3D candidates using the complete target mask.

        The target may span multiple local instances.
        """
        num_pred = int(final_masks.shape[0])
        inst_ref_labels = torch.zeros(num_pred, dtype=torch.float32)

        if num_pred == 0 or target_mask_np is None or target_mask_np.sum() == 0:
            return inst_ref_labels, 0.0

        masks_bool = final_masks.astype(np.bool_)
        target_bool = target_mask_np.astype(np.bool_)

        inter = np.logical_and(masks_bool, target_bool[None, :]).sum(axis=1)
        union = np.logical_or(masks_bool, target_bool[None, :]).sum(axis=1)
        ious = inter / (union + 1e-6)

        best_idx = int(np.argmax(ious))
        best_iou = float(ious[best_idx])

        strong_pos = (ious >= pos_iou_thr)
        if strong_pos.any():
            inst_ref_labels[strong_pos] = 1.0
        elif best_iou >= weak_iou_thr:
            inst_ref_labels[best_idx] = 1.0

        return inst_ref_labels, best_iou
    
    def _build_sem_candidates_from_point_labels(
        self,
        sem_pred_full,
        orig_idx_keep,
        min_points=30,
    ):
        sem_pred_crop = sem_pred_full[orig_idx_keep]   # [N_new]

        uniq_cls = np.unique(sem_pred_crop)
        uniq_cls = uniq_cls[uniq_cls >= 0]


        masks = []
        classes = []

        for cls in uniq_cls.tolist():
            m = (sem_pred_crop == int(cls))
            cnt = int(m.sum())
            if cnt < int(min_points):
                continue
            masks.append(m.astype(np.bool_))
            classes.append(int(cls))

        if len(masks) == 0:
            return (
                np.zeros((0, len(orig_idx_keep)), dtype=np.bool_),
                np.zeros((0,), dtype=np.int64),
            )

        return np.stack(masks, axis=0).astype(np.bool_), np.asarray(classes, dtype=np.int64)
    def _merge_mp3d_sem_candidates(
        self,
        scan_id,
        base_masks,
        base_classes,
        orig_idx_keep,
        num_points_new,
        num_points_orig,
    ):
        """Merge semantic masks with the cropped instance candidates.

        Return masks, class IDs and the number of added semantic candidates.
        """
        base_num = 0 if base_masks is None else int(base_masks.shape[0])

        if not getattr(self, "use_mp3d_sem_candidates", False):
            print(f"[MP3D-SEM-MERGE-SKIP] scene={scan_id} reason=use_mp3d_sem_candidates_false")
            return base_masks, base_classes, 0

        norm_scan_id = self._normalize_mp3d_scene_key(scan_id)
        sem_file = self.mp3d_sem_pred_map.get(norm_scan_id, None)

        if sem_file is None:
            print(f"[MP3D-SEM-MERGE-SKIP] scene={scan_id} norm={norm_scan_id} reason=no_sem_file_in_map")
            return base_masks, base_classes, 0

        if not osp.exists(sem_file):
            print(f"[MP3D-SEM-MERGE-SKIP] scene={scan_id} reason=sem_file_not_exists file={sem_file}")
            return base_masks, base_classes, 0


        try:
            sem_pred_full = self._load_mp3d_sem_point_labels(
                sem_file,
                num_points_expected=num_points_orig,
            )
        except Exception as e:
            print(f"[MP3D-SEM-LOAD-FAIL] scene={scan_id} file={sem_file} err={repr(e)}")
            return base_masks, base_classes, 0

        if sem_pred_full is None:
            print(f"[MP3D-SEM-MERGE-SKIP] scene={scan_id} reason=sem_pred_full_none")
            return base_masks, base_classes, 0

            return base_masks, base_classes, 0

        sem_masks, sem_classes = self._build_sem_candidates_from_point_labels(
            sem_pred_full=sem_pred_full,
            orig_idx_keep=orig_idx_keep,
            min_points=self.mp3d_sem_min_points,
        )

        if sem_masks is None or sem_masks.shape[0] == 0:
            print(f"[MP3D-SEM-MERGE-SKIP] scene={scan_id} reason=no_sem_masks_after_build")
            return base_masks, base_classes, 0

        # Count points in each semantic candidate.
        sem_sizes = sem_masks.sum(axis=1)


        if base_masks is None or base_num == 0:
            merged_masks = sem_masks.astype(np.bool_)
            merged_classes = sem_classes.astype(np.int64)
        else:
            merged_masks = np.concatenate(
                [base_masks.astype(np.bool_), sem_masks.astype(np.bool_)],
                axis=0,
            )
            merged_classes = np.concatenate(
                [base_classes.astype(np.int64), sem_classes.astype(np.int64)],
                axis=0,
            )

        before_dedup = int(merged_masks.shape[0])
        merged_masks, merged_classes = self._dedup_masks_by_iou(
            merged_masks,
            merged_classes,
            iou_thr=self.mp3d_sem_dedup_iou,
        )
        after_dedup = int(merged_masks.shape[0])
        added_after_dedup = after_dedup - base_num

        assert merged_masks.shape[1] == num_points_new, \
            f"[MP3D-SEM-MERGE] merged N={merged_masks.shape[1]} != N_new={num_points_new}"

        return merged_masks, merged_classes, max(0, added_after_dedup)


import math
import torch

def safe_normalize(x, eps=1e-6):
    return x / x.norm(dim=-1, keepdim=True).clamp(min=eps)

def infer_view_mode(question: str):
    q = question.lower()

    wall_like = [
        "window", "curtain", "blinds", "mirror", "poster",
        "board", "whiteboard", "blackboard", "sign",
        "door", "doorway", "entrance", "exit"
    ]
    interact_like = [
        "sit", "seating", "relax", "lounge", "watch",
        "work", "study", "type", "computer",
        "cook", "wash", "clean", "open", "place",
        "store", "hold", "use"
    ]

    if any(k in q for k in wall_like):
        return "interior"
    if any(k in q for k in interact_like):
        return "open_side"
    return "mixed"


def build_pseudo_cam_from_box_and_text(
    question,           # str
    target_bbox,        # Tensor [6] = [cx, cy, cz, w, h, l]
    scene_xyz,          # Tensor [N, 3]
    all_inst_centers=None,  # Tensor [I, 3] or None
):
    device = scene_xyz.device
    dtype = scene_xyz.dtype

    if target_bbox is None or torch.isnan(target_bbox).any():
        return (
            torch.zeros(3, device=device, dtype=dtype),
            torch.zeros(3, device=device, dtype=dtype),
            torch.tensor(0, device=device, dtype=torch.long),
        )

    c_t = target_bbox[:3]
    size = target_bbox[3:6].clamp(min=1e-3)

    # scene center
    c_s = scene_xyz.mean(dim=0)

    # inward direction
    u_in = c_s - c_t
    if u_in.norm() < 1e-6:
        u_in = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)
    u_in = safe_normalize(u_in.unsqueeze(0)).squeeze(0)

    # candidate radius
    rho = (0.6 * torch.sqrt(size[0] ** 2 + size[1] ** 2) + 0.5).clamp(0.8, 2.0)
    dz = (0.15 * size[2]).clamp(-0.05, 0.25)

    # open-side direction by 8-dir sampling
    thetas = torch.arange(8, device=device, dtype=dtype) * (2.0 * math.pi / 8.0)
    dirs = torch.stack([
        torch.cos(thetas),
        torch.sin(thetas),
        torch.zeros_like(thetas)
    ], dim=-1)  # [8,3]

    cand_pos = c_t.unsqueeze(0) + rho * dirs
    cand_pos[:, 2] = cand_pos[:, 2] + dz

    if all_inst_centers is not None and all_inst_centers.shape[0] > 1:
        dmat = torch.cdist(cand_pos.float(), all_inst_centers.float())  # [8, I]
        free_score = dmat.min(dim=1)[0].to(dtype)
        k = int(free_score.argmax().item())
        u_open = dirs[k]
    else:
        u_open = u_in

    mode = infer_view_mode(question)
    if mode == "interior":
        u = u_in
    elif mode == "open_side":
        u = u_open
    else:
        u = safe_normalize((0.6 * u_in + 0.4 * u_open).unsqueeze(0)).squeeze(0)

    cam_pos = c_t + rho * u
    cam_pos[2] = cam_pos[2] + dz

    cam_dir = safe_normalize((c_t - cam_pos).unsqueeze(0)).squeeze(0)
    cam_valid = torch.tensor(1, device=device, dtype=torch.long)

    return cam_pos, cam_dir, cam_valid


QUESTION_LIST = [
    "Please identify the room first then segment the object according to the given 3D scene and the description: {description}.",
    "Given the 3D scene, provide the room first then segment the object according to the description: {description}.",
    "Respond the room mask first then the segmentation mask of the object: {description}.",
]

ROOM_TYPE_LIST = [
    "bathroom", "bedroom", "closet", "dining room", "entryway", "familyroom",
    "garage", "hallway", "library", "laundryroom", "kitchen", "living room",
    "conference room", "lounge", "office", "porch", "game", "stairs",
    "toilet", "utility room", "tv", "workout", "outdoor areas", "balcony",
    "other room", "bar", "classroom", "dining booth", "spa", "junk"
]

ANSWER_LIST = [
    "The location of {location} is [LOC]. The mask is [SEG].",
    "Sure, the location of {location} is [LOC] and the mask is [SEG].",
    "Sure, the location of {location} is [LOC]. The segmentation result is [SEG].",
]

DIR_PATTERNS = [
    r"\bleft\b", r"\bright\b",
    r"\bfront\b", r"\bbehind\b", r"\bback\b",
    r"\bfacing\b", r"\bin front of\b", r"\bin the back\b",
    r"\bon the left\b", r"\bon the right\b",
    r"\bleftmost\b", r"\brightmost\b",
]
 
DIR_REGEX = re.compile("|".join(DIR_PATTERNS), flags=re.IGNORECASE)


