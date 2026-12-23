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
from lavis.datasets.datasets.scannet200_constants import CLASS_LABELS_200,VALID_CLASS_IDS_200

class SEGA3DScanReferDataset(BaseDataset):
    def __init__(self, text_processor, pts_root, ann_paths, candidate_cfg=None, split=None):
        """
        vis_root (string): Root directory of images (e.g. coco/images/)
        ann_root (string): directory to store the annotation file
        """
        super().__init__(text_processor, pts_root, ann_paths)
        candidate_cfg = dict(candidate_cfg or {})
        self.scene_ids = {}
        n = 0
        self.use_xyz = True
        self.mode = 4
        new_annotation = []
        for ann in self.annotation:
            try:
                img_id = ann["scene_id"]
                if img_id not in self.scene_ids.keys():
                    self.scene_ids[img_id] = n
                    n += 1
                new_annotation.append(ann)
            except:
                pass


        if split is None:
            split = "train" if "train" in ann_paths[0] else "val"
        self.training = split == "train"
        self.prefix = "train_sp_refined" if self.training else "val_sp_refined"

        self.with_label = True
        self.annotation = new_annotation
        self.sp_filenames = self.get_sp_filenames()
        
        # Index scene files once for lookup in __getitem__.
        self.sp_map = {}
        for p in self.sp_filenames:
            # Scene files follow the pattern {scene_id}_refer.pth.
            sid = osp.basename(p).replace('_refer.pth', '')
            self.sp_map[sid] = p

        self.short_question_list = QUESTION_LIST
        self.answer_list = ANSWER_LIST
        self.with_elastic = True
        self.aug = True     
        # Index instance metadata by scene.
        self.inst_dir = osp.join(self.pts_root, "scannetv2", f"{self.prefix}_instance")
        print(f"[INFO] Loading instance metadata from {self.inst_dir}")

        self.inst_filenames = sorted(glob.glob(osp.join(self.inst_dir, "*.*")))
        assert len(self.inst_filenames) > 0, f"Empty instmeta dir: {self.inst_dir}"

        self.inst_map = {}
        for p in self.inst_filenames:
            base = osp.basename(p)
            m = re.search(r"(scene\d{4}_\d{2})", base)
            if m:
                sid = m.group(1)
            else:
                # Accept alternative metadata filenames.
                sid = base.replace("_instmeta.pt", "").replace("_instance.pt", "").replace("_instance.pth", "")
            self.inst_map[sid] = p
        self.gt_prob = 0.3 if self.training else 0.0
        self.use_prediction = True

        self.copy_paste_prob = 0.5 if self.training else 0.0
        self.tem = 0
        self.tem2 = 0
        # rescue pseudo-instance configs
        self.enable_rescue_candidates = False

        # Separate candidate bank for recovery
        self.enable_rescue_bank = True
        self.rescue_anchor_topk = 4
        self.rescue_score_thresh = 0.10

        self.rescue_min_points = 80
        self.rescue_max_points_ratio = 0.12

        self.rescue_dilate_scales = (1.15, 1.35)
        self.rescue_use_same_class_union = True
        self.rescue_union_topk = 1
        self.rescue_union_max_dist_ratio = 1.25

        self.rescue_min_added_ratio = 0.10
        self.rescue_max_added_ratio = 1.00

        self.rescue_max_bank = 6
        self.dump_dataset_debug_jsonl = False
        self.dump_dataset_debug_path = "outputs/dataset_stats_rank{rank}.jsonl"


        # Merge ScanNet20 and ScanNet200 predictions.
        self.use_prediction = True

        self.pred_root_v2 = candidate_cfg.get("scannet20", osp.join(pts_root, "candidates", "scannet20"))
        self.pred_root_200 = candidate_cfg.get("scannet200", osp.join(pts_root, "candidates", "scannet200"))

        self.use_merged_prediction = True

        # Apply the category whitelist only to ScanNet200.
        self.pred_whitelist_txt = candidate_cfg.get("whitelist", osp.join(pts_root, "candidates", "whitelist_standard.txt"))
        self.enforce_pred_whitelist = True
        self.strict_pred_whitelist = False
        self._pred_missing_whitelist_printed = False

        # IoU threshold for removing duplicate candidates
        self.pred_merge_dedup_iou = 0.98

        self._pred_debug_count = 0
        self._pred_debug_max = 2
        self._pred_whitelist_init_printed = False

        self.pred_whitelist_names = self._load_pred_whitelist_names(self.pred_whitelist_txt)

        # Infer the label space from the first set of predicted classes.
        self.pred_id_space = None          # "contig" or "raw"
        self.pred_label2id = None
        self.pred_whitelist_ids = None

        # Map alternative category names to ScanNet200 labels.
        self.pred_name_alias = {
            "computer_tower": "computer tower",
            "paper_towel_dispenser": "paper towel dispenser",
            "soap_dispenser": "soap dispenser",
            "toilet_paper": "toilet paper",
            "toilet_paper_dispenser": "toilet paper dispenser",
            "storage_bin": "storage bin",

            # Approximate category matches
            "night_lamp": "lamp",
            "organizer_shelf": "storage organizer",
            "shoe_rack": "rack",
            "instrument_case": "guitar case",
            "rug": "mat",
        }

    def _normalize_label_name(self, s: str) -> str:
        return s.strip().lower().replace("_", " ")
    
    def _detect_pred_id_space(self, class_ids_np: np.ndarray) -> str:
        u = set(np.unique(class_ids_np).tolist())

        contig_ids = set(range(len(CLASS_LABELS_200)))   # 0..199
        raw_ids = set(VALID_CLASS_IDS_200)  # Original ScanNet IDs

        if len(u) == 0:
            raise ValueError("[WHITELIST] empty pred_classes")

        if u.issubset(contig_ids):
            return "contig"

        if u.issubset(raw_ids):
            return "raw"

        raise ValueError(
            f"[WHITELIST] unknown pred_classes id space: "
            f"min={class_ids_np.min()}, max={class_ids_np.max()}, "
            f"sample={sorted(list(u))[:20]}"
        )
    
    def _build_scannet200_label2id(self, id_space: str):
        names = [self._normalize_label_name(x) for x in CLASS_LABELS_200]

        if id_space == "contig":
            return {name: i for i, name in enumerate(names)}

        if id_space == "raw":
            return {name: raw_id for name, raw_id in zip(names, VALID_CLASS_IDS_200)}

        raise ValueError(f"[WHITELIST] unknown id_space: {id_space}")

    def get_sp_filenames(self):
        filenames = glob.glob(osp.join(self.pts_root, 'scannetv2', self.prefix, '*' + '_refer.pth'))
        assert len(filenames) > 0, 'Empty dataset.'
        filenames = sorted(filenames)
        return filenames
        
    def load(self, filename):

        
        data = torch.load(filename)

        if isinstance(data, (list, tuple)):
            if self.with_label:
                # Tuple fields are xyz, rgb, superpoint, semantic labels and instance labels.
                xyz, rgb, superpoint, sem_labels, instance_labels = data
            else:
                xyz, rgb, superpoint = data
                sem_labels = np.zeros(xyz.shape[0], dtype=np.float32)
                instance_labels = np.zeros(xyz.shape[0], dtype=np.float32)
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
        data = self.annotation[index]
        scan_id = data["scene_id"]
        object_id = int(data["object_id"])
        ann_id = int(data["ann_id"])
        camera = data["camera"]        
        # Process the referring expression.
        description = self.text_processor(data["description"])
        question_template = random.choice(self.short_question_list)
        question = question_template.format(description=description)
        obj_cat = data["object_name"]
        
        answers = [random.choice(self.answer_list)]

        # Load the uncropped scene.
        sp_filename = self.sp_map.get(scan_id)
        if sp_filename is None:
             sp_filename = os.path.join(self.pts_root, "scannetv2", self.prefix, f"{scan_id}_refer.pth")
             if not os.path.exists(sp_filename):
                 raise FileNotFoundError(f"Missing refer file for {scan_id}")

        # data_loaded: (xyz, rgb, superpoint, sem_labels, instance_labels)
        data_loaded = self.load(sp_filename)
        
        # Select the source of instance masks.
        use_prediction_global = getattr(self, "use_prediction", False)
        pred_filename_v2 = os.path.join(self.pred_root_v2, f"{scan_id}.pt") if use_prediction_global else None
        pred_filename_200 = os.path.join(self.pred_root_200, f"{scan_id}.pt") if use_prediction_global else None

        has_pred_v2 = (pred_filename_v2 is not None and os.path.exists(pred_filename_v2))
        has_pred_200 = (pred_filename_200 is not None and os.path.exists(pred_filename_200))
        has_any_pred = has_pred_v2 or has_pred_200
        if not self.training and not (has_pred_v2 and has_pred_200):
            missing = [p for p, exists in [(pred_filename_v2, has_pred_v2),
                                          (pred_filename_200, has_pred_200)] if not exists]
            raise FileNotFoundError(f"Missing predicted candidate banks for {scan_id}: {missing}")

        mode_switch = "gt"

        if use_prediction_global and has_any_pred:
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
        is_pred_mode = (mode_switch == "pred")


        # Apply the same crop and augmentation pipeline to both sources.

        if self.training:
            data_trans = self.transform_train(*data_loaded, desc=data["description"], camera=camera)
            (xyz, xyz_middle, feat, superpoint_aug, semantic_label, instance_label, uniq_sp_ids_full, xyz_world, orig_idx_keep,
            cam_pos, cam_lookat, cam_dir, cam_valid, view_dep) = data_trans
        else:
            data_trans = self.transform_test(*data_loaded, camera=camera, desc=data["description"])
            (xyz, xyz_middle, feat, superpoint_aug, semantic_label, instance_label, uniq_sp_ids_full, xyz_world, orig_idx_keep,
            cam_pos, cam_lookat, cam_dir, cam_valid, view_dep) = data_trans

        # Count instances of the target class in the current scene.
        sem_inst_info = self.get_semantic_instance_info(
            semantic_label=semantic_label,
            instance_label=instance_label,
            object_id=object_id,
        )

        target_sem_id = sem_inst_info["target_sem_id"]
        target_sem_inst_count = sem_inst_info["target_sem_inst_count"]
        is_unique_sem = sem_inst_info["is_unique_sem"]
        is_multiple_sem = sem_inst_info["is_multiple_sem"]
        target_valid_for_sem_count = sem_inst_info["target_valid"]
        # Prepare instance indices, bounding boxes and reference labels.
        inst2p_offsets_full = None
        inst2p_indices_full = None
        inst_bbox_full = None
        inst_sem_mode_full = None
        inst_ref_labels = None
        inst_masks = None
        inst_class_ids = None
        target_quality = 0.0
        if is_pred_mode:
            masks_v2 = np.zeros((0, xyz.shape[0]), dtype=np.uint8)
            classes_v2 = np.zeros((0,), dtype=np.int64)
            scores_v2 = np.zeros((0,), dtype=np.float32)

            masks_200 = np.zeros((0, xyz.shape[0]), dtype=np.uint8)
            classes_200 = np.zeros((0,), dtype=np.int64)
            scores_200 = np.zeros((0,), dtype=np.float32)

            if has_pred_v2:
                masks_v2, classes_v2, scores_v2 = self._load_pred_candidates_from_pt(
                    pred_filename_v2,
                    orig_idx_keep,
                    apply_whitelist=False,  # Keep all ScanNet20 classes.
                )

            if has_pred_200:
                masks_200, classes_200, scores_200 = self._load_pred_candidates_from_pt(
                    pred_filename_200,
                    orig_idx_keep,
                    apply_whitelist=True,  # Apply the category whitelist only to ScanNet200.
                )

            final_masks, inst_sem_mode_full, inst_scores_full, num_drop_dup = \
                self._merge_v2_and_200_candidates(
                    masks_v2, classes_v2, scores_v2,
                    masks_200, classes_200, scores_200,
                )

            num_rescue_added = 0
            inst_masks_list_np = [final_masks[i].astype(np.uint8) for i in range(final_masks.shape[0])]
            inst_bbox_np = self.compute_bbox_from_mask(final_masks, xyz_middle)
            inst_bbox_list_np = [inst_bbox_np[i].astype(np.float32) for i in range(inst_bbox_np.shape[0])]

            inst_sem_mode_list_np = [int(x) for x in inst_sem_mode_full.tolist()]

            inst_masks_list_np, inst_bbox_list_np, inst_sem_mode_list_np, num_rescue_added = \
                self._append_rescue_candidates_pred(
                    xyz_middle,  # Use the same coordinate frame as the bounding boxes.
                    inst_masks_list_np,
                    inst_bbox_list_np,
                    inst_sem_mode_list_np,
                )
            
            if len(inst_masks_list_np) > 0:
                final_masks = np.stack(inst_masks_list_np, axis=0).astype(np.uint8)
                inst_bbox_np = np.stack(inst_bbox_list_np, axis=0).astype(np.float32)
                inst_sem_mode_full = np.array(inst_sem_mode_list_np, dtype=np.int64)
            else:
                final_masks = np.zeros((0, xyz.shape[0]), dtype=np.uint8)
                inst_bbox_np = np.zeros((0, 6), dtype=np.float32)
                inst_sem_mode_full = np.zeros((0,), dtype=np.int64)
                num_rescue_added = 0

            # Build CSR indices after finalizing the candidate set.
            inst2p_offsets_full, inst2p_indices_full = self.mask_to_csr_overlapping(final_masks, xyz.shape[0])
            inst2p_offsets_full = torch.from_numpy(inst2p_offsets_full).long()
            inst2p_indices_full = torch.from_numpy(inst2p_indices_full).long()

            inst_bbox_full = torch.from_numpy(inst_bbox_np).float()

            assert final_masks.shape[1] == xyz_middle.shape[0], \
                f"final_masks N={final_masks.shape[1]} != xyz_middle N={xyz_middle.shape[0]}"

            # Match the final candidates to the target.
            num_pred = final_masks.shape[0]
            inst_ref_labels = torch.zeros(num_pred, dtype=torch.float32)

            gt_obj_mask = (instance_label == object_id)  # [N_new]

            if gt_obj_mask.sum() > 0 and num_pred > 0:
                inter = np.logical_and(final_masks, gt_obj_mask[None, :]).sum(axis=1)
                union = np.logical_or(final_masks, gt_obj_mask[None, :]).sum(axis=1)
                ious = inter / (union + 1e-6)

                best_idx = np.argmax(ious)
                best_iou = ious[best_idx]

                target_quality = float(best_iou)
                if best_iou > 0.25:
                    inst_ref_labels[best_idx] = 1.0

            inst_masks = torch.from_numpy(final_masks).float()
            inst_class_ids = torch.from_numpy(inst_sem_mode_full).long()
            inst_sem_mode_full = torch.from_numpy(inst_sem_mode_full).long()

        else:
            # Load ground-truth instance metadata.
            inst_filename = self.inst_map.get(scan_id)
            if inst_filename is None:
                raise FileNotFoundError(f"Missing instmeta file for {scan_id}")
            
            off_orig, idx_orig, _, inst_sem_mode_full = self.load_instmeta(inst_filename)
            # Remap full-scene CSR indices to the crop.
            max_idx = int(idx_orig.max().item()) if idx_orig.numel() > 0 else -1
            orig2new = torch.full((max_idx + 1,), -1, dtype=torch.long)
            
            orig_idx_keep_t = torch.as_tensor(orig_idx_keep, dtype=torch.long)
            if orig_idx_keep_t.numel() > 0 and max_idx >= 0:
                valid_mask = (orig_idx_keep_t <= max_idx)
                orig2new[orig_idx_keep_t[valid_mask]] = torch.arange(valid_mask.sum(), dtype=torch.long)
            
            inst2p_offsets_full, inst2p_indices_full = self.remap_csr_indices(off_orig, idx_orig, orig2new)
            
            # Assign reference labels to ground-truth instances.
            num_inst = int(instance_label.max().item()) + 1

            inst_ref_labels = torch.zeros(num_inst, dtype=torch.float32)
            if 0 <= object_id < num_inst:
                inst_ref_labels[object_id] = 1.0

            # Recompute boxes in the same augmented coordinate frame as coord_float.
            inst_bbox_full = torch.zeros((num_inst, 6), dtype=torch.float32)
            for i in range(num_inst):
                pts_i = xyz_middle[instance_label == i]
                if pts_i.shape[0] > 0:
                    inst_bbox_full[i, :3] = torch.from_numpy(pts_i.min(axis=0)).float()
                    inst_bbox_full[i, 3:] = torch.from_numpy(pts_i.max(axis=0)).float()

            # Align semantic labels with the retained instances.
            if torch.is_tensor(inst_sem_mode_full) and inst_sem_mode_full.numel() >= num_inst:
                inst_sem_mode_full = inst_sem_mode_full[:num_inst]
                
            # Build superpoint masks for auxiliary supervision.
            num_sp = int(superpoint_aug.max().item()) + 1
            inst_masks = torch.zeros(num_inst, num_sp, dtype=torch.float32)
            inst_masks[instance_label, superpoint_aug] = 1.0
            target_quality = 1.0
            # Assign one class per instance.
            inst_class_ids = torch.full((num_inst,), -1, dtype=torch.long)
            for i in range(num_inst):
                m = (instance_label == i)
                if m.any():
                    # Most frequent point label
                    s = semantic_label[m]
                    valid_s = s[s>=0]
                    if valid_s.size > 0: 
                        inst_class_ids[i] = torch.bincount(torch.from_numpy(valid_s).long()).argmax()

        # Ground-truth masks for auxiliary losses
        instance_label_tensor = torch.from_numpy(instance_label).long()
        superpoint_tensor = torch.from_numpy(superpoint_aug).long()
        
        # The object ID selects the target point mask.
        gt_pmask, gt_spmask = self.get_ref_mask(instance_label_tensor, superpoint_tensor, object_id)
        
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
            region_label_tensor = torch.from_numpy(region_label)
            gt_pmask_region, gt_spmask_region = self.get_ref_mask_region(region_label_tensor, superpoint_tensor)
        else:
            gt_pmask_region = torch.zeros_like(gt_pmask)
            gt_spmask_region = torch.zeros_like(gt_spmask)
            target_bbox = torch.zeros(6, dtype=torch.float32)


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
            'cam_pos': torch.from_numpy(cam_pos).float(),
            'cam_lookat': torch.from_numpy(cam_lookat).float(),
            'cam_dir': torch.from_numpy(cam_dir).float(),
            'cam_valid': torch.tensor(int(cam_valid), dtype=torch.long),
            'view_dep': torch.tensor(int(view_dep), dtype=torch.long),
            'num_rescue_added': int(num_rescue_added) if is_pred_mode else 0,
            'target_sem_id': int(target_sem_id),
            'target_sem_inst_count': int(target_sem_inst_count),
            'is_unique_sem': int(is_unique_sem),
            'is_multiple_sem': int(is_multiple_sem),
            'target_valid_for_sem_count': int(target_valid_for_sem_count),
        }

    def collater(self, batch):
        ann_ids, scan_ids, coords, coords_float,xyz_worlds, feats, superpoints, object_ids, \
        gt_pmasks, gt_spmasks, sp_ref_masks, lang_tokenss, lang_masks, lang_words, \
        answerss, text_input_list, sp_filename_list, gt_pmasks_region, gt_spmasks_region, \
        obj_cats = [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [],[]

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
        no_tgt_flags = []
        best_iou_list = []
        meta_id_list_for_stat = []

        rescue_added_list = []
        target_sem_id_list = []
        target_sem_inst_count_list = []
        is_unique_sem_list = []
        is_multiple_sem_list = []
        target_valid_for_sem_count_list = []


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
                target_sem_id = int(data.get('target_sem_id', -1))
                target_sem_inst_count = int(data.get('target_sem_inst_count', -1))
                is_unique_sem = int(data.get('is_unique_sem', 0))
                is_multiple_sem = int(data.get('is_multiple_sem', 0))
                target_valid_for_sem_count = int(data.get('target_valid_for_sem_count', 0))
                # All-zero reference labels indicate that no candidate matches the target.
                if torch.is_tensor(inst_ref_labels_b):
                    has_tgt_idx = bool((inst_ref_labels_b > 0.5).any().item())
                else:
                    inst_ref_labels_b_t = torch.as_tensor(inst_ref_labels_b)
                    has_tgt_idx = bool((inst_ref_labels_b_t > 0.5).any().item())

                no_tgt_flags.append(not has_tgt_idx)
                best_iou_list.append(float(t_qual))
                meta_id_list_for_stat.append(meta_id)
                rescue_added_list.append(int(data.get("num_rescue_added", 0)))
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
            target_sem_id_list.append(target_sem_id)
            target_sem_inst_count_list.append(target_sem_inst_count)
            is_unique_sem_list.append(is_unique_sem)
            is_multiple_sem_list.append(is_multiple_sem)
            target_valid_for_sem_count_list.append(target_valid_for_sem_count)

            def _is_rank0():
                try:
                    import torch.distributed as dist
                    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0
                except Exception:
                    return True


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
        # Fraction of samples without a target candidate
        num_batch = len(no_tgt_flags)
        num_no_tgt = int(sum(no_tgt_flags))
        ratio_no_tgt = num_no_tgt / max(num_batch, 1)

        # Mean best IoU for unmatched samples
        no_tgt_best_ious = [best_iou_list[k] for k, flag in enumerate(no_tgt_flags) if flag]
        mean_no_tgt_best_iou = sum(no_tgt_best_ious) / max(len(no_tgt_best_ious), 1)

        def _is_rank0():
            try:
                import torch.distributed as dist
                return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0
            except Exception:
                return True

        if self.dump_dataset_debug_jsonl and _is_rank0():
            rank = 0
            try:
                import torch.distributed as dist
                if dist.is_available() and dist.is_initialized():
                    rank = dist.get_rank()
            except Exception:
                pass

            jsonl_path = self.dump_dataset_debug_path.format(rank=rank)
            os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)

            record = {
                "batch_size": len(no_tgt_flags),
                "num_no_tgt": int(sum(no_tgt_flags)),
                "ratio_no_tgt": float(sum(no_tgt_flags) / max(len(no_tgt_flags), 1)),
                "mean_best_iou_no_tgt": float(
                    np.mean([best_iou_list[k] for k, f in enumerate(no_tgt_flags) if f]) if any(no_tgt_flags) else 0.0
                ),
                "mean_rescue_added": float(np.mean(rescue_added_list) if len(rescue_added_list) > 0 else 0.0),
                "cases": [
                    {
                        "meta_id": meta_id_list_for_stat[k],
                        "no_tgt": bool(no_tgt_flags[k]),
                        "best_iou": float(best_iou_list[k]),
                        "num_rescue_added": int(rescue_added_list[k]),
                    }
                    for k in range(len(no_tgt_flags))
                ]
            }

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
            'target_sem_ids': torch.tensor(target_sem_id_list, dtype=torch.long),
            'target_sem_inst_counts': torch.tensor(target_sem_inst_count_list, dtype=torch.long),
            'is_unique_sem': torch.tensor(is_unique_sem_list, dtype=torch.long),
            'is_multiple_sem': torch.tensor(is_multiple_sem_list, dtype=torch.long),
            'target_valid_for_sem_count': torch.tensor(target_valid_for_sem_count_list, dtype=torch.long),
        }
        return out 
    
    def __len__(self):
        return len(self.annotation)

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

    # Encode overlapping masks as CSR with repeated point indices.
    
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
    

    def _is_view_dependent(self, desc: str) -> bool:
        if desc is None:
            return False
        return DIR_REGEX.search(desc) is not None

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
    
    def _mask_from_center_size(self, xyz_world_crop, center, size):
        half = size / 2.0
        lo = center - half
        hi = center + half
        inside = np.all((xyz_world_crop >= lo) & (xyz_world_crop <= hi), axis=1)
        return inside
    
    def _mask_to_indices_bbox(self, mask_bool, xyz_world_crop):
        idx = np.nonzero(mask_bool)[0].astype(np.int64)
        if len(idx) == 0:
            return None, None
        pts = xyz_world_crop[idx]
        pmin = pts.min(axis=0)
        pmax = pts.max(axis=0)
        center = (pmin + pmax) / 2.0
        size = np.clip(pmax - pmin, 1e-3, None)
        bbox = np.concatenate([center, size], axis=0).astype(np.float32)
        return idx, bbox
    
    def _append_rescue_candidates_pred(
        self,
        xyz_world_crop,
        inst_masks_list,
        inst_bbox_list,
        inst_sem_mode_list,
    ):
        if (not self.enable_rescue_candidates) or len(inst_masks_list) == 0:
            return inst_masks_list, inst_bbox_list, inst_sem_mode_list, 0

        N = xyz_world_crop.shape[0]
        new_masks = []
        new_bboxes = []
        new_sem = []
        num_added = 0

        # centers for nearest-neighbor union
        centers = np.stack([b[:3] for b in inst_bbox_list], axis=0) if len(inst_bbox_list) > 0 else np.zeros((0, 3), dtype=np.float32)

        for i, bbox_i in enumerate(inst_bbox_list):
            if num_added >= len(inst_bbox_list) * self.rescue_max_new_per_inst:
                break

            center_i = bbox_i[:3].copy()
            size_i = bbox_i[3:6].copy()

            # A. dilate rescue
            if self.rescue_mode in ["dilate", "dilate_union"]:
                size_new = size_i * self.rescue_dilate_scale
                mask_new = self._mask_from_center_size(xyz_world_crop, center_i, size_new)

                if mask_new.sum() >= self.rescue_min_points and mask_new.sum() <= int(N * self.rescue_max_points_ratio):
                    idx_new, bbox_new = self._mask_to_indices_bbox(mask_new, xyz_world_crop)
                    if idx_new is not None:
                        new_masks.append(mask_new.astype(np.uint8))
                        new_bboxes.append(bbox_new)
                        new_sem.append(inst_sem_mode_list[i] if len(inst_sem_mode_list) > i else -1)
                        num_added += 1

            # B. nearest union rescue
            if self.rescue_mode == "dilate_union" and len(inst_bbox_list) > 1:
                dist = np.linalg.norm(centers - center_i[None, :], axis=1)
                dist[i] = 1e9
                nn_ids = np.argsort(dist)[:self.rescue_neighbor_topk]

                for j in nn_ids:
                    bbox_j = inst_bbox_list[int(j)]
                    c_j, s_j = bbox_j[:3], bbox_j[3:6]

                    lo = np.minimum(center_i - size_i / 2.0, c_j - s_j / 2.0)
                    hi = np.maximum(center_i + size_i / 2.0, c_j + s_j / 2.0)
                    center_u = (lo + hi) / 2.0
                    size_u = np.clip(hi - lo, 1e-3, None)

                    mask_u = self._mask_from_center_size(xyz_world_crop, center_u, size_u)
                    if mask_u.sum() >= self.rescue_min_points and mask_u.sum() <= int(N * self.rescue_max_points_ratio):
                        idx_u, bbox_u = self._mask_to_indices_bbox(mask_u, xyz_world_crop)
                        if idx_u is not None:
                            new_masks.append(mask_u.astype(np.uint8))
                            new_bboxes.append(bbox_u)
                            new_sem.append(inst_sem_mode_list[i] if len(inst_sem_mode_list) > i else -1)
                            num_added += 1
                            break

        # append
        for m, b, s in zip(new_masks, new_bboxes, new_sem):
            inst_masks_list.append(m)
            inst_bbox_list.append(b)
            inst_sem_mode_list.append(s)

        return inst_masks_list, inst_bbox_list, inst_sem_mode_list, num_added
    
    def _mask_iou(self, a: np.ndarray, b: np.ndarray) -> float:
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        return float(inter) / float(union + 1e-6)
    
    def _merge_v2_and_200_candidates(
        self,
        masks_v2, classes_v2, scores_v2,
        masks_200, classes_200, scores_200,
    ):
        merged_masks = [m.astype(np.uint8) for m in masks_v2]
        merged_classes = [int(c) for c in classes_v2.tolist()]
        merged_scores = [float(s) for s in scores_v2.tolist()]

        num_drop_dup = 0

        for i in range(masks_200.shape[0]):
            m_new = masks_200[i]
            is_dup = False

            for m_old in merged_masks:
                iou = self._mask_iou(m_new, m_old)
                if iou >= self.pred_merge_dedup_iou:
                    is_dup = True
                    num_drop_dup += 1
                    break

            if not is_dup:
                merged_masks.append(m_new.astype(np.uint8))
                merged_classes.append(int(classes_200[i]))
                merged_scores.append(float(scores_200[i]))

        if len(merged_masks) == 0:
            N = masks_v2.shape[1] if masks_v2.ndim == 2 else (
                masks_200.shape[1] if masks_200.ndim == 2 else 0
            )
            return (
                np.zeros((0, N), dtype=np.uint8),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float32),
                num_drop_dup,
            )

        return (
            np.stack(merged_masks, axis=0).astype(np.uint8),
            np.array(merged_classes, dtype=np.int64),
            np.array(merged_scores, dtype=np.float32),
            num_drop_dup,
        )
    
    def _load_pred_candidates_from_pt(
        self,
        pred_filename,
        orig_idx_keep,
        apply_whitelist=False,
    ):
        pred_data = torch.load(pred_filename, map_location="cpu")

        pt_masks = pred_data["pred_masks"]
        if torch.is_tensor(pt_masks):
            pt_masks = pt_masks.cpu().numpy()
        else:
            pt_masks = np.asarray(pt_masks)

        pt_classes = pred_data["pred_classes"]
        if torch.is_tensor(pt_classes):
            pt_classes = pt_classes.cpu().numpy()
        else:
            pt_classes = np.asarray(pt_classes)

        if "pred_scores" in pred_data:
            pt_scores = pred_data["pred_scores"]
            if torch.is_tensor(pt_scores):
                pt_scores = pt_scores.cpu().numpy()
            else:
                pt_scores = np.asarray(pt_scores)
        else:
            pt_scores = np.ones((pt_classes.shape[0],), dtype=np.float32)

        # Restrict predictions to the crop.
        cropped_masks = pt_masks[:, orig_idx_keep]

        # Drop masks that are empty after cropping.
        valid_inst = (cropped_masks.sum(axis=1) > 0)
        masks = cropped_masks[valid_inst]
        classes = pt_classes[valid_inst]
        scores = pt_scores[valid_inst]

        # Filter ScanNet200 classes against the whitelist.
        if apply_whitelist:
            self._ensure_pred_whitelist_ready(classes)
            keep = np.isin(classes.astype(np.int64),
                        np.array(sorted(self.pred_whitelist_ids), dtype=np.int64))
            masks = masks[keep]
            classes = classes[keep]
            scores = scores[keep]

        return masks.astype(np.uint8), classes.astype(np.int64), scores.astype(np.float32)

    
    def _load_pred_whitelist_names(self, txt_path):
        if txt_path is None or (not os.path.exists(txt_path)):
            raise FileNotFoundError(f"[WHITELIST] missing txt: {txt_path}")

        names = []
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if (not s) or s.startswith("#"):
                    continue
                names.append(s)

        if len(names) == 0:
            raise ValueError(f"[WHITELIST] empty txt: {txt_path}")
        return names


    def _ensure_pred_whitelist_ready(self, class_ids_np: np.ndarray):
        if self.pred_whitelist_ids is not None:
            return

        self.pred_id_space = self._detect_pred_id_space(class_ids_np)
        self.pred_label2id = self._build_scannet200_label2id(self.pred_id_space)

        self.pred_whitelist_ids, resolved, missing = self._map_whitelist_names_to_ids(
            self.pred_whitelist_names,
            self.pred_label2id,
            strict=self.strict_pred_whitelist,
        )

    def _map_whitelist_names_to_ids(self, names, label2id, strict=False):
        ids = []
        resolved = []
        missing = []

        for raw_name in names:
            key = self._normalize_label_name(raw_name)

            if key in label2id:
                ids.append(label2id[key])
                resolved.append((raw_name, key))
                continue

            # Try category aliases after an exact match fails.
            alias = self.pred_name_alias.get(raw_name, None)
            if alias is None:
                alias = self.pred_name_alias.get(key, None)

            if alias is not None:
                alias_key = self._normalize_label_name(alias)
                if alias_key in label2id:
                    ids.append(label2id[alias_key])
                    resolved.append((raw_name, alias_key))
                    continue

            missing.append(raw_name)

        ids = sorted(set(ids))

        # In strict mode, reject any unknown category.
        if strict and len(missing) > 0:
            raise KeyError(f"[WHITELIST] names not found in CLASS_LABELS_200: {missing}")

        # At least one category must resolve in either mode.
        if len(ids) == 0:
            raise ValueError(
                f"[WHITELIST] no valid whitelist ids mapped. missing={missing}"
            )

        return set(ids), resolved, missing
    
    def get_semantic_instance_info(self, semantic_label, instance_label, object_id):
        """Count instances of the target semantic class in the current scene or crop.

        The semantic and instance labels are pointwise. The object ID identifies
        the target instance. Return its class, the instance count for that class,
        uniqueness flags and whether the target is present.
        """
        sem = np.asarray(semantic_label).astype(np.int64)
        inst = np.asarray(instance_label).astype(np.int64)
        obj_id = int(object_id)

        target_mask = (inst == obj_id)
        if target_mask.sum() == 0:
            return {
                "target_sem_id": -1,
                "target_sem_inst_count": -1,
                "is_unique_sem": 0,
                "is_multiple_sem": 0,
                "target_valid": 0,
            }

        target_sem_vals = sem[target_mask]
        target_sem_vals = target_sem_vals[target_sem_vals >= 0]

        if target_sem_vals.size == 0:
            return {
                "target_sem_id": -1,
                "target_sem_inst_count": -1,
                "is_unique_sem": 0,
                "is_multiple_sem": 0,
                "target_valid": 1,
            }

        vals, cnts = np.unique(target_sem_vals, return_counts=True)
        target_sem_id = int(vals[np.argmax(cnts)])

        # Count ground-truth instances by dominant semantic class.
        same_sem_inst_ids = []
        valid_inst_ids = np.unique(inst)
        valid_inst_ids = valid_inst_ids[valid_inst_ids >= 0]

        for iid in valid_inst_ids.tolist():
            m = (inst == int(iid))
            if m.sum() == 0:
                continue

            sem_i = sem[m]
            sem_i = sem_i[sem_i >= 0]
            if sem_i.size == 0:
                continue

            v_i, c_i = np.unique(sem_i, return_counts=True)
            inst_sem_id = int(v_i[np.argmax(c_i)])

            if inst_sem_id == target_sem_id:
                same_sem_inst_ids.append(int(iid))

        target_sem_inst_count = int(len(set(same_sem_inst_ids)))

        return {
            "target_sem_id": int(target_sem_id),
            "target_sem_inst_count": target_sem_inst_count,
            "is_unique_sem": int(target_sem_inst_count == 1),
            "is_multiple_sem": int(target_sem_inst_count > 1),
            "target_valid": 1,
        }

QUESTION_LIST = [
    "Use local spatial cues to disambiguate the target object, then output the local cue and segmentation mask: {description}",
    "Resolve the target using relative position and nearby reference objects, then output the local cue and segmentation mask: {description}",
]

QUESTION_LIST_VIEW = [
    "Use directional relations such as left, right, front, or behind to disambiguate the target object, then output the local cue and segmentation mask: {description}",
    "Focus on viewpoint-sensitive spatial relations and nearby reference objects to identify the target, then output the local cue and segmentation mask: {description}",
]

ANSWER_LIST = [
    "The local cue is [LOC], and the segmentation mask is [SEG]."
]

DIR_PATTERNS = [
    r"\bleft\b", r"\bright\b",
    r"\bfront\b", r"\bbehind\b", r"\bback\b",
    r"\bfacing\b", r"\bin front of\b", r"\bin the back\b",
    r"\bon the left\b", r"\bon the right\b",
    r"\bleftmost\b", r"\brightmost\b",
]
 
DIR_REGEX = re.compile("|".join(DIR_PATTERNS), flags=re.IGNORECASE)
