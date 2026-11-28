import math
from collections import deque
import os
import cv2
import torch

from lib.models.mqa_psti import build_mqa_psti
from lib.test.tracker.basetracker import BaseTracker
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
from lib.test.tracker.data_utils import Preprocessor
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond


class MQAPSTI(BaseTracker):
    def __init__(self, params, dataset_name):
        super().__init__(params)

        network = build_mqa_psti(params.cfg, training=False)
        ckpt = torch.load(
            self.params.checkpoint,
            map_location="cpu",
            weights_only=False  #  关键
        )
        network.load_state_dict(ckpt["net"], strict=True)

        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()

        self.preprocessor = Preprocessor()
        self.state = None

        # template update
        self.update_interval = self.cfg.TEST.UPDATE_INTERVAL or 15
        self.last_update_frame = 0

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(
            torch.tensor([self.feat_sz, self.feat_sz]).long(),
            centered=True
        ).cuda()

        self.debug = params.debug
        self.use_visdom = params.debug
        self.frame_id = 0

        self.save_all_boxes = params.save_all_boxes
        self.z_dict1 = {}

        # 4-frame template queue（你原逻辑）
        self.template_deque = deque(maxlen=self.cfg.DATA.TEMPLATE.NUMBER - 1)

    # =====================================================
    # 🔥 核心：彻底解决你所有 READ_IMAGE 问题的地方
    # =====================================================
    def _read_image(self, seq, frame_num):
        """
        Override BaseTracker._read_image
        Support RGB and RGBT sequences
        """
        from lib.train.data.image_loader import default_image_loader

        # ===== RGBT =====
        if hasattr(seq, "frames_v") and hasattr(seq, "frames_i"):
            path_v, path_i = seq.get_frame_paths(frame_num)

            img_v = default_image_loader(path_v)
            img_i = default_image_loader(path_i)

            if img_v is None or img_i is None:
                raise FileNotFoundError(
                    f"[READ_IMAGE][RGBT FAILED]\n"
                    f"  visible : {path_v}\n"
                    f"  infrared: {path_i}"
                )

            # 拼成 6 通道：RGB + IR
            image = cv2.merge([
                img_v[:, :, 0], img_v[:, :, 1], img_v[:, :, 2],
                img_i[:, :, 0], img_i[:, :, 1], img_i[:, :, 2]
            ])
            return image

        # ===== RGB only =====
        else:
            path = seq.frames[frame_num]
            img = default_image_loader(path)

            if img is None:
                raise FileNotFoundError(f"[READ_IMAGE][RGB FAILED] {path}")

            return img

    # =====================================================
    # 初始化
    # =====================================================
    def initialize(self, image, info: dict):
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'],
            self.params.template_factor,
            output_sz=self.params.template_size
        )

        template = self.preprocessor.process(z_patch_arr, z_amask_arr)
        self.z_dict1 = template

        self.last_update_frame = 0
        self.update_interval = self.cfg.TEST.UPDATE_INTERVAL or 15
        self.template_deque.clear()
        for _ in range(self.template_deque.maxlen):
            self.template_deque.append(self.z_dict1.tensors)

        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(
                info['init_bbox'], resize_factor,
                template.tensors.device
            ).squeeze(1)
            self.box_mask_z = generate_mask_cond(
                self.cfg, 1, template.tensors.device, template_bbox
            )

        self.state = info['init_bbox']
        self.frame_id = 0

        if self.save_all_boxes:
            return {"all_boxes": info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES}

    # =====================================================
    # Tracking
    # =====================================================
    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1
        prev_state = list(self.state)

        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state,
            self.params.search_factor,
            output_sz=self.params.search_size
        )

        search = self.preprocessor.process(x_patch_arr, x_amask_arr)

        templates = torch.cat([self.z_dict1.tensors, *self.template_deque], dim=0)
        template_v, template_i = templates.split(3, dim=1)

        with torch.no_grad():
            out_dict = self.network.forward(
                template=[template_v, template_i],
                search=[search.tensors[:, :3], search.tensors[:, 3:]],
                ce_template_mask=self.box_mask_z
            )

        response = self.output_window * out_dict['score_map']
        pred_boxes, score = self.network.box_head.cal_bbox(
            response,
            out_dict['size_map'],
            out_dict['offset_map'],
            return_score=True
        )

        pred_box = (
            pred_boxes.view(-1, 4).mean(dim=0)
            * self.params.search_size / resize_factor
        ).tolist()

        mapped_pred_box = self.map_box_back(pred_box, resize_factor)
        mapped_pred_box = clip_box(mapped_pred_box, H, W, margin=10)

        # -------- template update --------
        if (self.cfg.TEST.DTUS and self.template_deque.maxlen and
                score > self.cfg.TEST.CONFIDENCE_THRESHOLD and
                self.frame_id - self.last_update_frame >= self.update_interval):
            z_patch_arr, _, z_amask_arr = sample_target(
                image, mapped_pred_box,
                self.params.template_factor,
                output_sz=self.params.template_size
            )
            template = self.preprocessor.process(z_patch_arr, z_amask_arr)
            self.template_deque.append(template.tensors)
            self.last_update_frame = self.frame_id
            if self.cfg.TEST.UPDATE_INTERVAL == 0:
                iou = self._box_iou_xywh(prev_state, mapped_pred_box)
                if iou > 0.7 and score > 0.7:
                    self.update_interval = 25
                elif iou < 0.4 or score < 0.5:
                    self.update_interval = 5
                else:
                    self.update_interval = 15

        self.state = mapped_pred_box
        return {"target_bbox": self.state}

    # =====================================================
    # utils
    # =====================================================
    @staticmethod
    def _box_iou_xywh(a, b):
        x = max(0., min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0]))
        y = max(0., min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1]))
        intersection = x * y
        union = a[2]*a[3] + b[2]*b[3] - intersection
        return intersection / union if union > 0 else 0.

    def map_box_back(self, pred_box, resize_factor):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]

        cx, cy, w, h = pred_box
        half = 0.5 * self.params.search_size / resize_factor

        cx_real = cx + (cx_prev - half)
        cy_real = cy + (cy_prev - half)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]


def get_tracker_class():
    return MQAPSTI