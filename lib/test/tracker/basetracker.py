# lib/test/tracker/basetracker.py
import time
import os
import cv2
import numpy as np
import torch
from _collections import OrderedDict
from lib.train.data.image_loader import default_image_loader
from lib.train.data.processing_utils import transform_image_to_crop
from lib.vis.visdom_cus import Visdom


class BaseTracker:
    """Base class for all trackers."""

    def __init__(self, params):
        self.params = params
        self.visdom = None

    def predicts_segmentation_mask(self):
        return False

    def initialize(self, image, info: dict) -> dict:
        """Overload this function in your tracker. This should initialize the model."""
        raise NotImplementedError

    def track(self, image, info: dict = None) -> dict:
        """Overload this function in your tracker. This should track in the frame and update the model."""
        raise NotImplementedError

    def visdom_draw_tracking(self, image, box, segmentation=None):
        if self.visdom is None:
            return
        if isinstance(box, OrderedDict):
            box = [v for k, v in box.items()]
        else:
            box = (box,)
        if segmentation is None:
            self.visdom.register((image, *box), 'Tracking', 1, 'Tracking')
        else:
            self.visdom.register((image, *box, segmentation), 'Tracking', 1, 'Tracking')

    def transform_bbox_to_crop(self, box_in, resize_factor, device, box_extract=None, crop_type='template'):
        # box_in: list [x1, y1, w, h], not normalized
        # box_extract: same as box_in
        # out bbox: Torch.tensor [1, 1, 4], x1y1wh, normalized
        if crop_type == 'template':
            crop_sz = torch.Tensor([self.params.template_size, self.params.template_size])
        elif crop_type == 'search':
            crop_sz = torch.Tensor([self.params.search_size, self.params.search_size])
        else:
            raise NotImplementedError

        box_in = torch.tensor(box_in)
        if box_extract is None:
            box_extract = box_in
        else:
            box_extract = torch.tensor(box_extract)

        template_bbox = transform_image_to_crop(box_in, box_extract, resize_factor, crop_sz, normalize=True)
        template_bbox = template_bbox.view(1, 1, 4).to(device)
        return template_bbox

    # ===========================
    # 关键：统一读帧（RGB / RGBT）
    # ===========================
    def _read_frame(self, seq, frame_num: int):
        """
        Read a frame for RGB or RGBT sequence.
        - RGB: return HxWx3 RGB uint8
        - RGBT: return HxWx6 RGB uint8 (concat visible RGB + infrared RGB)
        """
        # ---- RGBT branch ----
        if hasattr(seq, "frames_v") and hasattr(seq, "frames_i"):
            path_v, path_i = seq.frames_v[frame_num], seq.frames_i[frame_num]

            # 把 "/" 这种直接定位出来
            if not isinstance(path_v, str) or not isinstance(path_i, str) or path_v.strip() == "" or path_i.strip() == "":
                raise RuntimeError(f"[READ_FRAME] empty path at frame {frame_num}: v={path_v}, i={path_i}")
            if path_v == "/" or path_i == "/":
                raise RuntimeError(f"[READ_FRAME] got ROOT '/' at frame {frame_num}: v={path_v}, i={path_i}")

            if (not os.path.isfile(path_v)) or (not os.path.isfile(path_i)):
                raise FileNotFoundError(
                    f"[READ_FRAME] file not found at frame {frame_num}:\n"
                    f"  v={path_v} (isfile={os.path.isfile(path_v)})\n"
                    f"  i={path_i} (isfile={os.path.isfile(path_i)})"
                )

            im_v = cv2.imread(path_v, cv2.IMREAD_COLOR)
            im_i = cv2.imread(path_i, cv2.IMREAD_COLOR)
            if im_v is None or im_i is None:
                raise RuntimeError(
                    f"[READ_FRAME] cv2.imread failed at frame {frame_num}:\n"
                    f"  v={path_v} (im_v is None={im_v is None})\n"
                    f"  i={path_i} (im_i is None={im_i is None})"
                )

            im_v = cv2.cvtColor(im_v, cv2.COLOR_BGR2RGB)
            im_i = cv2.cvtColor(im_i, cv2.COLOR_BGR2RGB)
            return np.concatenate([im_v, im_i], axis=2)  # H,W,6

        # ---- RGB-only branch ----
        path = seq.frames[frame_num]
        if not isinstance(path, str) or path.strip() == "":
            raise RuntimeError(f"[READ_FRAME] empty RGB path at frame {frame_num}: {path}")
        if path == "/":
            raise RuntimeError(f"[READ_FRAME] got ROOT '/' at frame {frame_num}: {path}")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"[READ_FRAME] RGB file not found at frame {frame_num}: {path}")

        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"[READ_FRAME] cv2.imread failed at frame {frame_num}: {path}")
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    # ==================================================
    # 可选：如果你的 runner 调用 self._read_image(...)，
    # 直接给它一个兼容壳（避免你到处改）
    # ==================================================


    def _read_image(self, seq, frame_num):
        """
        Unified image reader.
        Supports:
          - RGB sequences
          - RGBT sequences (Sequence_RGBT)
        """
        # ---------- RGBT ----------
        if hasattr(seq, "frames_v") and hasattr(seq, "frames_i"):
            path_v, path_i = seq.get_frame_paths(frame_num)

            img_v = default_image_loader(path_v)
            img_i = default_image_loader(path_i)

            if img_v is None or img_i is None:
                raise FileNotFoundError(
                    f"[READ_IMAGE] failed\n"
                    f"  visible:  {path_v}\n"
                    f"  infrared: {path_i}"
                )

            # 🔑 关键：拼成 6 通道，后面 tracker 才能 [:3] [:3:]
            return np.concatenate([img_v, img_i], axis=2)

        # ---------- RGB only ----------
        else:
            path = seq.frames[frame_num]
            img = default_image_loader(path)
            if img is None:
                raise FileNotFoundError(f"[READ_IMAGE] failed: {path}")
            return img

    # ===========================
    # visdom 部分（保持原样）
    # ===========================
    def _init_visdom(self, visdom_info, debug):
        visdom_info = {} if visdom_info is None else visdom_info
        self.pause_mode = False
        self.step = False
        self.next_seq = False
        if debug > 0 and visdom_info.get('use_visdom', True):
            try:
                self.visdom = Visdom(debug, {'handler': self._visdom_ui_handler, 'win_id': 'Tracking'},
                                     visdom_info=visdom_info)
            except:
                time.sleep(0.5)
                print('!!! WARNING: Visdom could not start, so using matplotlib visualization instead !!!\n'
                      '!!! Start Visdom in a separate terminal window by typing \'visdom\' !!!')

    def _visdom_ui_handler(self, data):
        if data['event_type'] == 'KeyPress':
            if data['key'] == ' ':
                self.pause_mode = not self.pause_mode
            elif data['key'] == 'ArrowRight' and self.pause_mode:
                self.step = True
            elif data['key'] == 'n':
                self.next_seq = True