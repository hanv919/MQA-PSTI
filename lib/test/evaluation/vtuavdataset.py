from pathlib import Path

import numpy as np

from lib.test.evaluation.data import BaseDataset, SequenceList, Sequence_RGBT
from lib.test.utils.load_text import load_text


class VTUAVDataset(BaseDataset):
    """Track all paired frames of each sequence in the short-term test split."""

    def __init__(self):
        super().__init__()
        root = Path(self.env_settings.vtuav_path) / "test_ST"
        if (root / "test_ST").is_dir():
            root = root / "test_ST"
        self.sequences = sorted(p for p in root.iterdir() if p.is_dir() and (p / "rgb").is_dir())
        if not self.sequences:
            raise ValueError(f"No VTUAV-ST sequences in {root}")

    def __len__(self):
        return len(self.sequences)

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(path) for path in self.sequences])

    @staticmethod
    def _construct_sequence(path):
        def frames(modality):
            return {int(p.stem): str(p) for p in (path / modality).iterdir()
                    if p.suffix.lower() in {".jpg", ".png", ".bmp"}}

        visible, infrared = frames("rgb"), frames("ir")
        if not visible or visible.keys() != infrared.keys():
            raise ValueError(f"Unpaired RGB-T frames in {path}")
        ids = sorted(visible)
        def boxes(modality):
            annotation = np.atleast_2d(load_text(path / f"{modality}.txt", delimiter=[None, ","]))
            if annotation.shape[1] == 8:
                points = annotation.reshape(-1, 4, 2)
                origin = points.min(axis=1)
                return np.column_stack((origin, points.max(axis=1) - origin))
            return annotation

        rgb_gt, ir_gt = boxes("rgb"), boxes("ir")
        if rgb_gt.shape != ir_gt.shape or rgb_gt.shape[1] != 4:
            raise ValueError(f"Expected paired xywh annotations in {path}")
        indices = np.arange(len(ids)) if len(rgb_gt) == len(ids) else np.flatnonzero(
            (np.asarray(ids) - ids[0]) % 10 == 0)
        if len(indices) != len(rgb_gt):
            raise ValueError(f"{path.name}: {len(indices)} annotated frame IDs for {len(rgb_gt)} boxes")
        seq = Sequence_RGBT(path.name, [visible[i] for i in ids], [infrared[i] for i in ids],
                            "vtuav", rgb_gt)
        seq.annotation_indices = indices
        seq.infrared_ground_truth = ir_gt
        return seq
