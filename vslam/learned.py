"""SuperPoint keypoints + LightGlue matching, behind the same interface as OrbFeatures.

    feat = SuperPointLightGlue()          # CUDA if available, else CPU
    kps, desc = feat.detect(gray)         # kps[i].pt = (x, y)
    ia, ib = feat.match(desc_a, desc_b)   # index arrays of matches

So the stereo triangulation, PnP, loop verification and stress-test code run unchanged:
`vo.feat = SuperPointLightGlue()` is all it takes.

LightGlue matches keypoints, not descriptors alone: it needs each keypoint's position and the
image size. So each row of `desc` packs [x, y, image_width, image_height, 256 descriptor
values]. Every place in the pipeline that selects descriptor rows (desc[keep], ...) keeps the
positions aligned for free.

Needs:  pip install torch --index-url https://download.pytorch.org/whl/cu124
        pip install https://github.com/cvg/LightGlue/archive/refs/heads/main.zip
Pretrained weights download automatically on first use.
"""
import cv2
import numpy as np

PACK = 4           # columns before the descriptor: x, y, width, height


class SuperPointLightGlue:
    def __init__(self, max_keypoints: int = 2048, device: str = None, filter_threshold: float = 0.1):
        import torch
        from lightglue import LightGlue, SuperPoint
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint", filter_threshold=filter_threshold).eval().to(self.device)
        self.name = f"SuperPoint+LightGlue ({self.device.type})"

    # ------------------------------------------------------------------ #
    def detect(self, gray: np.ndarray):
        t = self.torch
        img = t.from_numpy(gray).float().div(255.0)[None, None].to(self.device)
        with t.inference_mode():
            f = self.extractor.extract(img)
        kp = f["keypoints"][0].cpu().numpy().astype(np.float32)
        d = f["descriptors"][0].cpu().numpy().astype(np.float32)
        h, w = gray.shape[:2]
        size = np.tile(np.array([w, h], np.float32), (len(kp), 1))
        desc = np.hstack([kp, size, d])
        kps = [cv2.KeyPoint(float(x), float(y), 8) for x, y in kp]
        return kps, desc

    def match(self, desc_a: np.ndarray, desc_b: np.ndarray):
        empty = (np.empty(0, int), np.empty(0, int))
        if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
            return empty
        t = self.torch

        def feats(d):
            d = t.from_numpy(np.ascontiguousarray(d, dtype=np.float32)).to(self.device)
            return {"keypoints": d[None, :, :2], "descriptors": d[None, :, PACK:],
                    "image_size": d[None, 0, 2:4]}

        with t.inference_mode():
            out = self.matcher({"image0": feats(desc_a), "image1": feats(desc_b)})
        m = out["matches"][0].cpu().numpy()
        if len(m) == 0:
            return empty
        return m[:, 0].astype(int), m[:, 1].astype(int)
