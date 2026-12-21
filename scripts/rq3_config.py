"""Write experiments/rq3/config.json: every setting of the RQ3 experiment in one place (read by the docs)."""
import json
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import ANGLES, CONF, IOU, LENGTHS, OUT  # noqa: E402


def main():
    import pandas as pd
    import torch
    res = pd.read_csv(os.path.join(OUT, 'predictions', 'results.csv'))
    r = res.iloc[0]
    cfg = dict(
        research_question='RQ3: object aspect ratio x motion-blur direction -> detection and deblurring',
        data=dict(images='experiments/data/eval1000/sharp (1000 COCO val2017 images, PNG, original resolution)',
                  annotations='experiments/data/annotations/instances_eval1000.json',
                  n_images=1000, objects='non-crowd GT boxes (crowd = ignore region, as COCOeval)'),
        blur=dict(kind='linear motion blur, one kernel per condition, applied on the fly to the sharp image',
                  angles_deg=ANGLES, lengths_px=LENGTHS,
                  angle_convention='image coords (x right, y down); 0 = horizontal, 45 = top-left to bottom-right '
                                   '(\\), 90 = vertical, 135 = top-right to bottom-left (/)',
                  length_definition='a horizontal line of length L covers L pixels; the diagonal has the same '
                                    'Euclidean length (not sqrt(2) L)',
                  kernel='blur_kernels.linear_kernel: 16 samples/px along the segment, bilinear sub-pixel splat, '
                         'normalised to sum 1, centroid at the centre pixel',
                  convolution='cv2.filter2D (correlation with the flipped kernel = convolution), BORDER_REFLECT, '
                              'float32, rounded to uint8; no noise, no JPEG, no resize',
                  calibration='none: physical length fixed, PSNR measured per direction (not matched)'),
        restoration=dict(models={'v2_mobilenet': 'fpn_mobilenet, weights/fpn_mobilenet.h5',
                                 'v2_inception': 'fpn_inception, weights/fpn_inception.h5'},
                         weights_changed=False, retrained=False,
                         bn_mode='train-mode BatchNorm (per-image statistics) exactly as the original predict.py; '
                                 'eval mode was tested on 50 images and rejected (see smoke/)',
                         grad='torch.no_grad'),
        detector=dict(model=r.yolo, imgsz=int(r.imgsz), conf=float(r.yolo_conf), nms_iou=float(r.yolo_iou),
                      max_det=int(r.max_det), precision='fp32', batch=1),
        evaluation=dict(official='pycocotools COCOeval bbox mAP50-95 / mAP50 / S-M-L (unchanged)',
                        object_level=f'same class, IoU >= {IOU}, score >= {CONF}, one-to-one greedy by score '
                                     '(COCOeval matching, crowd = ignore, max 100 dets)',
                        size_groups='COCO small < 32^2 <= medium < 96^2 <= large on annotation area',
                        ar_groups='EV <= 0.5 < V < 0.8 <= S <= 1.25 < H < 2.0 <= EH (AR = W / H)',
                        bootstrap='image-clustered, multinomial weights, B = 2000, seed 0 (percentile 95% CI)',
                        cv='GroupKFold(5) by image_id for the logistic models'),
        seed=int(r.seed), gpu=r.gpu, torch=torch.__version__, python=platform.python_version(),
        sharp_baseline='experiments/eval/detections/none__sharp.json (RQ1 run, identical YOLO settings)')
    json.dump(cfg, open(os.path.join(OUT, 'config.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(cfg, indent=1)[:400])


if __name__ == '__main__':
    main()
