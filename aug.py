from typing import List

import albumentations as albu


def get_transforms(size: int, scope: str = 'geometric', crop='random', seed=None):
    augs = {'weak': albu.Compose([albu.HorizontalFlip(),
                                  ]),
            'geometric': albu.OneOf([albu.HorizontalFlip(p=1.0),
                                     albu.ShiftScaleRotate(p=1.0),
                                     albu.Transpose(p=1.0),
                                     albu.OpticalDistortion(p=1.0),
                                     albu.ElasticTransform(p=1.0),
                                     ])
            }

    aug_fn = augs[scope]
    crop_fn = {'random': albu.RandomCrop(size, size, p=1.0),
               'center': albu.CenterCrop(size, size, p=1.0)}[crop]
    pad = albu.PadIfNeeded(size, size)

    # albumentations 2.x ignores global seeds and uses Compose's own RNG (seed=None -> unseeded).
    pipeline = albu.Compose([aug_fn, pad, crop_fn], additional_targets={'target': 'image'}, seed=seed)

    def process(a, b):
        r = pipeline(image=a, target=b)
        return r['image'], r['target']

    process.pipeline = pipeline  # so DataLoader workers can reseed it (see train.py worker_init_fn)
    return process


def get_normalize():
    normalize = albu.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    normalize = albu.Compose([normalize], additional_targets={'target': 'image'})

    def process(a, b):
        r = normalize(image=a, target=b)
        return r['image'], r['target']

    return process


def _cutout(num_holes=8, max_h_size=8, max_w_size=8, fill_value=0, p=0.5):
    # Same behavior as the old albu.Cutout: exactly `num_holes` holes of size max_h_size x max_w_size.
    return albu.CoarseDropout(num_holes_range=(num_holes, num_holes),
                              hole_height_range=(max_h_size, max_h_size),
                              hole_width_range=(max_w_size, max_w_size),
                              fill=fill_value, p=p)


def _jpeg(quality_lower=99, quality_upper=100, p=0.5, **kwargs):
    # albumentations 2.x silently ignores quality_lower/quality_upper (falls back to 99-100).
    return albu.ImageCompression(quality_range=(quality_lower, quality_upper), p=p, **kwargs)


def _resolve_aug_fn(name):
    d = {
        'cutout': _cutout,  # albu.Cutout was removed in albumentations 2.x
        'rgb_shift': albu.RGBShift,
        'hsv_shift': albu.HueSaturationValue,
        'motion_blur': albu.MotionBlur,
        'median_blur': albu.MedianBlur,
        'snow': albu.RandomSnow,
        'shadow': albu.RandomShadow,
        'fog': albu.RandomFog,
        'brightness_contrast': albu.RandomBrightnessContrast,
        'gamma': albu.RandomGamma,
        'sun_flare': albu.RandomSunFlare,
        'sharpen': albu.Sharpen,
        'jpeg': _jpeg,  # quality_lower/upper -> quality_range in albumentations 2.x
        'gray': albu.ToGray,
        'pixelize': albu.Downscale,
        # ToDo: partial gray
    }
    return d[name]


def get_corrupt_function(config: List[dict]):
    if not config:  # empty / null -> no extra corruption of the blurred input
        return None
    augs = []
    for aug_params in config:
        name = aug_params.pop('name')
        cls = _resolve_aug_fn(name)
        prob = aug_params.pop('prob') if 'prob' in aug_params else .5
        augs.append(cls(p=prob, **aug_params))

    augs = albu.OneOf(augs)

    def process(x):
        return augs(image=x)['image']

    return process
