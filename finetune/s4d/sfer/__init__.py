#s4d/sfer/__init__.py
from .dataset import *
import torchvision

from torchvision.transforms import InterpolationMode
from .rand_auto_aug import RandAugment
# data_augment = torchvision.transforms.Compose([
#     torchvision.transforms.ToPILImage(),
#     torchvision.transforms.RandomHorizontalFlip(p=0.5),
#     torchvision.transforms.RandomApply([torchvision.transforms.ColorJitter(brightness=0.25, contrast=0.25,
#                                                                            saturation=0.25, hue=0.25),
#                                         # 仿射变换对训练准确率有显著影响，但是不能太剧烈，以下设置效果就挺好
#                                         torchvision.transforms.RandomAffine(degrees=15, translate=(.1, .1),
#                                                                             scale=(1.0, 1.25),
#                                                                             interpolation=InterpolationMode.BICUBIC)],
#                                                                             p=0.5),

#     torchvision.transforms.Resize((160,160)),  # original size: 224*224
#     torchvision.transforms.ToTensor(),
#         torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                                          std=[0.229, 0.224, 0.225]),
#     torchvision.transforms.RandomErasing(
#         scale=(0.02, 0.25)),  # beneficial to final accuracy
# ])
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]

data_augment = torchvision.transforms.Compose([
    torchvision.transforms.ToPILImage(),
    torchvision.transforms.Resize((224, 224)),
    torchvision.transforms.RandomHorizontalFlip(p=0.5),
    RandAugment(magnitude=9, magnitude_std=0.5, increasing_severity=True),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.RandomErasing(p=0.25),
    torchvision.transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
])
data_transforms_val = torchvision.transforms.Compose([
    torchvision.transforms.ToPILImage(),
    torchvision.transforms.Resize((224, 224)),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
])


def build_dataset(is_train=True, test_mode=False, args=None):
    data_type = args.sfer_data_set
    print(f"using {data_type} dataset")

    # Parquet paths (use absolute paths to avoid cwd issues)
    TRAIN_PARQUET = "/projects/dyeo022/S4D/finetune/data/AffectNetdataset/train-00000-of-00001-7cbcbf03ccc4c14c.parquet"
    VAL_PARQUET   = "/projects/dyeo022/S4D/finetune/data/AffectNetdataset/val-00000-of-00001-15bd8d507ff5dd11.parquet"

    parquet_path = TRAIN_PARQUET if is_train else VAL_PARQUET
    transform = data_augment if is_train else data_transforms_val

    if data_type == "affectnet-8":
        # Only do this if your parquet labels are truly 0..7 (8 classes).
        return AffectDataset(
            parquet_path=parquet_path,
            transform=transform,
            is_train=is_train,
            image_col="image",
            label_col="label",
        ), 8

    elif data_type == "affectnet-7":
        # Only do this if your parquet labels are truly 0..6 (7 classes),
        # OR you have already pre-filtered/remapped to 7 classes.
        return AffectDataset(
            parquet_path=parquet_path,
            transform=transform,
            is_train=is_train,
            image_col="image",
            label_col="label",
        ), 7

    else:
        raise ValueError(f"Not supported sfer_data_set: {data_type}")
