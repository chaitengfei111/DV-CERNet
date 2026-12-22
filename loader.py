from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np
import random
import os
from pathlib import Path
from PIL import Image
from torch.nn import functional as F
from PIL import ImageEnhance


# ===== normalize over the dataset 
def dataset_normalized(imgs):
    imgs_normalized = np.empty(imgs.shape)
    imgs_std = np.std(imgs)
    imgs_mean = np.mean(imgs)
    imgs_normalized = (imgs-imgs_mean)/imgs_std
    for i in range(imgs.shape[0]):
        imgs_normalized[i] = ((imgs_normalized[i] - np.min(imgs_normalized[i])) / (np.max(imgs_normalized[i])-np.min(imgs_normalized[i])))*255
    return imgs_normalized


## Temporary
class isic_loader(Dataset):
    """ dataset class for Brats datasets
    """
    def __init__(self, path_Data, train = True, Test = False):
        super(isic_loader, self)
        self.train = train
        if train:
          self.data   = np.load(path_Data+'data_train.npy')
          self.mask   = np.load(path_Data+'mask_train.npy')
        else:
          if Test:
            self.data   = np.load(path_Data+'data_test.npy')
            self.mask   = np.load(path_Data+'mask_test.npy')
          else:
            self.data   = np.load(path_Data+'data_val.npy')
            self.mask   = np.load(path_Data+'mask_val.npy')          
        
        self.data   = dataset_normalized(self.data)
        self.mask   = np.expand_dims(self.mask, axis=3)
        self.mask   = self.mask/255.

    def __getitem__(self, indx):
        img = self.data[indx]
        seg = self.mask[indx]
        if self.train:
            if random.random() > 0.5:
                img, seg = self.random_rot_flip(img, seg)
            if random.random() > 0.5:
                img, seg = self.random_rotate(img, seg)
        
        seg = torch.tensor(seg.copy())
        img = torch.tensor(img.copy())
        img = img.permute( 2, 0, 1)
        seg = seg.permute( 2, 0, 1)

        return img, seg
    
    def random_rot_flip(self,image, label):
        k = np.random.randint(0, 4)
        image = np.rot90(image, k)
        label = np.rot90(label, k)
        axis = np.random.randint(0, 2)
        image = np.flip(image, axis=axis).copy()
        label = np.flip(label, axis=axis).copy()
        return image, label
    
    def random_rotate(self,image, label):
        from scipy import ndimage
        angle = np.random.randint(20, 80)
        image = ndimage.rotate(image, angle, order=0, reshape=False)
        label = ndimage.rotate(label, angle, order=0, reshape=False)
        return image, label


               
    def __len__(self):
        return len(self.data)


class ISIC2017Loader(Dataset):
    SPLITS = {
        "train": ("Train/images", "Train/masks"),
        "val": ("Val/images", "Val/masks"),
        "test": ("Test/images", "Test/masks"),
    }

    def __init__(self, root, split="train", image_size=256, augment=False,
                 dual_view=False, view_alpha=(0.2, 0.6), clahe_clip=2.0):
        if split not in self.SPLITS:
            raise ValueError(f"Unknown ISIC2017 split: {split}")
        self.root = Path(root)
        image_dir, mask_dir = (self.root / part for part in self.SPLITS[split])
        self.image_size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
        self.augment = augment
        self.dual_view = dual_view
        self.view_alpha = tuple(view_alpha)
        self.clahe_clip = clahe_clip
        if dual_view and split != "train":
            raise ValueError("Dual views are training-only; evaluation uses original images")
        if len(self.view_alpha) != 2 or not 0 <= self.view_alpha[0] <= self.view_alpha[1] <= 1:
            raise ValueError("view_alpha must satisfy 0 <= low <= high <= 1")
        if clahe_clip <= 0:
            raise ValueError("clahe_clip must be positive")
        if dual_view:
            import cv2  # Fail early if the optional training dependency is missing.
        images = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".npy"}
        ) if image_dir.is_dir() else []
        self.pairs = [(path, mask_dir / f"{path.stem}_segmentation.npy") for path in images]
        missing = [str(mask) for _, mask in self.pairs if not mask.exists()]
        if not self.pairs or missing:
            raise FileNotFoundError(f"Invalid ISIC2017 {split} data: {len(images)} images, {len(missing)} masks missing")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        from PIL import Image
        image_path, mask_path = self.pairs[index]
        height, width = self.image_size
        if image_path.suffix.lower() == ".npy":
            image_array = np.load(image_path, allow_pickle=False)
            if image_array.ndim == 2:
                image_array = image_array[..., None]
            if image_array.ndim != 3:
                raise ValueError(f"Expected an HWC or CHW image array: {image_path}, shape={image_array.shape}")
            if image_array.shape[0] in (1, 3, 4) and image_array.shape[-1] not in (1, 3, 4):
                image_array = np.moveaxis(image_array, 0, -1)
            if image_array.shape[-1] == 1:
                image_array = np.repeat(image_array, 3, axis=-1)
            elif image_array.shape[-1] == 4:
                image_array = image_array[..., :3]
            if not np.isfinite(image_array).all() or image_array.min() < 0:
                raise ValueError(f"Invalid image values in {image_path}")
            if image_array.max() <= 1.0:
                image_array = image_array * 255.0
            image_array = np.clip(image_array, 0, 255).astype(np.uint8)
            image = Image.fromarray(image_array, mode="RGB")
        else:
            with Image.open(image_path) as source_image:
                image = source_image.convert("RGB")
        image = image.resize((width, height), Image.Resampling.BILINEAR)

        mask_array = np.load(mask_path, allow_pickle=False)
        if mask_array.ndim == 3 and mask_array.shape[-1] == 1:
            mask_array = mask_array[..., 0]
        elif mask_array.ndim == 3 and mask_array.shape[0] == 1:
            mask_array = mask_array[0]
        if mask_array.ndim != 2 or not np.isfinite(mask_array).all():
            raise ValueError(f"Expected a finite 2D NPY mask: {mask_path}, shape={mask_array.shape}")
        mask_threshold = 0.5 if mask_array.max() <= 1.0 else 127.5
        mask_array = (mask_array >= mask_threshold).astype(np.uint8) * 255
        mask = Image.fromarray(mask_array, mode="L").resize((width, height), Image.Resampling.NEAREST)

        image = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 255.0
        mask = (torch.from_numpy(np.array(mask, dtype=np.uint8)).unsqueeze(0) >= 128).float()
        if self.augment:
            if random.random() < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            if random.random() < 0.5:
                image, mask = image.flip(-2), mask.flip(-2)
            rotations = random.randrange(4) if height == width else random.choice((0, 2))
            if rotations:
                image = torch.rot90(image, rotations, (-2, -1))
                mask = torch.rot90(mask, rotations, (-2, -1))
            if random.random() < 0.5:
                array = (image.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                pil_image = Image.fromarray(array)
                pil_image = ImageEnhance.Brightness(pil_image).enhance(random.uniform(0.85, 1.15))
                pil_image = ImageEnhance.Contrast(pil_image).enhance(random.uniform(0.85, 1.15))
                pil_image = ImageEnhance.Color(pil_image).enhance(random.uniform(0.9, 1.1))
                image = torch.from_numpy(np.array(pil_image, dtype=np.float32)).permute(2, 0, 1) / 255.0
        if self.dual_view:
            enhanced = self.make_enhanced_view(image)
            return image.contiguous(), enhanced.contiguous(), mask.contiguous()
        return image.contiguous(), mask.contiguous()

    def make_enhanced_view(self, image):
        """Mask-independent luminance CLAHE; geometry and chroma are preserved."""
        import cv2
        rgb = (image.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        rgb_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        enhanced = torch.from_numpy(rgb_enhanced.astype(np.float32)).permute(2, 0, 1) / 255.0
        alpha = random.uniform(*self.view_alpha)
        return image.lerp(enhanced, alpha).clamp(0, 1)
    
