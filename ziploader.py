#!/usr/bin/env python3


from PIL import Image
from io import BytesIO
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor
from zipfile import ZipFile

class ZipNacala(Dataset):
    def include_image(self, name, folder):
        path = Path(name)
        return (
            path.parent.name == "images"
            and path.suffix == ".tif"
            and path.parent.parent.name == folder
        )

    def read_img_zip(self, z, path):
        buffer = z.read(str(path))
        img = Image.open(BytesIO(buffer))
        return pil_to_tensor(img)

    def __init__(self, root_path=Path("./train.zip"), folder="train"):
        stem = Path(root_path.stem) / folder

        with open(root_path, "rb") as f:
            z = ZipFile(f, "r")
            image_names = [
                Path(name).name
                for name in z.namelist()
                if self.include_image(name, folder)
            ]
            images = torch.zeros((len(image_names), 3, 512, 512), dtype=torch.uint8)
            labels = torch.zeros((len(image_names), 512, 512), dtype=torch.uint8)
            for i, name in enumerate(image_names):
                images[i] = self.read_img_zip(z, stem / "images" / name)
                labels[i] = self.read_img_zip(z, stem / "p_labels" / name)
            self.images = images
            self.labels = labels

    def __getitem__(self, i):
        return (self.images[i], self.labels[i])

    def __len__(self):
        return len(self.images)


ZipNacala()
