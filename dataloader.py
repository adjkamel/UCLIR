import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path
import os
import pandas as pd
import numpy as np
from sklearn.utils import shuffle


class ContinualDataset(Dataset):
    
    def __init__(self, dataset_name, root="./", train=True,
                 selected_classes=None, img_size=32, grayscale=True,
                 transform=None, seed=42, permute=False, task_num=0):
        super().__init__()
        self.dataset_name = dataset_name
        self.train = train
        self.img_size = img_size
        self.grayscale = grayscale
        self.permute = permute
        self.seed = seed
        self.selected_classes_arg = selected_classes  # original input

    
        # Handle selected_classes (dict or list)
      
        self.class_to_id = None       # dict case
        self.selected_class_list = None  # list case (MNIST style)

        if isinstance(selected_classes, dict):
            self.class_to_id = {str(k): int(v) for k, v in selected_classes.items()}
        elif isinstance(selected_classes, list):
            self.selected_class_list = [str(c) for c in selected_classes]

       
        # case of permutation (Permuted MNIST style)
       
        if self.permute:
            idx = list(range(img_size * img_size))
            self.permute_idx = shuffle(idx, random_state=seed * 100 + task_num)
        else:
            self.permute_idx = None


        # Imaage transforms

        if transform is None:
            mean = (0.1307,)
            std = (0.3081,)
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.Grayscale(num_output_channels=1) if grayscale else transforms.Lambda(lambda x: x),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transform


        # Load images

        self.image_paths, self.labels = [], []
        self.root_dir = Path(root) / dataset_name / ("train" if train else "test")
        print('------------------------------------',f"Loading dataset from: {self.root_dir}")
        ''''
        if dataset_name.lower() == "mnistf":
            self._load_from_csv()
        else:
            self._load_from_folders()
        '''
        self._load_from_folders()

        # Filter classes depending on dict or list

        self._filter_classes()

        print(f"[{dataset_name.upper()} - {'Train' if train else 'Test'}] "
              f"Loaded {len(self.image_paths)} images. Permutation: {self.permute}")


    # Load from folders (class folders)

    def _load_from_folders(self):
        for class_folder in sorted(os.listdir(self.root_dir)):
            class_path = self.root_dir / class_folder
            if not class_path.is_dir():
                continue

            for ext in ["*.png", "*.jpg", "*.jpeg","*.JPEG"]:
                for img_path in class_path.glob(ext):
                    self.image_paths.append(img_path)
                    self.labels.append(str(class_folder))



    def _filter_classes(self):
        # Case 1: dict mapping {"cat":3, "dog":5}
        if self.class_to_id is not None:
            valid = set(self.class_to_id.keys())
            indices = [i for i, lbl in enumerate(self.labels)
                       if str(lbl) in valid]

            self.image_paths = [self.image_paths[i] for i in indices]
            self.labels = [str(self.labels[i]) for i in indices]
            return

        # Case 2: list [0,1,2]
        if self.selected_class_list is not None:
            valid = set(self.selected_class_list)
            indices = [i for i, lbl in enumerate(self.labels)
                       if str(lbl) in valid]

            self.image_paths = [self.image_paths[i] for i in indices]
            self.labels = [str(self.labels[i]) for i in indices]
            return

        return




    def __len__(self):
        return len(self.image_paths)


    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        img = Image.open(img_path).convert('L' if self.grayscale else 'RGB')
        img = self.transform(img)

        # Apply permutation (PermutedMNIST)
        if self.permute and self.permute_idx is not None:
            c, h, w = img.shape
            flat = img.view(-1)
            permuted = flat[self.permute_idx]
            img = permuted.view(c, h, w)

        # Convert label to integer
        if self.class_to_id is not None:
            label = self.class_to_id[str(label)]
        else:
            try:
                label = int(label)
            except:
                pass
        #print(label)
        return img, label



# Create loader

def create_continual_loaders(cfg, batch_size=64, shuffle=True,
                             crop_mode="full", permute=False):
    ds = ContinualDataset(
        dataset_name=cfg["name"],
        root=cfg.get("root", "./"),
        train=cfg.get("train", True),
        selected_classes=cfg.get("selected_classes", None),
        img_size=cfg.get("img_size", 32),
        grayscale=cfg.get("grayscale", True),
        permute=cfg.get("permute", False),
        task_num=cfg.get("pidx", 0),
        seed=cfg.get("seed", 42)
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
