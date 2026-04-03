# -*- coding: utf-8 -*-
"""Unified dataset loader for 11 image classification datasets."""

import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
from torchvision import datasets
from torchvision.datasets import DTD, ImageFolder
from tqdm import tqdm
from classes import IMAGENET2012_CLASSES

class AircraftDataset(Dataset):
    """FGVC-Aircraft 自定义数据集"""
    def __init__(self, lines, data_dir, class_to_idx, transform=None):
        self.samples = []
        for line in lines:
            parts = line.strip().split(' ', 1)
            image_name = parts[0]
            label = parts[1]
            image_path = os.path.join(data_dir, image_name + '.jpg')
            self.samples.append((image_path, class_to_idx[label]))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, label = self.samples[idx]
        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

class UCF101Dataset(Dataset):
    """UCF101 视频帧数据集"""
    def __init__(self, root_dir, annotation_path, annotation_file="trainlist01.txt",
                 frame_count=16, transform=None):
        self.transform = transform
        self.samples = []
        annotation_file_path = os.path.join(annotation_path, annotation_file)
        annotation_data = self._parse_annotation(annotation_file_path)

        for video_name, label in tqdm(annotation_data, desc="Loading UCF101"):
            video_path = os.path.join(root_dir, video_name)
            if not os.path.exists(video_path):
                continue
            frames = self._load_video_frames(video_path, frame_count)
            for frame in frames:
                self.samples.append((frame, label))

    @staticmethod
    def _parse_annotation(annotation_file):
        data = []
        with open(annotation_file, 'r') as f:
            for line in f:
                video_path, label = line.strip().split()
                data.append((video_path, int(label) - 1))
        return data

    @staticmethod
    def _load_video_frames(video_path, frame_count=5):
        import cv2
        cap = cv2.VideoCapture(video_path)
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(total_frames // frame_count, 1)
        for i in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)
            if len(frames) >= frame_count:
                break
        cap.release()
        return frames

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import cv2
        image, label = self.samples[idx]
        if self.transform:
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            image = self.transform(image)
        return image, label

DATASET_CONFIGS = {
    "aircraft": {
        "name": "FGVC-Aircraft",
        "num_classes": 70,
        "num_samples_per_class": 16,
    },
    "caltech101": {
        "name": "Caltech101",
        "num_classes": 102,  # 101 + background
        "num_samples_per_class": 16,
    },
    "dtd": {
        "name": "DTD",
        "num_classes": 47,
        "num_samples_per_class": 16,
    },
    "eurosat": {
        "name": "EuroSAT",
        "num_classes": 10,
        "num_samples_per_class": 16,
    },
    "flowers102": {
        "name": "Flowers102",
        "num_classes": 102,
        "num_samples_per_class": 16,
    },
    "food101": {
        "name": "Food101",
        "num_classes": 101,
        "num_samples_per_class": 1,
    },
    "imagenet1k": {
        "name": "ImageNet-1K",
        "num_classes": 1000,
        "num_samples_per_class": 16,
    },
    "oxfordpets": {
        "name": "OxfordPets",
        "num_classes": 37,
        "num_samples_per_class": 16,
    },
    "stanfordcars": {
        "name": "StanfordCars",
        "num_classes": 196,
        "num_samples_per_class": 16,
    },
    "sun397": {
        "name": "SUN397",
        "num_classes": 397,
        "num_samples_per_class": 16,
    },
    "ucf101": {
        "name": "UCF101",
        "num_classes": 101,
        "num_samples_per_class": 16,
    },
}

class DatasetLoader:
    """
    统一数据集加载器
    
    用法:
        loader = DatasetLoader("caltech101")
        dataset, targets, labels, num_classes = loader.load()
    
    支持的数据集:
        aircraft, caltech101, dtd, eurosat, flowers102, food101,
        imagenet1k, oxfordpets, stanfordcars, sun397, ucf101
    """

    # 数据集根目录映射
    DATA_ROOTS = {
        "aircraft": "/opt/dataset/FGCVAircraft/fgvc-aircraft-2013b/data",
        "caltech101": "/opt/dataset/caltech101",
        "dtd": "/opt/dataset/dtd",
        "eurosat": "/opt/dataset/eurosat/2750",
        "flowers102": "/opt/dataset/Flowers102",
        "food101": "/opt/dataset/Food101",
        "imagenet1k": "/opt/dataset/IN1K",
        "oxfordpets": "/opt/dataset/OxfordPets",
        "stanfordcars": "/opt/dataset/StanfordCars/car_data",
        "sun397": "/opt/dataset/SUN397",
        "ucf101": "/opt/dataset/UCF101",
    }

    def __init__(self, dataset_name, data_root=None):
        """
        Args:
            dataset_name: 数据集名称 (如 'caltech101', 'eurosat' 等)
            data_root: 可选，自定义数据集根目录
        """
        self.dataset_name = dataset_name.lower()
        if self.dataset_name not in DATASET_CONFIGS:
            raise ValueError(
                f"不支持的数据集: {dataset_name}\n"
                f"支持的数据集: {list(DATASET_CONFIGS.keys())}"
            )
        self.config = DATASET_CONFIGS[self.dataset_name]
        self.data_root = data_root or self.DATA_ROOTS[self.dataset_name]

    def load(self):
        """
        加载数据集
        
        Returns:
            dataset: 完整数据集 (或 train/test 元组)
            targets: numpy array 标签
            labels: 类别名称列表
            num_classes: 类别数量
        """
        loader_fn = getattr(self, f"_load_{self.dataset_name}")
        return loader_fn()

    def _load_aircraft(self):
        data_dir = os.path.join(self.data_root, "images")
        label_file = os.path.join(self.data_root, "images_family_trainval.txt")
        with open(label_file, 'r') as f:
            lines = f.readlines()
        class_names = sorted(set([line.strip().split(' ', 1)[1] for line in lines]))
        class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        dataset = AircraftDataset(lines, data_dir, class_to_idx, transform=None)
        targets = np.array([label for _, label in dataset.samples])
        labels = list(class_to_idx.keys())
        num_classes = len(labels)
        print(f"FGVC-Aircraft 数据集共有 {num_classes} 个类别")
        return dataset, targets, labels, num_classes

    def _load_caltech101(self):
        caltech101 = datasets.Caltech101(
            root=self.data_root, download=False,
            transform=None, target_transform=None
        )
        targets = np.array([label for _, label in caltech101])
        num_classes = len(caltech101.categories) + 1
        labels = list(caltech101.categories)
        print(f"Caltech101 数据集共有 {num_classes} 个类别")
        return caltech101, targets, labels, num_classes

    def _load_dtd(self):
        train = DTD(root=self.data_root, split='train', download=False)
        val = DTD(root=self.data_root, split='val', download=False)
        test = DTD(root=self.data_root, split='test', download=False)
        dataset = ConcatDataset([train, val, test])
        num_classes = len(train.classes)
        labels = train.classes
        # 提取合并后的 targets
        targets = np.array(
            [s[1] for s in train] + [s[1] for s in val] + [s[1] for s in test]
        )
        print(f"DTD 数据集共有 {num_classes} 个类别")
        return dataset, targets, labels, num_classes

    def _load_eurosat(self):
        dataset = datasets.ImageFolder(root=self.data_root, transform=None)
        targets = np.array([s[1] for s in dataset.samples])
        labels = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
                  "Industrial", "Pasture", "PermanentCrop", "Residential",
                  "River", "SeaLake"]
        num_classes = len(labels)
        print(f"EuroSAT 数据集共有 {num_classes} 个类别")
        return dataset, targets, labels, num_classes

    def _load_flowers102(self):
        train_dataset = datasets.Flowers102(
            root=self.data_root, split='train', transform=None, download=False
        )
        test_dataset = datasets.Flowers102(
            root=self.data_root, split='test', transform=None, download=False
        )
        dataset = train_dataset + test_dataset
        train_targets = np.array([train_dataset[i][1] for i in range(len(train_dataset))])
        test_targets = np.array([test_dataset[i][1] for i in range(len(test_dataset))])
        targets = np.concatenate([train_targets, test_targets])
        num_classes = 102
        labels = [f"flower_{i}" for i in range(num_classes)]
        print(f"Flowers102 数据集共有 {num_classes} 个类别")
        return dataset, targets, labels, num_classes

    def _load_food101(self):
        train_dataset = datasets.Food101(
            root=self.data_root, split='train', transform=None, download=False
        )
        test_dataset = datasets.Food101(
            root=self.data_root, split='test', transform=None, download=False
        )
        train_targets = np.array([train_dataset[i][1] for i in range(len(train_dataset))])
        test_targets = np.array([test_dataset[i][1] for i in range(len(test_dataset))])
        num_classes = 101
        labels = train_dataset.classes if hasattr(train_dataset, 'classes') else [f"food_{i}" for i in range(num_classes)]
        print(f"Food101 数据集共有 {num_classes} 个类别")
        # Food101 返回 train/test 分开的形式
        return (train_dataset, test_dataset), (train_targets, test_targets), labels, num_classes

    def _load_imagenet1k(self):
        train_dataset = datasets.ImageFolder(
            root=os.path.join(self.data_root, 'train'), transform=None
        )
        idx_to_class = {v: IMAGENET2012_CLASSES[k] for k, v in train_dataset.class_to_idx.items()}
        labels = list(idx_to_class.values())
        targets = np.array(train_dataset.targets)
        num_classes = 1000
        print(f"ImageNet-1K 数据集共有 {num_classes} 个类别")
        return train_dataset, targets, labels, num_classes

    def _load_oxfordpets(self):
        train_dataset = datasets.OxfordIIITPet(
            root=self.data_root, split='trainval',
            target_types='category', transform=None, download=False
        )
        test_dataset = datasets.OxfordIIITPet(
            root=self.data_root, split='test',
            target_types='category', transform=None, download=False
        )
        dataset = train_dataset + test_dataset
        train_targets = np.array([train_dataset[i][1] for i in range(len(train_dataset))])
        test_targets = np.array([test_dataset[i][1] for i in range(len(test_dataset))])
        targets = np.concatenate([train_targets, test_targets])
        num_classes = len(train_dataset.classes)
        labels = list(train_dataset.classes)
        print(f"OxfordPets 数据集共有 {num_classes} 个类别")
        return dataset, targets, labels, num_classes

    def _load_stanfordcars(self):
        train_dataset = ImageFolder(root=os.path.join(self.data_root, "train"), transform=None)
        test_dataset = ImageFolder(root=os.path.join(self.data_root, "test"), transform=None)
        dataset = ConcatDataset([train_dataset, test_dataset])
        targets = np.concatenate([
            np.array(train_dataset.targets),
            np.array(test_dataset.targets)
        ])
        labels = list(train_dataset.class_to_idx.keys())
        num_classes = len(labels)
        print(f"StanfordCars 数据集共有 {num_classes} 个类别")
        return dataset, targets, labels, num_classes

    def _load_sun397(self):
        dataset = datasets.SUN397(
            root=self.data_root, transform=None, download=False
        )
        targets = np.array([s[1] for s in dataset])
        num_classes = 397
        labels = [c.replace("/", " ").strip() for c in dataset.classes] if hasattr(dataset, 'classes') else [f"scene_{i}" for i in range(num_classes)]
        print(f"SUN397 数据集共有 {num_classes} 个类别")
        return dataset, targets, labels, num_classes

    def _load_ucf101(self):
        # 使用预提取的中间帧图片，直接用 ImageFolder 加载
        midframes_dir = os.path.join(self.data_root, "UCF-101-midframes")
        dataset = ImageFolder(root=midframes_dir, transform=None)
        targets = np.array(dataset.targets)
        num_classes = 101
        labels = [
            "ApplyEyeMakeup", "ApplyLipstick", "Archery", "BabyCrawling", "BalanceBeam",
            "BandMarching", "BaseballPitch", "Basketball", "BasketballDunk", "BenchPress",
            "Biking", "Billiards", "BlowDryHair", "BlowingCandles", "BodyWeightSquats",
            "Bowling", "BoxingPunchingBag", "BoxingSpeedBag", "BreastStroke", "BrushingTeeth",
            "CleanAndJerk", "CliffDiving", "CricketBowling", "CricketShot", "CuttingInKitchen",
            "Diving", "Drumming", "Fencing", "FieldHockeyPenalty", "FloorGymnastics",
            "FrisbeeCatch", "FrontCrawl", "GolfSwing", "Haircut", "HammerThrow",
            "Hammering", "HandstandPushups", "HandstandWalking", "HeadMassage", "HighJump",
            "HorseRace", "HorseRiding", "HulaHoop", "IceDancing", "JavelinThrow",
            "JugglingBalls", "JumpRope", "JumpingJack", "Kayaking", "Knitting",
            "LongJump", "Lunges", "MilitaryParade", "Mixing", "MoppingFloor",
            "Nunchucks", "ParallelBars", "PizzaTossing", "PlayingCello", "PlayingDaf",
            "PlayingDhol", "PlayingFlute", "PlayingGuitar", "PlayingPiano", "PlayingSitar",
            "PlayingTabla", "PlayingViolin", "PoleVault", "PommelHorse", "PullUps",
            "Punch", "PushUps", "Rafting", "RockClimbingIndoor", "RopeClimbing",
            "Rowing", "SalsaSpin", "ShavingBeard", "Shotput", "SkateBoarding",
            "Skiing", "Skijet", "SkyDiving", "SoccerJuggling", "SoccerPenalty",
            "StillRings", "SumoWrestling", "Surfing", "Swing", "TableTennisShot",
            "TaiChi", "TennisSwing", "ThrowDiscus", "TrampolineJumping", "Typing",
            "UnevenBars", "VolleyballSpiking", "WalkingWithDog", "WallPushups", "WritingOnBoard",
            "YoYo"
        ]
        print(f"UCF101 数据集共有 {num_classes} 个类别，共 {len(dataset)} 个样本")
        return dataset, targets, labels, num_classes

    def get_num_classes(self):
        return self.config["num_classes"]

    def get_num_samples_per_class(self):
        return self.config["num_samples_per_class"]

    @staticmethod
    def list_datasets():
        """列出所有支持的数据集"""
        print("支持的数据集:")
        for key, cfg in DATASET_CONFIGS.items():
            print(f"  {key:15s} -> {cfg['name']} ({cfg['num_classes']} classes)")

if __name__ == "__main__":
    DatasetLoader.list_datasets()
