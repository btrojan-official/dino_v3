"""
DINOv3 linear evaluation example on STL-10

This script:
 - Downloads STL-10 (via torchvision)
 - Loads a pretrained DINOv3 backbone from Hugging Face using `transformers.AutoModel`
 - Extracts frozen image features (pooled_output)
 - Trains a linear classifier on top of frozen features (linear evaluation)

How to run (example):
    pip install torch torchvision transformers timm accelerate
    python dinov3_train_stl10.py --batch-size 64 --epochs 20 --device cuda

Notes:
 - This performs linear evaluation (common practice for SSL models). Full DINOv3 self-supervised training is large-scale and the official repo contains distributed training scripts. See the repository: https://github.com/facebookresearch/dinov3
 - Replace the pretrained_model variable with another DINOv3 HF name if you want a different backbone.

"""

import argparse
import os
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.transforms import v2 as T
from transformers import AutoImageProcessor, AutoModel
import numpy as np


class FeaturesDataset(Dataset):
    """Dataset that extracts features on the fly and returns (feature, label)"""
    def __init__(self, ds, processor, model, device, resize=224):
        self.ds = ds
        self.processor = processor
        self.model = model
        self.device = device
        self.transform = T.Compose([
            T.ToImage(),
            T.Resize((resize, resize), antialias=True),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]
        img = self.transform(img)
        # model expects batch; move to device and run
        with torch.inference_mode():
            inputs = img.unsqueeze(0).to(self.device)
            outputs = self.model(pixel_values=inputs)
            # pooled_output (batch, dim)
            feat = outputs.pooler_output.squeeze(0).cpu()
        return feat, label


def extract_features(loader, processor, model, device):
    model.eval()
    feats = []
    labels = []
    for imgs, labs in tqdm(loader, desc="Extracting features", leave=False):
        # imgs is a batch of PIL images since we use vanilla torchvision dataloaders,
        # but here we assume loader returns already-transformed images; to simplify
        # we will process per-sample in the FeaturesDataset instead.
        pass


def train_linear(args):
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Choose pretrained model name (Hugging Face). Change as needed.
    pretrained_model = "facebook/dinov2-small"

    print('Loading processor and model:', pretrained_model)
    processor = AutoImageProcessor.from_pretrained(pretrained_model)
    # load model. We will use AutoModel which returns pooler_output as described
    model = AutoModel.from_pretrained(pretrained_model).to(device)
    model.eval()

    # Datasets: STL-10 (unsupervised set is available, but here we use labeled train/val)
    root = args.data_dir
    train_ds = datasets.STL10(root, split='train', download=True)
    test_ds = datasets.STL10(root, split='test', download=True)

    # Dataloaders that yield indices; we'll use a feature-extraction dataset wrapper
    # to run the backbone per-sample and get features on the fly. This is slower but
    # keeps memory usage small for demonstration.
    train_feat_ds = FeaturesDataset(train_ds, processor, model, device, resize=args.img_size)
    test_feat_ds = FeaturesDataset(test_ds, processor, model, device, resize=args.img_size)

    train_loader = DataLoader(train_feat_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_feat_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Determine feature dimension by running single sample
    sample_feat, _ = train_feat_ds[0]
    feat_dim = sample_feat.shape[0]
    num_classes = 10

    # Linear classifier
    linear = nn.Linear(feat_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(linear.parameters(), lr=0.1, momentum=0.9, weight_decay=0)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    for epoch in range(args.epochs):
        linear.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for feats, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            feats = feats.to(device)
            labels = labels.to(device)
            preds = linear(feats)
            loss = criterion(preds, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * feats.size(0)
            _, predicted = preds.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        scheduler.step()
        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # Eval
        linear.eval()
        correct = 0
        total = 0
        test_loss = 0.0
        with torch.inference_mode():
            for feats, labels in test_loader:
                feats = feats.to(device)
                labels = labels.to(device)
                preds = linear(feats)
                loss = criterion(preds, labels)
                test_loss += loss.item() * feats.size(0)
                _, predicted = preds.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        test_loss = test_loss / total
        test_acc = 100.0 * correct / total

        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | test_loss={test_loss:.4f} test_acc={test_acc:.2f}%")

    # Save linear head
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(linear.state_dict(), os.path.join(args.output_dir, 'linear_head.pth'))
    print('Saved linear head to', args.output_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='./data', type=str)
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--epochs', default=20, type=int)
    parser.add_argument('--img-size', default=224, type=int)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--output-dir', default='./output', type=str)
    args = parser.parse_args()
    train_linear(args)
