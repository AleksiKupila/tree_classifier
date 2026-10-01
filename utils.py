from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from tempfile import TemporaryDirectory
import torch.nn as nn
import numpy as np
import math
from torch.amp import autocast
from pathlib import Path
import kagglehub 
import os, glob, zipfile
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import random

def download_tree_dataset(OUTPUT_DIR): 
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Downlading data...") 
    path = kagglehub.dataset_download("erickendric/tree-dataset-of-urban-street-classification-tree", output_dir=OUTPUT_DIR)
    print(f"Path: {path}")

def preprocess_images(src_dir, dst_dir, short_side=512):
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    exts = {".jpg", ".jpeg", ".png"}
    n_ok = n_fail = 0

    for src in src_dir.rglob("*"):
        if not src.is_file() or src.suffix.lower() not in exts:
            continue
        dst = dst_dir / src.relative_to(src_dir).with_suffix(".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)

        try:
            with Image.open(src) as img:
                img = ImageOps.exif_transpose(img)   
                img = img.convert("RGB")

                if img.width > img.height:          
                    img = img.transpose(Image.Transpose.ROTATE_270)

                scale = short_side / min(img.size)
                if scale < 1:
                    new_size = (round(img.width * scale), round(img.height * scale))
                    img = img.resize(new_size, Image.Resampling.LANCZOS)

                img.save(dst, quality=92)
            n_ok += 1
        except Exception as e:
            print(f"Failed: {src}: {e}")
            n_fail += 1

    print(f"Done: {n_ok} ok, {n_fail} failed -> {dst_dir}")

def imshow(inp, title=None):
    """Display image for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    plt.pause(0.001)  # pause a bit so that plots are updated

def show_images(train_ds, resnet=False):

    train_loader = DataLoader(train_ds, batch_size=6, shuffle=True)

    # Get one batch of images and labels
    images, labels = next(iter(train_loader))

    # Plot the images
    plt.figure(figsize=(12, 6))
    for i in range(len(images)):
        plt.subplot(2, 3, i+1)  # Arrange in a 2x3 grid

        img = images[i]
        img = img.numpy().transpose((1, 2, 0))
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        plt.imshow(img)
        plt.title(f"Label: {train_ds.classes[labels[i].item()]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def visualize_model(model, device, test_loader, class_names, num_images=12, ncols=4,
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    was_training = model.training
    model.eval()

    nrows = math.ceil(num_images / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3.4))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")

    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)

    shown = 0
    try:
        with torch.no_grad():
            for inputs, labels in test_loader:
                preds = model(inputs.to(device)).argmax(dim=1).cpu()

                for img, label, pred in zip(inputs, labels, preds):
                    img = (img * std + mean).clamp(0, 1)          # undo Normalize
                    ax = axes[shown]
                    ax.imshow(img.permute(1, 2, 0).numpy())

                    correct = pred.item() == label.item()
                    ax.set_title(
                        f"pred: {class_names[pred]}\ntrue: {class_names[label]}",
                        color="green" if correct else "red",
                        fontsize=9,
                    )

                    shown += 1
                    if shown == num_images:
                        fig.tight_layout()
                        plt.show()
                        return
        fig.tight_layout()
        plt.show()
    finally:
        model.train(mode=was_training)

def load_data(train_dir, val_dir, test_dir, resnet=False, IMG_SIZE = 224):

    if resnet:
        mean = [0.485, 0.456, 0.406] 
        std = [0.229, 0.224, 0.225]
    
    # Define transformations for training data (with augmentations)
    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE),           # Resize images
        transforms.RandomHorizontalFlip(p=0.5),            # Randomly flip images horizontally (50% chance)
        #transforms.RandomRotation(degrees=10),             # Randomly rotate images within ±10 degrees
        transforms.ToTensor(),                             # Convert image to PyTorch tensor (HWC → CHW, normalized to [0,1])
        transforms.Normalize(mean, std),         # (scales pixel values to roughly [-1, 1])
    ])

    val_tfms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),         
    transforms.ToTensor(),                          
    transforms.Normalize(mean, std),
    ])

    test_tfms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),         
        transforms.ToTensor(),                           
        transforms.Normalize(mean, std),
    ])

    # Load training dataset from directory, applying training transforms
    train_ds = datasets.ImageFolder(root=str(train_dir), transform=train_tfms)

    val_ds = datasets.ImageFolder(root=str(val_dir), transform=val_tfms)
    # Load testing dataset from directory, applying test transforms
    test_ds  = datasets.ImageFolder(root=str(test_dir),  transform=test_tfms)

    print(f"Datasets loaded!")

    return train_ds, val_ds, test_ds

def create_dataloader(ds, batch_size, num_workers):

    loader = DataLoader(ds, batch_size=batch_size, 
                        shuffle=True,
                        num_workers=num_workers, 
                        pin_memory=True,
                        persistent_workers=True,
                        prefetch_factor=4,
                        )
    return loader

def run_epoch(model, loader, device, optimizer, criterion, train=True):

    # Enable or disable autograd depending on if training or evaluating
    if train:
        model.train()
        torch.set_grad_enabled(True)
    else:
        model.eval()
        torch.set_grad_enabled(False)

    total_loss = 0.0
    total = 0
    correct_predictions = 0

    for images, labels in loader:
        # Move to GPU
        images = images.to(device)
        labels = labels.to(device)

        if train:
            optimizer.zero_grad() # Zero the gradients
            with autocast(device.type):
                outputs = model(images) # Forward pass
                logits = model(images)
                loss = criterion(outputs, labels) # Calculate loss
        else:
            outputs = model(images) # Forward pass
            logits = model(images)
            loss = criterion(outputs, labels) # Calculate loss

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        predictions = logits.argmax(dim=1)
        correct_predictions += (predictions == labels).sum().item()
        total += images.size(0)

    avg_loss = total_loss / total
    accuracy = correct_predictions / total

    if train:
        print(f"Train: loss: {avg_loss}, acc: {accuracy}")
    else:
        print(f"Val: loss: {avg_loss}, acc: {accuracy}")

    return avg_loss, accuracy


def train_model(model, criterion, optimizer, scheduler, epochs, train_loader, val_loader, device):

        # Create a temporary directory to save training checkpoints
    with TemporaryDirectory() as tempdir:
        best_model_params_path = os.path.join(tempdir, 'best_model_params.pt')

        torch.save(model.state_dict(), best_model_params_path)
        print(f"Starting training, {epochs} epochs")

        train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []
        best_acc = 0.0

        for epoch in range(epochs):
            if epoch%5 == 0:
                print(f"\nTraining, epoch [{epoch}/{epochs}]")
                print(f"------------")

            train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, criterion, train=True)
            val_loss, val_acc = run_epoch(model, val_loader, device, optimizer, criterion, train=False)

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), best_model_params_path)

            if scheduler is not None:
                scheduler.step()

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            train_accuracies.append(train_acc)
            val_accuracies.append(val_acc)

        print("Training complete\n")

        return model, train_losses, train_accuracies, val_losses, val_accuracies


def plot_loss(title, train_loss, val_loss):

    plt.figure(figsize=(16, 5))
    plt.plot(train_loss, color="steelblue", label = "Training Loss", linewidth=2, linestyle="--")
    plt.plot(val_loss, color="orange", label = "Validation Loss", linewidth=2, linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print(f"Best values: Training loss: {train_loss[-1]:.4f}, Validation loss: {val_loss[-1]:.4f}")
    plt.show()

def plot_acc(title, train_acc, val_acc):

    plt.figure(figsize=(16, 5))
    plt.plot(train_acc, color="steelblue", label = "Training Accuracy", linewidth=2, linestyle="--")
    plt.plot(val_acc, color="orange", label = "Validation Accuracy", linewidth=2, linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    print(f"Best values: Training accuracy: {train_acc[-1]:.4f}, Validation accuracy: {val_acc[-1]:.4f}")
    plt.show()

def training_setup(seed=42):
    # Check if GPU is available, otherwise use CPU
    # Set manual seed
    if torch.cuda.is_available():
        device = torch.device('cuda')
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")  
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        torch.cuda.empty_cache()
    else:
        device = torch.device('cpu')
        torch.manual_seed(seed)

    print(f"Using device: {device}")  
    print(f"Using seed: {seed}")
    # use all CPU cores for loading
    num_workers = os.cpu_count()  
    print(f"Using {num_workers} workers")

    return device, num_workers
