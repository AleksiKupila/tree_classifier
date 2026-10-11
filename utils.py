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
    '''
    Download the tree dataset
    '''
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Downlading data...") 
    path = kagglehub.dataset_download("erickendric/tree-dataset-of-urban-street-classification-tree", output_dir=OUTPUT_DIR)
    print(f"Path: {path}")

def preprocess_images(src_dir, dst_dir, short_side=512):
    '''
    Rotate and downscale the images
    '''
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
                img = ImageOps.exif_transpose(img)  # If image has exif orientation metadata other than 1, transpose  
                img = img.convert("RGB")    # Convert to RGB

                if img.width > img.height:    # If image is sideways, turn it upright      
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


def load_data(train_dir, val_dir, test_dir, resnet=False, IMG_SIZE_Y = 224, IMG_SIZE_X = 224):
    '''
    Define transformers, load datasets
    '''
    mean = [0.485, 0.456, 0.406] 
    std = [0.229, 0.224, 0.225]
    
    # Define transformations for training data (with augmentations)
    train_tfms = transforms.Compose([
        #transforms.RandomResizedCrop(IMG_SIZE_X, scale=(0.5, 1)),
        transforms.RandomResizedCrop((IMG_SIZE_X, IMG_SIZE_Y), scale=(0.5, 1.0)),             # Resize images
        transforms.RandomHorizontalFlip(p=0.5),            # Randomly flip images horizontally (50% chance)
        #transforms.RandomRotation(degrees=10),             # Randomly rotate images within ±10 degrees
        transforms.ToTensor(),                             # Convert image to PyTorch tensor (HWC → CHW, normalized to [0,1])
        transforms.Normalize(mean, std),         # (scales pixel values to roughly [-1, 1])
    ])

    val_tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE_X + 32, IMG_SIZE_Y + 32)),
    #transforms.CenterCrop(IMG_SIZE_X),
    transforms.CenterCrop((IMG_SIZE_X, IMG_SIZE_Y)),         
    transforms.ToTensor(),                          
    transforms.Normalize(mean, std),
    ])

    test_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE_X + 32, IMG_SIZE_Y + 32)),
        #transforms.CenterCrop(IMG_SIZE_X),
        transforms.CenterCrop((IMG_SIZE_X, IMG_SIZE_Y)),        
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

def create_dataloader(ds, batch_size, num_workers, train=True):
    '''
    Create and return a dataloader
    '''
    loader = DataLoader(ds, batch_size=batch_size, 
                        shuffle=train,
                        num_workers=num_workers, 
                        pin_memory=True,
                        persistent_workers=True,
                        prefetch_factor=4,
                        )
    return loader

def run_epoch(model, loader, device, optimizer, criterion, train=True):
    '''
    Run a single epoch
    '''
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

        total_loss += loss.item()   # Sum image loss to total loss
        predictions = logits.argmax(dim=1)  # Make predictions
        correct_predictions += (predictions == labels).sum().item()
        total += images.size(0)

    avg_loss = total_loss / total
    accuracy = correct_predictions / total

    return avg_loss, accuracy


def train_model(model, criterion, optimizer, scheduler, epochs, train_loader, val_loader, device, best_params_path):
    '''
    Main model training loop
    '''
        # Create a temporary directory to save training checkpoints
    with TemporaryDirectory() as tempdir:
        best_model_params_path = best_params_path

        torch.save(model.state_dict(), best_model_params_path)
        print(f"Starting training, {epochs} epochs")

        train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []
        best_acc = 0.0

        for epoch in range(epochs):
            if epoch%5 == 0 or epoch == epochs:
                print(f"\nTraining, epoch [{epoch}/{epochs}]")
                print(f"------------")
            # Complete training and validation phases
            train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, criterion, train=True)
            val_loss, val_acc = run_epoch(model, val_loader, device, optimizer, criterion, train=False)
            
            if epoch%5 == 0 or epoch == epochs:
                print(f"Train: loss: {train_loss}, acc: {train_acc}")
                print(f"Val: loss: {val_loss}, acc: {val_acc}")

            if scheduler is not None:
                scheduler.step()

            # If model is the best one yet, create a checkpoint of it
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), best_model_params_path)

            # Add metrics to lists for plotting later
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            train_accuracies.append(train_acc)
            val_accuracies.append(val_acc)

        print("Training complete\n")
        # Save the best model
        if best_acc is not None:
            model.load_state_dict(torch.load(best_model_params_path, weights_only=True))
            torch.save(model.state_dict(), best_model_params_path)
            print(f"Succesfully saved model!")
        
    return model, train_losses, train_accuracies, val_losses, val_accuracies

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
