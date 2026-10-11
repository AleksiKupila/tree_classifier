import torchmetrics, torch, math, utils
from torchmetrics.classification import MulticlassConfusionMatrix
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader


def imshow(inp, title=None):
    """
    Display image for Tensor.
    """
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
    '''
    Visualize a sample of 6 images from the dataset
    '''

    train_loader = DataLoader(train_ds, batch_size=6, shuffle=True) # loader for the sample

    images, labels = next(iter(train_loader))   # Get one batch of images and labels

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

def test_model(model, device, test_loader, n_classes, class_names):
    '''
    Run tests for the model
    '''

    was_training = model.training
    
    accuracy_metric = torchmetrics.classification.Accuracy(task="multiclass", num_classes = n_classes).to(device)
    precision_micro = torchmetrics.Precision(task="multiclass", average="micro", num_classes=n_classes).to(device)
    precision_macro = torchmetrics.Precision(task="multiclass", average="macro", num_classes=n_classes).to(device)
    f1_metric = torchmetrics.F1Score(task="multiclass", num_classes=n_classes).to(device)
    confusion_matrix = MulticlassConfusionMatrix(n_classes, normalize='true').to(device)

    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            # Move to GPU
            images = images.to(device)
            labels = labels.to(device)
            preds = model(images)

            acc = accuracy_metric(preds, labels)
            pr_micro = precision_micro(preds, labels)
            pr_macro = precision_macro(preds, labels)
            f1 = f1_metric(preds, labels)
            confusion_matrix.update(preds, labels)
            #print(f"Accuracy on batch: {acc}") 

    acc = accuracy_metric.compute()
    pr_micro = precision_micro.compute()
    pr_macro = precision_macro.compute()
    f1 = f1_metric.compute()
    cm = confusion_matrix.compute()

    print(f"Accuracy on all data: {acc}")
    print(f"Micro precision on all data: {pr_micro}")
    print(f"Macro precision on all data on all data: {pr_macro}")
    print(f"F1 score on all data: {f1}")
    plot_cm(confusion_matrix, class_names)

    model.train(mode=was_training)

    return acc

def get_n_best(logits, n):
    softmax = torch.softmax(logits, dim=1).cpu()
    n_best_results = []
    for all_chances in softmax:
        top_n = torch.topk(all_chances, n)

        n_best_results.append(top_n)

    return n_best_results

def visualize_model(model, device, test_ds, class_names, num_images=16, ncols=4, n=3,
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    '''
    Visualize model predicted labels and true labels in a set of images
    '''

    test_loader = utils.create_dataloader(test_ds, batch_size=num_images, num_workers=8)
    images, labels = next(iter(test_loader))   # Get one batch of images and labels

    was_training = model.training
    model.eval()

    nrows = math.ceil(num_images / ncols)*2
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 6, nrows * 3.4))
    axes = np.array(axes).reshape(-1)

    # Turn axis off for image axes only
    for i, ax in enumerate(axes):
        if i%2==0:
            ax.axis("off")

    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)

    try:
        with torch.no_grad():

            logits = model(images.to(device))
            preds = logits.argmax(dim=1).cpu()
            n_best_results = get_n_best(logits, n)

            ax_n = 0

            for image, label, logit, top_pred, n_best in zip(images, labels, logits, preds, n_best_results):

                ax = axes[ax_n]

                img = (image * std + mean).clamp(0, 1)          # undo Normalize
                ax.imshow(img.permute(1, 2, 0).numpy())
  
                correct = top_pred.item() == label.item()

                ax.set_title(
                    f"pred: {class_names[top_pred]} \
                    \ntrue: {class_names[label]}",
                    color="green" if correct else "red",
                    fontsize=9,
                )

                ax_n +=1
                ax = axes[ax_n]

                chances = n_best[0].tolist()
                indices = n_best[1].tolist()
                top_labels = []
                colors = []
                chances_formated = []

                for c, i in zip(chances, indices):
                    top_labels.append(class_names[i])

                    if i == label.item():
                        colors.append("green")
                    else:
                        colors.append("black")
                    chances_formated.append(f"{c:.2f}")


                container = ax.barh(top_labels, chances, align="center", color=colors)
                ax.yaxis.set_inverted(True)  # arrange data from top to bottom
                ax.set_xlabel(f"Probability")
                ax.set_xlim(0, 1.15)

                ax.bar_label(container, chances_formated)

                ax.set_title(
                    f"Top {n} predictions",
                    fontsize=9
                )

                ax_n +=1

        fig.tight_layout()
        plt.show()
    finally:
        model.train(mode=was_training)
    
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
    print(f"Best values: Training accuracy: {max(train_acc):.4f}, Validation accuracy: {max(val_acc):.4f}")
    plt.show()

def plot_cm(cm, class_names):
    fig, ax = plt.subplots(1,1,figsize=(12,12))
    ax.set_title("Confusion matrix", fontsize=18)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    
    plt.tight_layout()
    cm.plot(ax=ax, labels=class_names)