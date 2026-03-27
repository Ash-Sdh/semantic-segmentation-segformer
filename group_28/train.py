import argparse
import os
import torch
import torchvision.transforms.v2 as v2
from pathlib import Path
from torchvision.models.segmentation import fcn_resnet50

try:
    import wandb
    wandb_available = True
except ImportError:
    wandb_available = False

from dlvc.models.segment_model import DeepSegmenter
from dlvc.dataset.oxfordpets import OxfordPetsCustom
from dlvc.metrics import SegMetrics
from dlvc.trainer import ImgSemSegTrainer

def train(args):
    
    if args.use_wandb and wandb_available:
        wandb.login()
        wandb.init(project="FCN_Training_Assignment", config=vars(args))
        print("wandb initialized.")
    elif args.use_wandb:
        print("wandb not installed, continuing without logging.")
    
    # Define transforms
    train_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Resize(size=(64,64), interpolation=v2.InterpolationMode.NEAREST),
        v2.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    train_transform2 = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.long, scale=False),
        v2.Resize(size=(64,64), interpolation=v2.InterpolationMode.NEAREST)
    ])
    val_transform = train_transform
    val_transform2 = train_transform2

    # Load dataset
    train_data = OxfordPetsCustom(
        root=args.data_root,
        split="trainval",
        target_types='segmentation',
        transform=train_transform,
        target_transform=train_transform2,
        download=True
    )
    val_data = OxfordPetsCustom(
        root=args.data_root,
        split="test",
        target_types='segmentation',
        transform=val_transform,
        target_transform=val_transform2,
        download=True
    )
    print(f"Loaded OxfordPets dataset with {len(train_data.classes_seg)} classes.")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # FCN Model
    num_classes = len(train_data.classes_seg)
    if args.pretrained:
        model_fcn = fcn_resnet50(weights_backbone='DEFAULT', weights=None)
        print("Using pretrained backbone.")
    else:
        model_fcn = fcn_resnet50(weights_backbone=None, weights=None)
        print("Training from scratch.")
    model_fcn.classifier[4] = torch.nn.Conv2d(512, num_classes, kernel_size=1)
    model = DeepSegmenter(model_fcn)
    model.to(device)

    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, amsgrad=True)
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255)

    # Metrics
    train_metric = SegMetrics(classes=train_data.classes_seg)
    val_metric = SegMetrics(classes=val_data.classes_seg)
    val_frequency = 2

   
    model_save_dir = Path("saved_models_fcn_assignment")
    model_save_dir.mkdir(exist_ok=True)

    # Trainer
    trainer = ImgSemSegTrainer(
        model,
        optimizer,
        loss_fn,
        lr_scheduler,
        train_metric,
        val_metric,
        train_data,
        val_data,
        device,
        args.num_epochs,
        model_save_dir,
        batch_size=args.batch_size,
        val_frequency=val_frequency
    )

    # Training loop
    best_val_miou = 0.0
    for epoch in range(args.num_epochs):
        train_loss, train_miou = trainer._train_epoch(epoch)
        print(f"Epoch {epoch+1}/{args.num_epochs} | Train Loss: {train_loss:.4f} | Train mIoU: {train_miou:.4f}")
        if args.use_wandb and wandb_available:
            wandb.log({"Train Loss": train_loss, "Train mIoU": train_miou, "Epoch": epoch+1})

        if (epoch+1) % val_frequency == 0 or (epoch+1) == args.num_epochs:
            val_loss, val_miou = trainer._val_epoch(epoch)
            print(f"Val Loss: {val_loss:.4f} | Val mIoU: {val_miou:.4f}")
            if args.use_wandb and wandb_available:
                wandb.log({"Val Loss": val_loss, "Val mIoU": val_miou, "Epoch": epoch+1})

            if val_miou > best_val_miou:
                best_val_miou = val_miou
                torch.save(model.state_dict(), model_save_dir / "best_model.pth")
                print(f"Best model saved at epoch {epoch+1} with Val mIoU: {val_miou:.4f}")

    if args.use_wandb and wandb_available:
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='FCN-ResNet50 Training Script')
    parser.add_argument('--data_root', type=str, default="./dataset", help='Root directory of OxfordPets dataset')
    parser.add_argument('--num_epochs', type=int, default=30, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--pretrained', action='store_true', help='Use pretrained backbone')
    parser.add_argument('--use_wandb', action='store_true', help='Enable wandb logging')

    args = parser.parse_args()
    train(args)
