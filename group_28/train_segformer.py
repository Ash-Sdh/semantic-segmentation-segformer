import argparse
import os
import torch
import torchvision.transforms.v2 as v2
from pathlib import Path

from dlvc.models.segformer import SegFormer
from dlvc.models.segment_model import DeepSegmenter
from dlvc.dataset.cityscapes import CityscapesCustom
from dlvc.dataset.oxfordpets import OxfordPetsCustom
from dlvc.metrics import SegMetrics
from dlvc.trainer import ImgSemSegTrainer

def train(args):
    
    try:
        import wandb
        wandb.login()
        wandb.init(project="segformer_assignment", config=vars(args))
        wandb_enabled = True
    except ImportError:
        print("wandb not installed. Continuing without logging.")
        wandb_enabled = False

    train_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Resize(size=(64, 64), interpolation=v2.InterpolationMode.NEAREST),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    train_transform2 = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.long, scale=False),
        v2.Resize(size=(64, 64), interpolation=v2.InterpolationMode.NEAREST)
    ])
    val_transform = train_transform
    val_transform2 = train_transform2

    
    if args.dataset == "city":
        train_data = CityscapesCustom(
            root=args.data_root,
            split="train", mode="fine", target_type='semantic',
            transform=train_transform, target_transform=train_transform2)
        val_data = CityscapesCustom(
            root=args.data_root,
            split="val", mode="fine", target_type='semantic',
            transform=val_transform, target_transform=val_transform2)
    elif args.dataset == "oxford":
        train_data = OxfordPetsCustom(
            root=args.data_root,
            split="trainval", target_types='segmentation',
            transform=train_transform, target_transform=train_transform2, download=True)
        val_data = OxfordPetsCustom(
            root=args.data_root,
            split="test", target_types='segmentation',
            transform=val_transform, target_transform=val_transform2, download=True)
    else:
        raise ValueError("Invalid dataset. Choose 'city' or 'oxford'.")

    print(f"Dataset: {args.dataset} | Classes: {len(train_data.classes_seg)}")

    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Model
    model = DeepSegmenter(SegFormer(num_classes=len(train_data.classes_seg)))
    model.to(device)

    if args.load_encoder and args.dataset == 'oxford':
        encoder_path = Path(args.encoder_path)
        if encoder_path.exists():
            encoder_state_dict = torch.load(encoder_path, map_location='cpu')
            model.net.encoder.load_state_dict(encoder_state_dict, strict=False)
            print(f"Loaded encoder weights from {encoder_path}.")
        else:
            print("Encoder weights not found. Training from scratch.")

    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, amsgrad=True)

    
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255)
    train_metric = SegMetrics(classes=train_data.classes_seg)
    val_metric = SegMetrics(classes=val_data.classes_seg)
    val_frequency = 2

    
    model_save_dir = Path("saved_models_assignment")
    model_save_dir.mkdir(exist_ok=True)

    
    trainer = ImgSemSegTrainer(
        model, optimizer, loss_fn,
        torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.98),
        train_metric, val_metric,
        train_data, val_data, device,
        args.num_epochs, model_save_dir,
        batch_size=args.batch_size, val_frequency=val_frequency
    )

    best_val_miou = 0.0

    
    for epoch in range(args.num_epochs):
        train_loss, train_miou = trainer._train_epoch(epoch)
        print(f"Epoch {epoch+1}/{args.num_epochs} | Train Loss: {train_loss:.4f} | Train mIoU: {train_miou:.4f}")
        if wandb_enabled:
            wandb.log({"Train Loss": train_loss, "Train mIoU": train_miou, "Epoch": epoch+1})

        if (epoch + 1) % val_frequency == 0 or (epoch + 1) == args.num_epochs:
            val_loss, val_miou = trainer._val_epoch(epoch)
            print(f"Val Loss: {val_loss:.4f} | Val mIoU: {val_miou:.4f}")
            if wandb_enabled:
                wandb.log({"Val Loss": val_loss, "Val mIoU": val_miou, "Epoch": epoch+1})

            if val_miou > best_val_miou:
                best_val_miou = val_miou
                torch.save(model.state_dict(), model_save_dir / "best_model.pth")
                print(f"Best model saved at epoch {epoch+1} with Val mIoU: {val_miou:.4f}")

    if wandb_enabled:
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SegFormer Training Script")
    parser.add_argument("--dataset", type=str, default="oxford", help="'city' or 'oxford'")
    parser.add_argument("--data_root", type=str, default="./dataset", help="Root directory for dataset")
    parser.add_argument("--num_epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--load_encoder", action="store_true", help="Load encoder weights for fine-tuning")
    parser.add_argument("--encoder_path", type=str, default="./pretrained_encoder.pth", help="Path to encoder weights")

    args = parser.parse_args()
    train(args)
