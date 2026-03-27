import collections
import torch
from typing import Tuple
from abc import ABCMeta, abstractmethod
from pathlib import Path
from tqdm import tqdm
import wandb  

class BaseTrainer(metaclass=ABCMeta):
    '''
    Base class of all Trainers.
    '''
    @abstractmethod
    def train(self) -> None:
        pass

    @abstractmethod
    def _val_epoch(self) -> Tuple[float, float]:
        pass

    @abstractmethod
    def _train_epoch(self) -> Tuple[float, float]:
        pass

class ImgSemSegTrainer(BaseTrainer):
    """
    Class that stores the logic for training a model for image segmentation.
    """
    def __init__(self, 
                 model, 
                 optimizer,
                 loss_fn,
                 lr_scheduler,
                 train_metric,
                 val_metric,
                 train_data,
                 val_data,
                 device,
                 num_epochs: int, 
                 training_save_dir: Path,
                 batch_size: int = 4,
                 val_frequency: int = 5):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.lr_scheduler = lr_scheduler
        self.train_metric = train_metric
        self.val_metric = val_metric
        self.train_data = train_data
        self.val_data = val_data
        self.device = device
        self.num_epochs = num_epochs
        self.training_save_dir = training_save_dir
        self.batch_size = batch_size
        self.val_frequency = val_frequency

    def _train_epoch(self, epoch_idx: int) -> Tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        self.train_metric.reset()

        data_loader = torch.utils.data.DataLoader(
            self.train_data, batch_size=self.batch_size, shuffle=True)

        for images, targets in data_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)
            targets = torch.where(targets > 2, torch.tensor(255, device=targets.device), targets)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            if isinstance(outputs, dict):
                outputs = outputs['out']
            loss = self.loss_fn(outputs, targets.squeeze(1))
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            self.train_metric.update(outputs, targets.squeeze(1))

        mean_loss = running_loss / len(data_loader)
        mean_miou = self.train_metric.mIoU()
        return mean_loss, mean_miou

    def _val_epoch(self, epoch_idx: int) -> Tuple[float, float]:
        self.model.eval()
        running_loss = 0.0
        self.val_metric.reset()

        data_loader = torch.utils.data.DataLoader(
            self.val_data, batch_size=self.batch_size, shuffle=False)

        with torch.no_grad():
            for images, targets in data_loader:
                images = images.to(self.device)
                targets = targets.to(self.device)
                targets = torch.where(targets > 2, torch.tensor(255, device=targets.device), targets)
                outputs = self.model(images)
                if isinstance(outputs, dict):
                    outputs = outputs['out']
                loss = self.loss_fn(outputs, targets.squeeze(1))

                running_loss += loss.item()
                self.val_metric.update(outputs, targets.squeeze(1))

        mean_loss = running_loss / len(data_loader)
        mean_miou = self.val_metric.mIoU()
        return mean_loss, mean_miou

    def train(self) -> None:
        best_miou = 0.0
        for epoch in range(self.num_epochs):
            train_loss, train_miou = self._train_epoch(epoch)
            print(f"Epoch {epoch+1}/{self.num_epochs}")
            print(f"Train Loss: {train_loss:.4f} | Train mIoU: {train_miou:.4f}")

            
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_mIoU": train_miou
            })

            if (epoch + 1) % self.val_frequency == 0 or (epoch + 1) == self.num_epochs:
                val_loss, val_miou = self._val_epoch(epoch)
                print(f"Val Loss: {val_loss:.4f} | Val mIoU: {val_miou:.4f}")

                
                wandb.log({
                    "val_loss": val_loss,
                    "val_mIoU": val_miou
                })

                if val_miou > best_miou:
                    best_miou = val_miou
                    save_path = self.training_save_dir / f"best_model_epoch_{epoch+1}.pth"
                    torch.save(self.model.state_dict(), save_path)
                    print(f"Saved new best model at epoch {epoch+1}.")
