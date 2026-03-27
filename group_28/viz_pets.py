import os
import torch
import torchvision
import torchvision.transforms.v2 as v2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from PIL import Image


os.chdir(os.getcwd() + "change to your working directory if necessary")

from train import OxfordPetsCustom
from dlvc.models.segformer import SegFormer
from dlvc.models.segment_model import DeepSegmenter

def imshow(img, filename='img/test.png'):
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis('off')
    plt.savefig(filename)
    plt.close()

if __name__ == '__main__':

    # Transforms
    train_transform = v2.Compose([v2.ToImage(),
                                  v2.ToDtype(torch.float32, scale=True),
                                  v2.Resize(size=(64, 64), interpolation=v2.InterpolationMode.NEAREST)])
    train_transform2 = v2.Compose([v2.ToImage(),
                                   v2.ToDtype(torch.long, scale=False),
                                   v2.Resize(size=(64, 64), interpolation=v2.InterpolationMode.NEAREST)])

    # Dataset
    dataset_root = "change to the path were your dataset is stored"
    train_data = OxfordPetsCustom(root=dataset_root,
                                  split="trainval",
                                  target_types='segmentation',
                                  transform=train_transform,
                                  target_transform=train_transform2,
                                  download=True)
    train_data_loader = torch.utils.data.DataLoader(train_data,
                                                    batch_size=8,
                                                    shuffle=False,
                                                    num_workers=2)
    dataiter = iter(train_data_loader)
    images, labels = next(dataiter)
    images_plot = torchvision.utils.make_grid(images, nrow=4)
    labels_plot = torchvision.utils.make_grid((labels - 1) / 2, nrow=4)

    # Output 
    output_dir = Path(r"C:\Users\aswat\Downloads\dl assignment 2\dlvc_ss25\assignments\assignment_2\segmentation_results")
    output_dir.mkdir(exist_ok=True)

    
    imshow(images_plot, filename=output_dir / "input_test_pets.png")
    imshow(labels_plot, filename=output_dir / "seg_mask_test_pets.png")

    # Load trained model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 3  # Adjust if needed
    model = DeepSegmenter(SegFormer(num_classes=num_classes))
    model_checkpoint = "saved_models_wandb/best_model.pth"
    if os.path.exists(model_checkpoint):
        model.load_state_dict(torch.load(model_checkpoint, map_location=device))
        print(f"Loaded model checkpoint from: {model_checkpoint}")
    else:
        print(f"WARNING: Model checkpoint {model_checkpoint} not found. Predictions will fail.")
    model.to(device)
    model.eval()

    
    test_data = OxfordPetsCustom(root=dataset_root,
                                 split="test",
                                 target_types='segmentation',
                                 transform=None,
                                 target_transform=None,
                                 download=True)
    test_data_loader = torch.utils.data.DataLoader(test_data,
                                                   batch_size=1,
                                                   shuffle=False,
                                                   num_workers=2)

    # Prediction transform
    transform_infer = v2.Compose([v2.ToImage(),
                                  v2.ToDtype(torch.float32, scale=True),
                                  v2.Resize(size=(64, 64), interpolation=v2.InterpolationMode.NEAREST),
                                  v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    
    with torch.no_grad():
        for idx, (image, _) in enumerate(test_data_loader):
            if idx >= 5:  
                break

            input_img_resized = image[0].resize((64, 64))
            input_img_resized.save(output_dir / f"input_{idx}.png")

            image_tensor = transform_infer(image[0]).unsqueeze(0).to(device)
            output = model(image_tensor)
            if isinstance(output, dict):
                output = output['out']
            pred_mask = torch.argmax(output.squeeze(), dim=0).cpu().numpy()
            pred_mask_img = Image.fromarray((pred_mask * (255 // (num_classes - 1))).astype(np.uint8))
            pred_mask_img.save(output_dir / f"prediction_{idx}.png")

    print(f"Visualization images saved in '{output_dir.resolve()}'")
