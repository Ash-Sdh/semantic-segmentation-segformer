\# Semantic Segmentation with FCN-ResNet50 and SegFormer



This repository contains my implementation for a Deep Learning for Visual Computing project focused on semantic segmentation in PyTorch.



\## What this project does



This project explores pixel-wise image segmentation using:



\- Oxford-IIIT Pet

\- Cityscapes

\- FCN-ResNet50

\- SegFormer

\- mIoU evaluation

\- transfer learning and fine-tuning



\## Main work completed



\- Implemented semantic segmentation metrics with mIoU

\- Worked with Oxford-IIIT Pet and Cityscapes

\- Trained FCN-ResNet50 with different initialization settings

\- Completed missing parts of the SegFormer implementation

\- Compared training from scratch vs pretraining and fine-tuning

\- Visualized segmentation predictions



\## Project structure



```text

.

├── Report.pdf

├── train.py

├── train\_segformer.py

├── viz\_pets.py

└── dlvc/

&#x20;   ├── metrics.py

&#x20;   ├── trainer.py

&#x20;   ├── wandb\_logger.py

&#x20;   ├── dataset/

&#x20;   └── models/

