from abc import ABCMeta, abstractmethod
import torch

class PerformanceMeasure(metaclass=ABCMeta):
    '''
    A performance measure.
    '''

    @abstractmethod
    def reset(self):
        '''
        Resets internal state.
        '''

        pass

    @abstractmethod
    def update(self, prediction: torch.Tensor, target: torch.Tensor):
        '''
        Update the measure by comparing predicted data with ground-truth target data.
        Raises ValueError if the data shape or values are unsupported.
        '''

        pass

    @abstractmethod
    def __str__(self) -> str:
        '''
        Return a string representation of the performance.
        '''

        pass


class SegMetrics(PerformanceMeasure):
    '''
    Mean Intersection over Union.
    '''

    def __init__(self, classes):
        self.classes = classes

        self.reset()

    def reset(self) -> None:
        '''
        Resets the internal state.
        '''
        self.tp = torch.zeros(len(self.classes), dtype=torch.float32)
        self.fp = torch.zeros(len(self.classes), dtype=torch.float32)
        self.fn = torch.zeros(len(self.classes), dtype=torch.float32)
        



    def update(self, prediction: torch.Tensor, 
               target: torch.Tensor) -> None:
        '''
        Update the measure by comparing predicted data with ground-truth target data.
        prediction must have shape (b,c,h,w) where b=batchsize, c=num_classes, h=height, w=width.
        target must have shape (b,h,w) and values between 0 and c-1 (true class labels).
        Raises ValueError if the data shape or values are unsupported.
        Make sure to not include pixels of value 255 in the calculation since those are to be ignored. 
        '''

        if prediction.shape[0] != target.shape[0]:
                raise ValueError("Batch size mismatch between prediction and target")

        pred = torch.argmax(prediction, dim=1)  # shape: (b, h, w)
        b, h, w = target.shape

        for cls_idx in range(len(self.classes)):
            # Ignore pixels where target == 255
            valid_mask = (target != 255)

            # Mask for this class
            target_cls = (target == cls_idx)
            pred_cls = (pred == cls_idx)

            # Apply valid mask
            target_cls = target_cls & valid_mask
            pred_cls = pred_cls & valid_mask

            # True positives: pred==cls & target==cls
            self.tp[cls_idx] += torch.sum(pred_cls & target_cls).item()
            # False positives: pred==cls & target!=cls
            self.fp[cls_idx] += torch.sum(pred_cls & (~target_cls)).item()
            # False negatives: pred!=cls & target==cls
            self.fn[cls_idx] += torch.sum((~pred_cls) & target_cls).item()
            
   

    def __str__(self):
        '''
        Return a string representation of the performance, mean IoU.
        e.g. "mIou: 0.54"
        '''
        return f"mIoU: {self.mIoU():.2f}"
        
          

    
    def mIoU(self) -> float:
        '''
        Compute and return the mean IoU as a float between 0 and 1.
        Returns 0 if no data is available (after resets).
        If the denominator for IoU calculation for one of the classes is 0,
        use 0 as IoU for this class.
        '''
        iou_list = []
        for cls_idx in range(len(self.classes)):
            denom = self.tp[cls_idx] + self.fp[cls_idx] + self.fn[cls_idx]
            if denom == 0:
                iou = 0.0
            else:
                iou = self.tp[cls_idx] / denom
            iou_list.append(iou)
        if len(iou_list) == 0:
            return 0.0
        return float(torch.mean(torch.tensor(iou_list)))
        





