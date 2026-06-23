import torchvision
import torch

from functools import partial
from torchvision.models.detection.fcos import FCOSClassificationHead
from torchvision.models.detection import FCOS
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor, _validate_trainable_layers
from torchvision.ops import boxes as box_ops, generalized_box_iou_loss, misc as misc_nn_ops
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

def create_model(num_classes=91, min_size=640, max_size=640):
    model = torchvision.models.detection.fcos_resnet50_fpn(
        weights='DEFAULT',
    )
    num_anchors = model.head.classification_head.num_anchors

    model.head.classification_head = FCOSClassificationHead(
        in_channels=256,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=partial(torch.nn.GroupNorm, 32)
    )

    model.transform.min_size = (min_size, )
    model.transform.max_size = max_size
    for param in model.parameters():
        param.requires_grad = True 
    return model
    """ norm_layer = misc_nn_ops.FrozenBatchNorm2d
    trainable_backbone_layers = 3
    backbone = torchvision.models.resnet101(weights='DEFAULT', norm_layer=norm_layer) # Use ResNet101
    backbone = _resnet_fpn_extractor(
        backbone, trainable_backbone_layers, returned_layers=[2,3,4], extra_blocks=LastLevelP6P7(256,256)
    )
    model = FCOS(
        backbone,
        num_classes=num_classes
    )
    num_anchors = model.head.classification_head.num_anchors

    model.head.classification_head = FCOSClassificationHead(
        in_channels=256,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=partial(torch.nn.GroupNorm, 32)
    )

    model.transform.min_size = (min_size, )
    model.transform.max_size = max_size
    for param in model.parameters():
        param.requires_grad = True
    return model """


if __name__ == '__main__':
    model = create_model(num_classes=5)
    print(model)
    # Total parameters and trainable parameters.
    total_params = sum(p.numel() for p in model.parameters())
    print(f"{total_params:,} total parameters.")
    total_trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{total_trainable_params:,} training parameters.")