# models_pix2pix/densenet_classifier.py
import torch
import torch.nn as nn
import torchvision

class DenseNetClassifier(nn.Module):
    """
    DenseNet121 binary classifier wrapper.
    Output: single logit per sample (shape: [N,1]) suitable for BCEWithLogitsLoss.
    """
    def __init__(self, pretrained=False, in_channels=3, num_classes=1):
        super(DenseNetClassifier, self).__init__()
        # Use torchvision's densenet121
        model = torchvision.models.densenet121(pretrained=pretrained)
        # If dataset images are not 3-channel (unlikely), you'd need to adapt first conv.
        if in_channels != 3:
            # adapt first conv to accept in_channels by averaging weights or reinitializing
            conv0 = model.features.conv0
            new_conv = nn.Conv2d(in_channels, conv0.out_channels, kernel_size=conv0.kernel_size,
                                 stride=conv0.stride, padding=conv0.padding, bias=conv0.bias is not None)
            # initialize new conv
            nn.init.kaiming_normal_(new_conv.weight, mode='fan_out', nonlinearity='relu')
            model.features.conv0 = new_conv

        num_features = model.classifier.in_features
        model.classifier = nn.Linear(num_features, num_classes)
        self.model = model

    def forward(self, x):
        # x: [N, C, H, W]
        out = self.model(x)
        # Ensure output shape is [N,1] if num_classes==1
        return out.view(out.size(0), -1)
