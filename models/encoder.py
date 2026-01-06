import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        modules = list(resnet.children())[:-1]  # drop fc
        self.resnet = nn.Sequential(*modules)

        for p in self.resnet.parameters():
            p.requires_grad = False  # freeze base

        self.linear = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)

    def forward(self, images):
        # (B, C, H, W) -> (B, 2048, 1, 1)
        features = self.resnet(images)
        features = features.reshape(features.size(0), -1)  # (B,2048)
        features = self.bn(self.linear(features))          # (B,embed)
        return features

