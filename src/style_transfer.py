import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import vgg19, VGG19_Weights
from .utils import gram_matrix, load_image, save_image

class VGGFeatureExtractor(nn.Module):
    """VGG19 backbone feature extractor for neural style transfer."""
    DEFAULT_STYLE_LAYERS = {'0': 'conv1_1', '5': 'conv2_1', '10': 'conv3_1', '19': 'conv4_1', '28': 'conv5_1'}
    DEFAULT_CONTENT_LAYERS = {'21': 'conv4_2'}

    def __init__(self, style_layers=None, content_layers=None):
        super().__init__()
        weights = VGG19_Weights.DEFAULT
        vgg = vgg19(weights=weights).features
        
        # Replace MaxPool2d with AvgPool2d as recommended by Gatys et al.
        for i, layer in enumerate(vgg):
            if isinstance(layer, nn.MaxPool2d):
                vgg[i] = nn.AvgPool2d(kernel_size=2, stride=2)
                
        self.vgg = vgg.eval()
        for param in self.vgg.parameters():
            param.requires_grad = False
            
        self.style_layers = style_layers or self.DEFAULT_STYLE_LAYERS
        self.content_layers = content_layers or self.DEFAULT_CONTENT_LAYERS

    def forward(self, x):
        features = {}
        for name, layer in self.vgg._modules.items():
            x = layer(x)
            if name in self.style_layers:
                features[self.style_layers[name]] = x
            if name in self.content_layers:
                features[self.content_layers[name]] = x
        return features

class StyleTransfer:
    """Standard Neural Style Transfer runner using L-BFGS optimizer."""
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.extractor = VGGFeatureExtractor().to(self.device)

    def run(self, content_path, style_path, num_steps=300, 
            content_weight=1e0, style_weight=1e6, max_size=512, save_path=None):
        
        content_img = load_image(content_path, max_size=max_size, device=self.device)
        style_img = load_image(style_path, max_size=max_size, device=self.device)
        
        # Resize style image to match content image shape if needed
        if style_img.shape != content_img.shape:
            style_img = nn.functional.interpolate(style_img, size=content_img.shape[2:], mode='bilinear', align_corners=False)

        content_features = self.extractor(content_img)
        style_features = self.extractor(style_img)

        # Precompute target Gram matrices for style layers
        style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_features if layer in self.extractor.style_layers.values()}
        content_targets = {layer: content_features[layer].detach() for layer in content_features if layer in self.extractor.content_layers.values()}

        # Initialize generated target image clone from content
        target_img = content_img.clone().requires_grad_(True)

        optimizer = optim.LBFGS([target_img])

        step = [0]
        while step[0] <= num_steps:
            def closure():
                optimizer.zero_grad()
                target_features = self.extractor(target_img)
                
                # Content loss
                c_loss = 0.0
                for layer in content_targets:
                    c_loss += torch.mean((target_features[layer] - content_targets[layer]) ** 2)

                # Style loss
                s_loss = 0.0
                for layer in style_grams:
                    target_gram = gram_matrix(target_features[layer])
                    s_loss += torch.mean((target_gram - style_grams[layer]) ** 2)

                total_loss = content_weight * c_loss + style_weight * s_loss
                total_loss.backward()

                if step[0] % 50 == 0 or step[0] == num_steps:
                    print(f"Step [{step[0]}/{num_steps}] - Total Loss: {total_loss.item():.4f} | Content: {c_loss.item():.4f} | Style: {s_loss.item():.4f}")
                step[0] += 1
                return total_loss

            optimizer.step(closure)

        if save_path:
            save_image(target_img, save_path)
            
        return target_img
