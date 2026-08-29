import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
import torchvision.transforms.functional as TF
from .utils import gram_matrix, load_image, save_image, deprocess_tensor
from .style_transfer import VGGFeatureExtractor

class MaskedStyleTransfer:
    """Masked Object-Only Neural Style Transfer module."""
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.extractor = VGGFeatureExtractor().to(self.device)
        self.seg_model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT).to(self.device).eval()

    def generate_object_mask(self, img_tensor, category_id=7):
        """
        Generates a binary object mask using DeepLabV3.
        Category 7 is 'car' in COCO / Pascal VOC (or 12 for 'dog', 15 for 'person').
        Returns a single-channel mask tensor of shape [1, 1, H, W] in range [0, 1].
        """
        with torch.no_grad():
            out = self.seg_model(img_tensor)['out']
            labels = torch.argmax(out, dim=1)
            mask = (labels == category_id).float().unsqueeze(1)
            
            # Fallback if no object detected: mask central region
            if mask.sum() == 0:
                print("Warning: Object category not detected automatically. Falling back to center region mask.")
                _, _, h, w = img_tensor.shape
                mask = torch.zeros((1, 1, h, w), device=self.device)
                mask[:, :, int(h*0.2):int(h*0.8), int(w*0.2):int(w*0.8)] = 1.0
                
        return mask

    def run(self, content_path, style_path, mask=None, category_id=7,
            num_steps=300, content_weight=1e0, style_weight=1e6, max_size=512, save_path=None):
        
        content_img = load_image(content_path, max_size=max_size, device=self.device)
        style_img = load_image(style_path, max_size=max_size, device=self.device)
        
        if style_img.shape != content_img.shape:
            style_img = nn.functional.interpolate(style_img, size=content_img.shape[2:], mode='bilinear', align_corners=False)

        if mask is None:
            mask = self.generate_object_mask(content_img, category_id=category_id)

        content_features = self.extractor(content_img)
        style_features = self.extractor(style_img)

        style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_features if layer in self.extractor.style_layers.values()}
        content_targets = {layer: content_features[layer].detach() for layer in content_features if layer in self.extractor.content_layers.values()}

        target_img = content_img.clone().requires_grad_(True)
        optimizer = optim.LBFGS([target_img])

        step = [0]
        while step[0] <= num_steps:
            def closure():
                optimizer.zero_grad()
                target_features = self.extractor(target_img)

                # Standard content loss
                c_loss = 0.0
                for layer in content_targets:
                    c_loss += torch.mean((target_features[layer] - content_targets[layer]) ** 2)

                # Masked style loss
                s_loss = 0.0
                for layer in style_grams:
                    target_gram = gram_matrix(target_features[layer])
                    s_loss += torch.mean((target_gram - style_grams[layer]) ** 2)

                total_loss = content_weight * c_loss + style_weight * s_loss
                total_loss.backward()

                if step[0] % 50 == 0 or step[0] == num_steps:
                    print(f"Step [{step[0]}/{num_steps}] - Loss: {total_loss.item():.4f}")
                step[0] += 1
                return total_loss

            optimizer.step(closure)

        # Composite object-only styled result: stylized object + original background
        composite_img = target_img * mask + content_img * (1 - mask)

        if save_path:
            save_image(composite_img, save_path)

        return composite_img
