import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ImageNet normalization standard constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transforms(max_size=512):
    """Returns PIL Image to PyTorch Tensor preprocessing transformation."""
    return T.Compose([
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def load_image(image_path, max_size=512, device='cpu'):
    """
    Loads an image, resizes its longest side to max_size while maintaining aspect ratio,
    and converts it to a PyTorch tensor batch [1, C, H, W].
    """
    img = Image.open(image_path).convert('RGB')
    w, h = img.size
    long_side = max(w, h)
    if long_side > max_size:
        scale = max_size / float(long_side)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    transform = get_transforms(max_size)
    tensor = transform(img).unsqueeze(0).to(device)
    return tensor

def deprocess_tensor(tensor):
    """
    Converts a normalized PyTorch tensor [1, C, H, W] back to a PIL Image.
    """
    t = tensor.clone().detach().cpu().squeeze(0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    t = t * std + mean
    t = torch.clamp(t, 0.0, 1.0)
    t_np = t.permute(1, 2, 0).numpy()
    return Image.fromarray((t_np * 255).astype(np.uint8))

def gram_matrix(feature_map):
    """
    Computes the Gram Matrix G = F * F^T for style feature representation.
    """
    b, c, h, w = feature_map.size()
    features = feature_map.view(b * c, h * w)
    G = torch.mm(features, features.t())
    return G.div(b * c * h * w)

def save_image(tensor, output_path):
    """Saves a tensor as an image file."""
    img = deprocess_tensor(tensor)
    img.save(output_path)
    print(f"Saved: {output_path}")

def plot_results(content_tensor, style_tensor, output_tensor, title="Neural Style Transfer"):
    """Visualizes content, style, and generated images side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(deprocess_tensor(content_tensor))
    axes[0].set_title("Content Image")
    axes[0].axis('off')

    axes[1].imshow(deprocess_tensor(style_tensor))
    axes[1].set_title("Style Image")
    axes[1].axis('off')

    axes[2].imshow(deprocess_tensor(output_tensor))
    axes[2].set_title("Stylized Result")
    axes[2].axis('off')

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()
