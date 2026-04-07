import torch
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path
from src.utils import get_project_root
from src.model import BrainTumorCNN

# Path is relative to project root (~/projects/mlops-demo)
MODEL_PATH = "models/braintumormodel.pth"

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


class ModelService:
    def __init__(self):
        root = get_project_root()
        model_path = root / MODEL_PATH
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        self.model = BrainTumorCNN()
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()
        self.class_names = CLASS_NAMES

    def predict_image(self, image: Image.Image):
        """Predict from a PIL image object."""
        image_tensor = TRANSFORM(image).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(image_tensor)
            probs = torch.softmax(logits, dim=1).numpy()[0]
        pred_idx = probs.argmax()
        pred_class = self.class_names[pred_idx]
        return pred_class, probs
