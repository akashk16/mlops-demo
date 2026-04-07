import argparse
import mlflow
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from utils import load_config, get_project_root
from model import BrainTumorCNN

def train(config_path: str):
    cfg = load_config(config_path)
    root = get_project_root()
    data_root = root / cfg['datapath']
    train_dir = data_root / cfg['trainsplit']
    val_dir = data_root / cfg['valsplit']

    transform = transforms.Compose([
        transforms.Resize((cfg['inputsize'], cfg['inputsize'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = ImageFolder(train_dir, transform=transform)
    val_dataset = ImageFolder(val_dir, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=cfg['batchsize'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg['batchsize'], shuffle=False)

    model = BrainTumorCNN(num_classes=cfg['numclasses'])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg['learningrate'])

    with mlflow.start_run():
        mlflow.log_params(cfg)
        best_val_acc = 0.0
        for epoch in range(cfg['epochs']):
            # Training
            model.train()
            train_loss, train_correct = 0.0, 0
            for images, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                train_correct += (predicted == labels).sum().item()
            train_acc = train_correct / len(train_dataset)
            mlflow.log_metric('train_acc', train_acc, step=epoch)

            # Validation
            model.eval()
            val_correct = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    outputs = model(images)
                    _, predicted = torch.max(outputs, 1)
                    val_correct += (predicted == labels).sum().item()
            val_acc = val_correct / len(val_dataset)
            mlflow.log_metric('val_acc', val_acc, step=epoch)
            print(f'Epoch {epoch+1}/{cfg["epochs"]} - Train: {train_acc:.3f}, Val: {val_acc:.3f}')

            if val_acc > best_val_acc:
                best_val_acc = val_acc

        model_path = root / cfg['modeloutputpath']
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_path)
        mlflow.log_artifact(str(model_path))
        print(f'Model saved: {model_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/trainconfig.yaml',
                        help='Path to train config')
    args = parser.parse_args()
    train(args.config)

