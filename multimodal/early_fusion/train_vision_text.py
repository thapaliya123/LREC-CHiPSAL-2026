import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import f1_score
from transformers import (
    AutoTokenizer,
    AutoImageProcessor
)

from multimodal.early_fusion_modality.dataset_ import NepaliMemeDataset
from multimodal.early_fusion_modality.model import MemeClassifier


TEXT_MODEL_NAME = "google/muril-base-cased"
VISION_MODEL_NAME = "google/vit-base-patch16-224"
BATCH_SIZE = 16
MAX_LEN = 512
LR = 2e-5
EPOCHS = 1

def seed_everything(seed: int=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=True


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_images_dir", "-ti", type=str, required=True)
    parser.add_argument("--train_text_path", "-tt", type=str, required=True)
    parser.add_argument("--valid_images_dir", "-vi", type=str, required=True)
    parser.add_argument("--valid_text_path", "-vt", type=str, required=True)

    args, _ = parser.parse_known_args()
    return args
    
    
def train_epoch(model, dataloader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in tqdm(dataloader, desc="Training Loop"):
        pixel_values = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        
        logits = model(pixel_values, input_ids, attention_mask)
        loss = loss_fn(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    
    return avg_loss, accuracy
    

def evaluate(model, dataloader, loss_fn, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating..."):
            pixel_values = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            logits = model(pixel_values, input_ids, attention_mask)
            loss = loss_fn(logits, labels)
            
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            
            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    
    avg_loss = total_loss / len(dataloader)
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    
    return avg_loss, f1_macro

def main():
    args = parse_args()
    seed_everything()

    train_images_dir = args.train_images_dir
    train_text_path = args.train_text_path
    valid_images_dir = args.valid_images_dir
    valid_text_path = args.valid_text_path

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    image_processor = AutoImageProcessor.from_pretrained(VISION_MODEL_NAME)

    train_dataset = NepaliMemeDataset(
        image_dir=train_images_dir,
        text2labels_df=pd.read_csv(train_text_path),
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=MAX_LEN
    )    

    eval_dataset = NepaliMemeDataset(
        image_dir=valid_images_dir,
        text2labels_df=pd.read_csv(valid_text_path),
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=MAX_LEN
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = MemeClassifier(
        text_model_name=TEXT_MODEL_NAME,
        num_classes=2
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    best_f1 = 0
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")

        train_loss, train_acc = train_epoch(
            model, train_loader, loss_fn, optimizer, device
        )

        eval_loss, eval_f1 = evaluate(model, eval_loader, loss_fn, device)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Eval Loss: {eval_loss:.4f}, Eval F1 (Macro): {eval_f1:.4f}")

        if eval_f1 > best_f1:
            best_f1 = eval_f1
            torch.save(model.state_dict(), f'best_model_epoch_{epoch+1}.pt')
            print(f"Saved best model with F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()