import os
import argparse
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from transformers import (
    AutoTokenizer,
    AutoImageProcessor
)
from multimodal.early_fusion.dataset_  import NepaliMemeDataset
from multimodal.early_fusion.model import MemeClassifier

TEXT_MODEL_NAME = "google/muril-base-cased"
VISION_MODEL_NAME = "google/vit-base-patch16-224"
BATCH_SIZE = 16
MAX_LEN = 512
LR = 2e-5
ID2LABEL = {0: "Non-Hate", 1: "Hate"}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", "-m", type=str, required=True)
    parser.add_argument("--images_dir", "-i", type=str, required=True)
    parser.add_argument("--text_data_path", "-t", type=str, required=True)
    parser.add_argument("--prediction_file_path", "-p", required=False, default='', help="Path where to save the prediction file.", type=str)
    parser.add_argument("--generate_report", "-gr", required=False, default=False, help="Whether to generate classification report")

    args, _ = parser.parse_known_args()
    return args

        

def load_model_weights(model_path: str, model=None):
    result = model.load_state_dict(torch.load(model_path))

    if len(result.missing_keys) > 0 or len(result.unexpected_keys) > 0:
        print("Warning: There are missing or unexpected keys.")

    else:
        print("Model loaded successfully")
    return model

def print_model_layers(model):
    print("\nMode Layers and Structures:\n")
    for name, layer in model.named_modules():
        print(f"Layer name: {name}\nLayer Structure: {layer}\n")

def get_predictions(model, dataloader, device) -> np.array:
    model.eval()
    preds = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting"):
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            logits = model(pixel_values, input_ids, attention_mask)

            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())

    return np.array(preds)


def print_classification_report(preds: np.array, labels: np.array):
        report = classification_report(labels, preds, target_names=list(ID2LABEL.values()))
        print(f"\nClassification Report:\n {report}")


def save_predictions(test_data_idx: np.array,preds: np.array, out_file_path: str):
    prediction_df = pd.DataFrame(
        {
            "index": test_data_idx,
            "label": preds
        }
    )
    prediction_df.sort_values(by="index", ascending=True, inplace=True)
    prediction_df.to_csv(out_file_path, index=False)



if __name__ == "__main__":
    args = parse_args()

    model_path = args.model_path
    images_dir = args.images_dir
    text_data_path = args.text_data_path
    prediction_file_path = args.prediction_file_path
    generate_report = args.generate_report

    assert bool(prediction_file_path) or generate_report, "At least one of --prediction_file_path or --generate_report must be provided."

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv(text_data_path)


    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    image_processor = AutoImageProcessor.from_pretrained(VISION_MODEL_NAME)

    test_dataset = NepaliMemeDataset(
        image_dir=images_dir,
        text2labels_df=test_df,
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=MAX_LEN
    )

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


    model = MemeClassifier(
        text_model_name=TEXT_MODEL_NAME
    ).to(device)

    model = load_model_weights(model_path, model)

    preds = get_predictions(model, test_loader, device)

    if generate_report:
        print_classification_report(preds, test_df["label"].values)

    if prediction_file_path: 
        save_predictions(test_df["index"].values, preds, prediction_file_path)


    