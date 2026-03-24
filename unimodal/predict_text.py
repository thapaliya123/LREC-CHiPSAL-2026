"""
uv run predict_text.py --test_file_path ./datasets/index_text_test.csv --model xlm-roberta-base --prediction_file_path predictions.csv
"""

import argparse
from datasets import Dataset
import pandas as pd
import evaluate
import numpy as np
from transformers import AutoModelForSequenceClassification, Trainer, DataCollatorWithPadding, AutoTokenizer, set_seed

ID2LABEL = {0: "Non-Hate", 1: "Hate"}
LABEL2ID = {"Non-Hate": 0, "Hate": 1}

def parse_args():
    parser = argparse.ArgumentParser(description="Predict text classification labels using a trained model.")
    parser.add_argument("--test_file_path", "-t", required=True, help="Path to the test file.", type=str)
    parser.add_argument("--model", "-m", required=True, help="Transformer to train and test", type=str)
    parser.add_argument("--prediction_file_path", "-p", required=True, help="Path where to save the prediction file.", type=str)
    parser.add_argument("--random_seed", "-rs", required=False, help="Random seed.", type=int, default=0)
    args = parser.parse_args()

    return args

def preprocess_function(examples, **fn_kwargs):
    return fn_kwargs['tokenizer'](examples["text"], truncation=True, padding=True)

def compute_metrics(eval_pred):

    f1_metric = evaluate.load("f1")

    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    results = {}
    results.update(f1_metric.compute(predictions=predictions, references = labels, average="macro"))

    return results

def predict_test_data(test_df, model_path, id2label, label2id):
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    model = AutoModelForSequenceClassification.from_pretrained(
       model_path, num_labels=len(label2id), id2label=id2label, label2id=label2id
    )
            
    test_dataset = Dataset.from_pandas(test_df)

    tokenized_test_dataset = test_dataset.map(preprocess_function, batched=True,  fn_kwargs={'tokenizer': tokenizer})
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    predictions = trainer.predict(tokenized_test_dataset)
    preds = np.argmax(predictions.predictions, axis=-1)
    return preds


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
    model = args.model
    random_seed = args.random_seed
    prediction_file_path = args.prediction_file_path

    set_seed(random_seed)
    test_df = pd.read_csv(args.test_file_path)

    preds = predict_test_data(test_df[['text']], f"{model}_chipsal/{random_seed}/best/", ID2LABEL, LABEL2ID)

    save_predictions(test_df["index"].values, preds, prediction_file_path)
