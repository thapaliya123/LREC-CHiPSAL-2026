import os
import argparse
import torch
import evaluate
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding, AutoTokenizer, set_seed


LR = 2e-5
BATCH_SIZE = 16
EPOCH = 1
WEIGHT_DECAY = 0.01
POS_WEIGHTS = 1
NEG_WEIGHTS = 1
ID2LABEL = {0: "Non-Hate", 1: "Hate"}
LABEL2ID = {"Non-Hate": 0, "Hate": 1}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file_path", "-tr", required=True, help="Path to the train file.", type=str)
    parser.add_argument("--dev_file_path", "-d", required=True, help="Path to the test file.", type=str)
    parser.add_argument("--model", "-m", required=True, help="Transformer to train and test", type=str)
    parser.add_argument("--random_seed", "-rs", required=False, help="Random seed.", type=int, default=0)

    args = parser.parse_args()

    return args

def read_data(train_path, dev_path, aug_path=""):
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(dev_path)
    if aug_path:
        aug_train_df = pd.read_csv(aug_path)
        assert train_df.columns == aug_train_df.columns
        train_df = pd.concat([train_df, aug_train_df], ignore_index=True)
    
    return train_df, val_df

def preprocess_data(train_df, valid_df):
    train_df = train_df.dropna(subset=['text'])
    valid_df = valid_df.dropna(subset=['text'])

    return train_df, valid_df


def preprocess_function(examples, **fn_kwargs):
    return fn_kwargs['tokenizer'](examples["text"], truncation=True, max_length=512)


def compute_metrics(eval_pred):

    f1_metric = evaluate.load("f1")

    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    results = {}
    results.update(f1_metric.compute(predictions=predictions, references = labels, average="macro"))

    return results


class CustomTrainer(Trainer):

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")

        outputs = model(**inputs)
        logits = outputs.get("logits")

        loss_fct = torch.nn.CrossEntropyLoss(weight=torch.tensor([NEG_WEIGHTS, POS_WEIGHTS], device=model.device, dtype=logits.dtype))
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss

def fine_tune_encoder(train_df, valid_df, checkpoints_path, id2label, label2id, model):
    train_dataset = Dataset.from_pandas(train_df)
    valid_dataset = Dataset.from_pandas(valid_df)
    
    tokenizer = AutoTokenizer.from_pretrained(model)
    model = AutoModelForSequenceClassification.from_pretrained(
       model, num_labels=len(label2id), id2label=id2label, label2id=label2id 
    )
         
    tokenized_train_dataset = train_dataset.map(preprocess_function, batched=True, fn_kwargs={'tokenizer': tokenizer})
    tokenized_valid_dataset = valid_dataset.map(preprocess_function, batched=True,  fn_kwargs={'tokenizer': tokenizer})
    

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


    training_args = TrainingArguments(
        output_dir=checkpoints_path,
        learning_rate=LR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCH,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_valid_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    best_model_path = checkpoints_path+'/best/'
    
    if not os.path.exists(best_model_path):
        os.makedirs(best_model_path)
    

    trainer.save_model(best_model_path)


def get_prediction(test_df, model_path, id2label, label2id):
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    model = AutoModelForSequenceClassification.from_pretrained(
       model_path, num_labels=len(label2id), id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True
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
    metric = evaluate.load("bstrai/classification_report")
    results = metric.compute(predictions=preds, references=predictions.label_ids)
    

    return results, preds


if __name__ == '__main__':

    args = parse_args()

    random_seed = args.random_seed
    f1_metric = evaluate.load("f1")
    train_path = args.train_file_path 
    dev_path = args.dev_file_path 
    model = args.model 

    if not os.path.exists(train_path):
        raise ValueError("File doesnt exists: {}".format(train_path))
    
    if not os.path.exists(dev_path):
        raise ValueError("File doesnt exists: {}".format(dev_path))

    set_seed(random_seed)
    

    train_df, valid_df = read_data(train_path, dev_path)
    train_df, valid_df = preprocess_data(train_df, valid_df)
    
    
    fine_tune_encoder(train_df[['text', 'label']], valid_df[['text', 'label']], f"{model}_chipsal/{random_seed}", ID2LABEL, LABEL2ID, model)
    
    results, preds = get_prediction(valid_df, f"{model}_chipsal/{random_seed}/best/", ID2LABEL, LABEL2ID)
    print(results)


