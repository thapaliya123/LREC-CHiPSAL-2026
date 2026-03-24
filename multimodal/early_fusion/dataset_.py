from PIL import Image
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import Dataset

class NepaliMemeDataset(Dataset):
    def __init__(
        self,
        image_dir,
        text2labels_df,
        tokenizer,
        image_processor,
        max_length=128,
    ):
        self.image_dir = Path(image_dir)
        # self.text2labels_df = pd.read_csv(text2labels_file)
        self.text2labels_df = text2labels_df
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_length = max_length
        
            
    def __len__(self):
        return len(self.text2labels_df)
    
    
    def __getitem__(self, item):
        row = self.text2labels_df.iloc[item]
        image_path = self.image_dir / row['index']
        
        image = Image.open(image_path).convert('RGB')
        
        text = row['text']
        
        # Process image
        image_inputs = self.image_processor(
            images=image,
            return_tensors='pt'
        )
        
        # Process text
        text_inputs = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        
        dataset = {
            'pixel_values': image_inputs['pixel_values'].squeeze(0),
            'input_ids': text_inputs['input_ids'].squeeze(0),
            'attention_mask': text_inputs['attention_mask'].squeeze(0)
            }
        
        if'label' in row:
             dataset['labels'] = row['label']


        return dataset