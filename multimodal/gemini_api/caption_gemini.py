import os
import argparse
import pandas as pd
from retrying import retry
from google import genai
from google.genai import types
from multimodal.gemini_api.prompts import CAPTION_PROMPT

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = "gemini-3-flash-preview"

def read_image_bytes(image_path: str) -> bytes:
    with open(image_path, 'rb') as f:
        return f.read()

def get_caption(image_bytes: bytes) -> str:
    client = genai.Client()
    response = client.models.generate_content(
                            model=MODEL,
                            contents=[
                                    types.Part.from_bytes(
                                    data=image_bytes,
                                    mime_type='image/jpeg',
                                    ),
                                    CAPTION_PROMPT
                                ]
                            )

    return response.text

@retry(stop_max_attempt_number=5, wait_fixed=5000)
def generate_caption(image_path: str) -> str:
    print("GOOGLE API CALL....")
    image_bytes = read_image_bytes(image_path)
    caption = get_caption(image_bytes)
    return caption


def get_current_captions(caption_file_path: str):
    if not os.path.exists(caption_file_path):
        return []
    
    return pd.read_csv(caption_file_path)['index'].tolist()

def save_caption_to_csv(index: list, caption: list, output_path: str):
    df = pd.DataFrame({'index': index, 'caption': caption})
    df.to_csv(output_path, index=False, mode='a')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate captions for images using Gemini model.")
    parser.add_argument("--data_dir", required=True, type=str, default="/LREC-CHiPSAL-2026/datasets/train_images")
    parser.add_argument("--caption_out_path", required=False, type=str, default="/LREC-CHiPSAL-2026/datasets/train_captions.csv")

    args = parser.parse_args()

    DATA_DIR = args.data_dir
    CAPTION_FILE_PATH = args.caption_out_path

    name_to_caption = {}
    try:
        current_captions = get_current_captions(CAPTION_FILE_PATH)
        for filename in os.listdir(DATA_DIR):
            if filename.endswith('.jpg') and filename not in current_captions:
                print(f"\nGenerating captions for: {filename}")
                image_path = os.path.join(DATA_DIR, filename)
                caption = generate_caption(image_path)
                name_to_caption[filename] = caption       
                break     

    except Exception as e:
        print(f"Error processing {filename}: {e}")
        
    finally:
        save_caption_to_csv(list(name_to_caption.keys()), list(name_to_caption.values()), CAPTION_FILE_PATH)
