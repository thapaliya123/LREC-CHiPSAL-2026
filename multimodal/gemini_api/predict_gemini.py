import os
import json
import argparse
import pandas as pd
from retrying import retry
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from multimodal.gemini_api.prompts import ZERO_SHOT_PROMPT

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL = "gemini-3-pro-preview"

class PredictionSchema(BaseModel):
    ocr_text: str = Field(description="All extracted text from the meme (Nepali/English/Hindi in Devanagari)")
    reasoning: str = Field(description="Step-by-step application of annotation guidelines to reach decision")
    confidence: str = Field(description="High/Medium/Low")
    label: int = Field(description="0 for Non-Hate, 1 for Hate")
    label_explanation: str = Field(description="Non-Hate: [reason] OR Hate: [specific guideline violated]")


def read_image_bytes(image_path: str) -> bytes:
    with open(image_path, 'rb') as f:
        return f.read()

def get_prediction(image_bytes: bytes) -> str:
    client = genai.Client()
    response = client.models.generate_content(
                            model=MODEL,
                            contents=[
                                    types.Part.from_bytes(
                                    data=image_bytes,
                                    mime_type='image/jpeg',
                                    ),
                                    ZERO_SHOT_PROMPT
                                ],
                            config={
                                "response_mime_type": "application/json",
                                "response_json_schema": PredictionSchema.model_json_schema()
                            }                            
                            )
    result = PredictionSchema.model_validate_json(response.text)
    return result

@retry(stop_max_attempt_number=5, wait_fixed=5000)
def predict_image(image_path: str) -> str:
    image_bytes = read_image_bytes(image_path)
    return get_prediction(image_bytes)

def generate_prediction_file(predictions_list: list, output_path: str):
        df = pd.DataFrame(predictions_list)
        df.to_csv(output_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate predictions for images using Gemini model.")
    parser.add_argument("--test_image_dir", required=True, type=str, default="/LREC-CHiPSAL-2026/datasets/test_images")
    parser.add_argument("--prediction_file_path", required=False, type=str, default="gemini_predictions.csv")
    
    args = parser.parse_args()
    DATA_DIR = args.test_image_dir
    PREDICTION_FILE_PATH = args.prediction_file_path

    predictions_list = []
    try:
        # current_captions = get_current_captions(OUT_FILE_PATH)
        for filename in os.listdir(DATA_DIR):
            if filename.endswith('.jpg'):
                print(f"\nGenerating predictions for: {filename}")
                image_path = os.path.join(DATA_DIR, filename)
                prediction = json.loads(predict_image(image_path).model_dump_json())
                prediction["index"] = filename
                predictions_list.append(prediction)

    except Exception as e:
        print(f"Error processing {filename}: {e}")
        
    finally:
        generate_prediction_file(predictions_list, PREDICTION_FILE_PATH)

    

