DATA_PATH="/PATH_TO/LREC-CHiPSAL-2026/datasets"

uv run -m multimodal.gemini_api.predict_gemini --test_image_dir $DATA_PATH/test_images\
    --prediction_file_path gemini_predictions.csv