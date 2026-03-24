DATA_PATH="/opt/LREC-CHiPSAL-2026/datasets"

uv run -m multimodal.gemini_api.caption_gemini\
    --data_dir $DATA_PATH/train_images\
    --caption_out_path $DATA_PATH/train_captions.csv