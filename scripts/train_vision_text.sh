DATA_PATH="/opt/LREC-CHiPSAL-2026/datasets"

uv run -m multimodal.early_fusion.train_vision_text\
        --train_images_dir ${DATA_PATH}/train_images\
        --train_text_path ${DATA_PATH}/train.csv\
        --valid_images_dir ${DATA_PATH}/val_images\
        --valid_text_path ${DATA_PATH}/val.csv