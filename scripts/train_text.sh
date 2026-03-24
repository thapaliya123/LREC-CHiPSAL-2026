DATA_PATH="/opt/LREC-CHiPSAL-2026/datasets"

uv run -m unimodal.train_text --train_file_path ${DATA_PATH}/train.csv\
    --dev_file_path ${DATA_PATH}/val.csv --model FacebookAI/roberta-base