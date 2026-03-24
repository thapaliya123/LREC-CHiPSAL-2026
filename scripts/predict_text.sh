DATA_PATH="/PATH_TO/LREC-CHiPSAL-2026/datasets"

uv run -m unimodal.predict_text --test_file_path ${DATA_PATH}/index_text_test.csv\
    --model FacebookAI/roberta-base --prediction_file_path prediction_text.csv