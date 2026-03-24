DATA_PATH="/opt/LREC-CHiPSAL-2026/datasets"

uv run -m multimodal.early_fusion.predict_vision_text\
    --images_dir $DATA_PATH/test_images\
    --text_data_path $DATA_PATH/index_text_test.csv\
    --model_path best_model_epoch_1.pt\
    --prediction_file_path predictions_best_epoch1.csv