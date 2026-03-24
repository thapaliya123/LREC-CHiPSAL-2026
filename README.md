<div align="center">
<p align="center">
  <img src="./fig/pipeline.png" height=400 width=700/>
</p>
</div>
<div align="center">
<h1>eGrantha.ai@CHiPSAL 2026: Stochastic Image Captioning for Robust Hate Speech Detection in Low-Resource Nepali Memes</h1>
</div>


_Accepted at **CHiPSAL 2026**,  the Second Workshop on Challenges in Processing South Asian Languages, to be held as part of the 15th **Biennial Language Resources and Evaluation Conference (LREC 2026)**_

## Abstract
>This paper explores hate speech detection in Nepali memes, a Devanagari-script language, for Subtask A of the
Shared Task on Multimodal Understanding in Low-Resource Nepali Memes at CHiPSAL 2026. Detecting hateful
content in memes is particularly challenging due to the combination of images, text, and emojis used to portray humor,
satire, or sociopolitical commentary, as well as the low-resource nature of the Nepali language. We investigate a
range of unimodal and multimodal modeling strategies, including text-only, vision-text, and caption-based approaches.
For the latter, the Gemini family of models (Gemini 2.X and Gemini 3.X) was used to generate contextually rich
captions. Caption-based modeling leverages stochastic caption augmentation to address class imbalance and
Test-Time Augmentation (TTA) to reduce prediction variance and improve model robustness. The best-performing
system fine-tunes an encoder-only transformer model, RoBERTa-base, on the generated captions using stochastic
caption augmentation and TTA, achieving **third** place on the official leaderboard with a macro-averaged F1-score of
**0.7397**.

## 📝 Dataset
Before proceeding please ensure required datasets are downloaded and placed inside the **_datasets_** directory.

You can download the datasets for Subtask A from Google Drive. More details are provided in [chipsal26-memes](https://github.com/therealthapa/chipsal26-memes?tab=readme-ov-file) repository.

## 🚀 Installation
> To set up the environment, clone the repository and follow the steps using [UV](https://docs.astral.sh/uv/):

#### Using UV:
```bash
git clone https://github.com/thapaliya123/LREC-CHiPSAL-2026.git
uv sync
```

## 💻 Training
You can run the training script using two scenarios; 1) Unimodal text-only pipeline using OCR-extracted or generated captions meme text or , 2) Multimodal Early-fusion technique incorporating transformer based text-encoder and vision-transformer (ViT).

Before running and training script, make sure required datasets are placed inside the datasets directory, and `DATA_PATH` is updated in the [scripts](scripts/)

### Unimodal: Text-only Pipleine
```bash
bash scripts/train_text.sh
```

### Multimodal: Early-fusion
```bash
bash scripts/train_vision_text.sh
```

## 🔬 Testing
Before running the testing script,make sure required datasets are placed inside the datasets directory, and `DATA_PATH` is updated in the [scripts](scripts/). Also, run the training pipeline and obtain the trained model to perform the inference on test split.

```bash
bash scripts/predict_text.sh #text-only modality

bash scripts/predict_vision_text.sh # early-fusion modality
```



## 📚 Citation
**_Will release later_**


_eGrantha.ai@2026_
