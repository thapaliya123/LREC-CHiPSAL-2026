import torch
import torch.nn as nn
from transformers import (
    VisionTextDualEncoderModel,
    AutoTokenizer,
    AutoImageProcessor
)

class MemeClassifier(nn.Module):
    def __init__(
        self,
        vision_model_name="google/vit-base-patch16-224",
        text_model_name="google/muril_base_cased", 
        num_classes=2,
        projection_dim=512
    ):
        super().__init__()

        self.dual_encoder = VisionTextDualEncoderModel.from_vision_text_pretrained(
            vision_model_name,
            text_model_name,
            projection_dim=projection_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(projection_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, pixel_values, input_ids, attention_mask):
        vision_outputs = self.dual_encoder.vision_model(pixel_values=pixel_values)
        vision_embeds = self.dual_encoder.visual_projection(
            vision_outputs.pooler_output
        )
        
        text_outputs = self.dual_encoder.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_embeds = self.dual_encoder.text_projection(
            text_outputs.pooler_output
        )
        
        combined = torch.cat([vision_embeds, text_embeds], dim=1)
        
        logits = self.classifier(combined)
        return logits