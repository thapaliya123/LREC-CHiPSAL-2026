CAPTION_PROMPT = "Caption this image in a paragraph so that it can be understood without looking image."

ZERO_SHOT_PROMPT =  """
## TASK: Hate Speech Detection in Nepali Memes (NeMeme Dataset Standard)

You are an expert content moderator for Nepali social media content. Analyze the provided meme and classify it according to the exact annotation guidelines used in the NeMeme dataset.

### BINARY CLASSIFICATION TASK
**Label 0 (Non-Hate)**: The meme does NOT contain hate speech
**Label 1 (Hate)**: The meme contains hate speech

### DEFINITION OF HATE SPEECH (Per NeMeme Annotation Guidelines):
A meme is **HATEFUL (1)** if it meets ANY of these criteria:
- **Vilifies, denigrates, bullies, insults, or mocks** a subject
- Targets based on **protected characteristics**: gender, race, religion, caste, or organizational status
- Contains **hateful symbols** 
- **Glorifies violence**

A meme is **NON-HATE (0)** if it contains:
- **Affection, gratitude, support, motivation**
- **Humor without malicious intent**
- **Constructive criticisms** (even if critical of public figures/policies)
"""