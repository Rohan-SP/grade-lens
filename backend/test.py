from transformers import AutoTokenizer, AutoModel
import torch
from torch.nn.functional import cosine_similarity

# Load model + tokenizer
tokenizer = AutoTokenizer.from_pretrained("intfloat/e5-small-v2")
model = AutoModel.from_pretrained("intfloat/e5-small-v2")

rubric = "Explain how photosynthesis converts sunlight into chemical energy."
answer = "Plants use sunlight to turn carbon dioxide and water into sugars that store energy."

def embed(text):
    # E5 expects the prefix "query: " or "passage: " for best results
    inputs = tokenizer("query: " + text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        return model(**inputs).last_hidden_state.mean(dim=1)

score = cosine_similarity(embed(rubric), embed(answer)).item()
print(f"Similarity score: {score:.3f}")

rubric_one = "more then 20 words"
rubric_two = "more then 5 words"
test = "red is a beautiful color often associated with life and love"


score = cosine_similarity(embed(rubric_one), embed(test)).item()
print(f"warm score: {score:.3f}")

score = cosine_similarity(embed(rubric_two), embed(test)).item()
print(f"cool score: {score:.3f}")


