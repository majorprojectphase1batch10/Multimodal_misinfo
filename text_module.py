import torch
from transformers import pipeline

# Load the fake news detection model once
print("Loading text model...")
classifier = pipeline(
    "text-classification",
    model="hamzab/roberta-fake-news-classification"
)
print("Text model loaded!")

def get_text_score(text):
    """
    Takes a text string.
    Returns a suspicion score 0-100.
    High score = looks like misinformation.
    """
    if not text or len(text.strip()) == 0:
        return 50.0

    result = classifier(text[:512])[0]
    label = result['label']
    confidence = result['score']

    # FAKE label = high suspicion score
    if label == 'FAKE':
        score = confidence * 100
    else:
        score = (1 - confidence) * 100

    return round(score, 1)


# Test block
if __name__ == "__main__":
    print("\n--- Text Module Test ---")
    test_posts = [
        "BREAKING: 5G towers are secretly poisoning the water supply!!",
        "IMD predicts normal monsoon for 2024 across India",
        "Scientists discover that drinking bleach cures all diseases!",
        "Mumbai received 45mm of rainfall yesterday according to IMD",
    ]

    for post in test_posts:
        score = get_text_score(post)
        verdict = "🔴 SUSPICIOUS" if score > 50 else "🟢 CREDIBLE"
        print(f"\nPost: {post}")
        print(f"  Score  : {score} / 100")
        print(f"  Verdict: {verdict}")