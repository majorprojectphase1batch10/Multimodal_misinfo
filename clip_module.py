import torch
import clip
from PIL import Image

# Load CLIP model once when file is imported
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def get_clip_score(text, image):
    """
    Takes a text string and a PIL Image.
    Returns a mismatch score 0-100.
    High score = text and image don't match = suspicious.
    """
    # Encode text
    text_token = clip.tokenize([text]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_token)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # Encode image
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    # Compute similarity
    similarity = (text_features @ image_features.T).item()

    # Convert to mismatch score 0-100
    # High similarity = low mismatch score
    # Low similarity = high mismatch score
    mismatch_score = max(0, min(100, (0.30 - similarity) / 0.30 * 100))

    return round(mismatch_score, 1)


def get_clip_explanation(text, image):
    """
    Returns a plain English explanation of the text-image match.
    """
    score = get_clip_score(text, image)

    if score < 30:
        match_level = "Strong Match"
        explanation = "The text and image are closely related — consistent post."
    elif score < 60:
        match_level = "Weak Match"
        explanation = "The text and image are loosely related — slightly suspicious."
    else:
        match_level = "No Match"
        explanation = "The text and image appear unrelated — real image may be paired with a fake caption."

    return {
        "score": score,
        "match_level": match_level,
        "explanation": explanation
    }


# Test block - runs only when you run this file directly
if __name__ == "__main__":
    print("Loading CLIP model... (first time takes 1-2 minutes)")
    from PIL import Image
    import numpy as np

    # Create a simple test image
    test_image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))

    test_cases = [
        "A beautiful pink flower in a garden",
        "5G towers are poisoning the water supply",
        "Heavy floods destroy homes in Chennai",
        "Scientists discover cure for cancer",
    ]

    print("\n--- CLIP Module Test ---")
    for text in test_cases:
        score = get_clip_score(text, test_image)
        detail = get_clip_explanation(text, test_image)
        print(f"\nText: {text}")
        print(f"  Mismatch Score : {score} / 100")
        print(f"  Match Level    : {detail['match_level']}")
        print(f"  Explanation    : {detail['explanation']}")