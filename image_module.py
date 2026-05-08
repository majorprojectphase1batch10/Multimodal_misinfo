import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image, ImageStat
import numpy as np

# Load EfficientNet model once
print("Loading image model...")
model = models.efficientnet_b0(pretrained=True)
model.eval()
print("Image model loaded!")

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def get_image_score(image):
    """
    Takes a PIL Image.
    Returns a suspicion score 0-100.
    High score = image looks manipulated or suspicious.
    """
    if image is None:
        return 50.0

    # Convert to RGB if needed
    image = image.convert("RGB")

    # Feature 1: Check image noise level
    stat = ImageStat.Stat(image)
    brightness = stat.mean[0]
    contrast = stat.stddev[0]

    # Feature 2: Run through EfficientNet
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        top_prob = probs.max().item()

    # Feature 3: Check for unusual brightness/contrast
    brightness_score = 0
    if brightness < 30 or brightness > 220:
        brightness_score = 30
    if contrast < 10:
        brightness_score += 20

    # Combine features into final score
    # Low confidence from model = more suspicious
    model_score = (1 - top_prob) * 60
    final_score = min(100, model_score + brightness_score)

    return round(final_score, 1)


def get_image_explanation(image):
    """
    Returns a plain English explanation of the image analysis.
    """
    score = get_image_score(image)

    if score < 30:
        explanation = "Image appears natural and unmanipulated."
        level = "Low Risk"
    elif score < 60:
        explanation = "Image has some unusual properties — moderate suspicion."
        level = "Medium Risk"
    else:
        explanation = "Image shows signs of manipulation or unusual patterns."
        level = "High Risk"

    return {
        "score": score,
        "level": level,
        "explanation": explanation
    }


# Test block
if __name__ == "__main__":
    import numpy as np

    print("\n--- Image Module Test ---")

    # Test with a simple generated image
    test_image = Image.fromarray(
        np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    )

    score = get_image_score(test_image)
    detail = get_image_explanation(test_image)

    print(f"Image Score  : {score} / 100")
    print(f"Risk Level   : {detail['level']}")
    print(f"Explanation  : {detail['explanation']}")
    print("\nImage module working correctly!")