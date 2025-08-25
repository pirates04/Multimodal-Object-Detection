import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

class ImageCaptioner:
    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base", device: str = "cpu"):
        self.device = device
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device)

    def generate_caption(self, image_path: str, max_length: int = 30):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        output = self.model.generate(**inputs, max_length=max_length)
        caption = self.processor.decode(output[0], skip_special_tokens=True)
        return caption


if __name__ == "__main__":
    captioner = ImageCaptioner(device="cpu")
    print("Caption:", captioner.generate_caption("sample.jpg"))
