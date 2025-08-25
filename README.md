🛒 Smart Retail Analytics with Computer Vision

This project demonstrates an end-to-end computer vision pipeline that integrates object detection (YOLOv8), CNN feature extraction (ResNet-50), and vision-language transformers (Hugging Face GIT) to analyze retail environments.

The goal is to showcase how state-of-the-art CV techniques can be combined to power real-world applications such as:

Automated retail checkout

Customer behavior analysis

Inventory monitoring

Smart surveillance

🚀 Features

Object Detection (YOLOv8) → Detects people, products, and other objects in retail scenes.

Feature Extraction (ResNet-50) → Extracts deep CNN features from detected objects.

Image Captioning (Hugging Face GIT) → Generates natural-language descriptions of the scene.

Visualization → Bounding boxes, class labels, and generated captions in a single view.

Colab-ready Notebook for quick experimentation.

📂 Project Structure
smart-retail-analytics/
│── README.md                   # Project overview (this file)
│── requirements.txt            # Python dependencies
│── notebook/
│   └── Smart_Retail_Analytics_Colab.ipynb   # Main pipeline notebook
│── src/
│   ├── detection.py            # YOLOv8 detection helper
│   ├── feature_extraction.py   # ResNet-50 feature extractor
│   ├── captioning.py           # Hugging Face caption generator
│   └── utils.py                # OpenCV preprocessing/visualization
│── data/
│   └── sample.jpg              # Sample test image
│── results/
│   └── demo_output.png         # Example detection + caption output

🛠️ Installation

Clone the repo:

git clone https://github.com/pirates04/Multimodal-Object-Detection
cd Multimodal-Object-Detection


Install dependencies:

pip install -r requirements.txt

📒 Usage
1️⃣ Run in Google Colab

Open the notebook:
notebook/Smart_Retail_Analytics_Colab.ipynb

Upload your images/videos in the data/ folder.

Run all cells → Get detections, CNN features, and captions.

2️⃣ Run Locally (Python scripts)
python src/detection.py --image data/sample.jpg
python src/feature_extraction.py --image data/sample.jpg
python src/captioning.py --image data/sample.jpg

📊 Example Output

Sample retail image processed with the pipeline:

Detected objects (YOLOv8)
🧍 Person, 🛍️ Bag, 🛒 Cart

Generated Caption (Transformer)

"A person is holding a shopping bag near the checkout counter."


🤝 Contributing

Pull requests are welcome! For major changes, open an issue first to discuss what you’d like to add.

📜 License

This project is licensed under the MIT License – free to use, modify, and distribute.


Author - Shikhar Bhargava(pirates04)
