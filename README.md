# AI-Powered E-Commerce Product Image Classification Using CNN

An end-to-end deep learning project that classifies e-commerce product images into product categories using Convolutional Neural Networks (CNNs), transfer learning, and fine-tuning.

## Project Overview

E-commerce platforms handle thousands of product images. Manually organizing these images into categories can be time-consuming.

This project aims to automate product image classification using deep learning. It compares multiple CNN models, applies transfer learning using MobileNetV2, and provides an interactive Streamlit dashboard for image prediction and model evaluation.

## Project Objectives

- Automate product image classification.
- Compare the performance of different CNN architectures.
- Implement transfer learning and fine-tuning.
- Evaluate classification performance using appropriate metrics.
- Visualize model predictions and evaluation results.
- Explore Grad-CAM for model interpretability.
- Implement unknown-product detection to handle images outside the known categories.

## Product Categories

The model works with three first-level product categories:

- Apparel
- Electronics
- Home

## Key Features

- **Image Classification:** Predicts the category of an uploaded product image.
- **Model Comparison:** Evaluates multiple CNN models.
- **Transfer Learning:** Uses MobileNetV2 with pretrained weights.
- **Fine-Tuning:** Further trains selected layers to improve classification performance.
- **Performance Evaluation:** Includes accuracy comparisons, confusion matrix, and category-wise analysis.
- **Grad-CAM Visualization:** Helps visualize image regions influencing model predictions.
- **Unknown Product Detection:** Includes an additional mechanism to identify potentially unfamiliar inputs.
- **Interactive Dashboard:** Streamlit-based interface for testing and visualizing results.

## Model Performance

The fine-tuned MobileNetV2 model achieved:

| Metric | Result |
|---|---:|
| Validation Accuracy | **81.67%** |

The project also includes comparisons between CNN models and an evaluation of MobileNetV2 before and after fine-tuning.

*Note: Validation accuracy is not the same as test accuracy or real-world performance.*

## Technologies Used

- Python
- TensorFlow and Keras
- Convolutional Neural Networks (CNN)
- MobileNetV2
- Transfer Learning
- Fine-Tuning
- NumPy
- Matplotlib
- Streamlit
- Grad-CAM

## Project Structure

```text
ecommerce-image-classifier/
│
├── app.py
├── models/
├── artifacts/
├── best_product_mobilenetv2_finetuned.keras
├── unknown_detection_artifacts.npz
├── gradcam_electronics_result.png
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ap8478810-code/ecommerce-image-classifier.git
```

### 2. Navigate to the project directory

```bash
cd ecommerce-image-classifier
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## Explainability

Grad-CAM is used to visualize important image regions that contribute to the model's predictions, providing additional insight into its decision-making process.

## Future Scope

- Expand the number of product categories.
- Improve generalization on unseen product images.
- Explore more advanced CNN and transformer-based architectures.
- Improve unknown-product detection.
- Deploy the application as a scalable web service.
- Integrate automated product categorization into e-commerce workflows.

## Learning Outcomes

Through this project, I gained practical experience in:

- Deep learning and CNN architectures.
- Transfer learning and model fine-tuning.
- Model evaluation and performance comparison.
- Image preprocessing and classification.
- Model interpretability using Grad-CAM.
- Building interactive machine learning applications using Streamlit.

## Author

**Arpit Pandey**

B.Tech – Computer Science and Engineering (AI & ML)

GitHub: https://github.com/ap8478810-code

---

*Developed as an academic AI/ML project to explore practical applications of deep learning in e-commerce.*
