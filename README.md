# Fashion-MNIST Classification with CNN

This project implements a **Convolutional Neural Network (CNN)** using **TensorFlow/Keras** to classify images from the **Fashion-MNIST** dataset.

Fashion-MNIST is a dataset of 70,000 grayscale images (28×28) of clothing items across 10 categories, serving as a drop-in replacement for the classic MNIST dataset.

---

## 📌 Features

- Loads Fashion-MNIST using `fetch_openml`
- Data normalization and reshaping for CNN input
- CNN model built with Keras Sequential API
- Uses Early Stopping to prevent overfitting
- Evaluates model accuracy on a test set

---

## 🧠 Model Architecture

- Conv2D (32 filters, 3×3) + MaxPooling
- Conv2D (64 filters, 3×3) + MaxPooling
- Conv2D (64 filters, 3×3)
- Fully Connected Dense layer (128 units)
- Dropout (0.5)
- Output layer with Softmax (10 classes)

---

## 📊 Dataset

- **Dataset**: Fashion-MNIST
- **Source**: OpenML
- **Image size**: 28×28 (grayscale)
- **Classes**: 10 clothing categories

---

## 🚀 How to Run

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/fashion-mnist-cnn.git

cd fashion-mnist-cnn

2️⃣ Install dependencies

pip install -r requirements.txt

3️⃣ Run the training script
python fashion_mnsit.py

📈 Output
Trains the CNN with early stopping

Prints test accuracy after evaluation

Example:

Test Accuracy: 0.90+

🛠 Requirements

See requirements.txt for full dependency list.

📂 Project Structure
.
├── fashion_mnsit.py
├── requirements.txt
└── README.md
