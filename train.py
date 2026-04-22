# --- START OF FILE train.py ---

import tensorflow as tf
# MODIFIED: Import the new, enhanced model builder function
from model_builder import build_enhanced_cnn_model

def train_and_save():
    print("1. Loading Fashion MNIST Dataset...")
    fashion_mnist = tf.keras.datasets.fashion_mnist
    (train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

    print("2. Preprocessing Data...")
    train_images = train_images.reshape((60000, 28, 28, 1)) / 255.0
    test_images = test_images.reshape((10000, 28, 28, 1)) / 255.0

    print("3. Building ENHANCED Model...")
    # MODIFIED: Call the new function to get the improved model
    model = build_enhanced_cnn_model()
    model.summary() # Print the model structure to see the new layers

    print("4. Training Model...")
    # Note: With data augmentation, the model might benefit from a few more epochs,
    # but 10 is a good starting point.
    model.fit(train_images, train_labels, epochs=10, validation_split=0.2, batch_size=64)

    print("5. Evaluating Model...")
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
    print(f"Test Accuracy: {test_acc:.4f}")

    # Fixing the Warning: Saving in the modern .keras format
    model_path = 'fashion_model.keras'
    model.save(model_path)
    print(f"✅ Model successfully saved to {model_path}")

if __name__ == "__main__":
    train_and_save()
# --- END OF FILE train.py ---