# AI Fashion Stylist & Classifier

## Project Overview ✨

This project presents an innovative, end-to-end AI Fashion Stylist and Classifier. It's a hybrid AI application that combines the power of Deep Learning for accurate clothing item classification with traditional Machine Learning techniques for intelligent color extraction and rule-based logic for personalized styling recommendations. The entire system is wrapped in an interactive and user-friendly web interface built with Streamlit.

**Key Highlights:**
-   **Hybrid AI Approach:** Integrates CNNs (Deep Learning), K-Means clustering (Unsupervised ML), and rule-based systems.
-   **Fashion MNIST Foundation:** Trained on the Fashion MNIST dataset, enhanced for robustness on diverse images.
-   **Intelligent Styling:** Provides granular advice and dynamic outfit pairings based on session history.
-   **Interactive Web UI:** Seamless user experience for image upload, analysis, and recommendations.

## Features 🚀

*   **Deep Learning-based Classification:**
    *   Accurately classifies uploaded clothing images into 10 base categories (e.g., 'T-shirt/top', 'Trouser', 'Coat').
    *   Maps base categories to broader 'Umbrella Categories' (e.g., 'Tops / Shirts', 'Bottoms / Pants') for intuitive understanding.
    *   Utilizes an enhanced Convolutional Neural Network (CNN) with Data Augmentation and Batch Normalization for improved accuracy and generalization.
*   **Dominant Color Extraction:**
    *   Employs K-Means clustering to intelligently identify the primary color of the clothing item.
    *   Maps extracted RGB values to human-readable color names (e.g., 'Red', 'Navy', 'Beige').
*   **Intelligent Styling Recommendations:**
    *   Provides granular style advice based on the classified item's specific type and its detected dominant color.
    *   Suggests dynamic outfit pairings by analyzing previously uploaded items within the current session history.
*   **Interactive Streamlit Web Interface:**
    *   User-friendly drag-and-drop image uploader.
    *   Displays classification results, confidence scores, and extracted color.
    *   "Inside the Black Box" feature visualizes the AI's processed image and probability distribution.
    *   Maintains a persistent session history in the sidebar for easy review of analyzed items.

## Technologies Used 🛠️

This project is built using the following core technologies and libraries:

*   **Python 3.x:** Primary programming language.
*   **TensorFlow / Keras:** For building, training, and deploying the Deep Learning CNN model.
*   **Streamlit:** For creating the interactive web application and user interface.
*   **Pillow (PIL Fork):** Essential for robust image loading, manipulation, and preprocessing.
*   **Numpy:** For efficient numerical operations and array handling.
*   **Scikit-learn:** Specifically for the K-Means clustering algorithm used in color extraction.
*   **Hashlib:** Utilized for managing session state and preventing redundant processing of identical images.
*   **Matplotlib / Seaborn:** (Included in requirements for potential visualization, though not explicitly used for direct UI display in `app.py`).

## Installation Guide 📦

Follow these steps to set up and run the project locally:

1.  **Clone the Repository:**
    ```bash
    git clone <repository_url>
    cd Fashion_Classifier_Project # Or your project root directory
    ```

2.  **Create a Virtual Environment:** (Recommended for managing dependencies)
    ```bash
    python -m venv venv
    ```

3.  **Activate the Virtual Environment:**
    *   **Windows:**
        ```bash
        .\venv\Scripts\activate
        ```
    *   **macOS/Linux:**
        ```bash
        source venv/bin/activate
        ```

4.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

5.  **Train the Deep Learning Model:**
    This step will train the CNN model on the Fashion MNIST dataset and save it as `fashion_model.keras`. This file is crucial for the Streamlit app to run.
    ```bash
    python train.py
    ```
    *(This might take some time depending on your system's CPU/GPU capabilities. You'll see progress updates in your terminal.)*

## Usage ▶️

Once the model is trained and saved, you can run the Streamlit web application:

1.  **Ensure your virtual environment is activated.**
2.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```
3.  Your browser should automatically open to `http://localhost:8501`. If not, navigate to this URL manually.

Now you can upload images of clothing items, and the AI Fashion Stylist will classify them, extract their color, and provide styling recommendations!

## Project Structure 📁

. ├── app.py # The main Streamlit web application ├── model_builder.py # Defines
the CNN model architecture ├── train.py # Script to train the CNN model and save
it as fashion_model.keras ├── utils.py # Utility functions for image
preprocessing and color extraction ├── requirements.txt # Lists all Python
dependencies ├── pyvenv.cfg # Virtual environment configuration └──
fashion_model.keras # (Generated after running train.py) The trained Deep
Learning model


## Detailed Breakdown 🧑‍💻

### Model Details (Deep Learning CNN)

*   **Architecture:** The `build_enhanced_cnn_model` function in `model_builder.py` defines a robust CNN. It includes:
    *   Input Layer `(28, 28, 1)`
    *   Data Augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`) for better generalization.
    *   Two Convolutional Blocks (`Conv2D`, `BatchNormalization`, `ReLU`, `MaxPooling2D`).
    *   A Classifier Head with `Flatten`, `Dense(128)`, `BatchNormalization`, `ReLU`, `Dropout(0.5)` (to prevent overfitting), and a final `Dense(10, activation='softmax')` output layer.
*   **Training:** Conducted in `train.py` on the Fashion MNIST dataset.
    *   `Epochs`: 10
    *   `Batch Size`: 64
    *   `Optimizer`: `adam`
    *   `Loss Function`: `sparse_categorical_crossentropy`

### AI Stylist Details (Hybrid ML)

*   **Image Preprocessing (`preprocess_image` in `utils.py`):** Handles transparent backgrounds, smart padding, resizing to 28x28, and automatic color inversion for consistent CNN input.
*   **Dominant Color Extraction (`get_dominant_color` in `utils.py`):**
    *   Crops the center of the image to focus on the item.
    *   Resizes for faster processing.
    *   Applies `KMeans(n_clusters=2)` from `scikit-learn` to find the most dominant color cluster.
    *   Maps the cluster's RGB to a predefined `COLOR_MAP` (e.g., "Black", "Red", "Navy").
*   **Styling Recommendations (`app.py`):**
    *   **Granular Advice:** `get_outfit_recommendation` function provides specific tips based on the exact item type (e.g., 'Pullover' vs. 'Shirt') and its detected color.
    *   **Outfit Pairings:** `check_history_for_outfits` function scans the `st.session_state.history` for previously uploaded compatible items, suggesting full outfit ideas (e.g., pairing an uploaded top with an uploaded bottom).

## Expected Results 📊

Upon successful training and execution, the model is expected to achieve:
*   **Test Accuracy:** Approximately **91.5%** on the Fashion MNIST test set.
*   **Test Loss:** Around **0.28**.

The Streamlit app will display these classifications and offer intelligent styling advice directly in the user interface.

## Future Enhancements 🚀

This project serves as a strong foundation, with many exciting avenues for future development:

*   **Advanced Datasets & Transfer Learning:** Train on larger, more complex real-world fashion datasets (e.g., DeepFashion) using pre-trained models (e.g., ResNet, MobileNet).
*   **Pattern & Texture Detection:** Implement additional AI models to classify patterns (striped, plaid) or fabric textures (denim, silk).
*   **User Personalization:** Allow users to define their style preferences, body type, or occasion for more tailored recommendations.
*   **Object Detection:** Ability to identify and classify multiple clothing items within a single image.
*   **Mobile Application Integration:** Develop a mobile app for on-the-go wardrobe assistance.
*   **Integration with Fashion APIs:** Connect to external fashion databases for trending styles or shopping links.

