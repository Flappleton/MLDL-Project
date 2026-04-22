# --- START OF FILE model_builder.py ---

from tensorflow.keras import models, layers

def build_enhanced_cnn_model():
    """
    Defines and returns a more robust CNN architecture with Data Augmentation
    and Batch Normalization.
    """
    # Define a small data augmentation pipeline to make the model more robust.
    # This creates new training data from existing data by applying random transformations.
    data_augmentation = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),  # Rotate by up to 10%
        layers.RandomZoom(0.1),    # Zoom in by up to 10%
    ], name='data_augmentation')

    model = models.Sequential([
        # Start with the input layer definition
        layers.Input(shape=(28, 28, 1)),
        
        # Apply data augmentation only during training
        data_augmentation,

        # Block 1: Conv -> BatchNorm -> ReLU -> Pool
        # Added padding='same' to preserve dimensions before pooling.
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),

        # Block 2: Conv -> BatchNorm -> ReLU -> Pool
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),

        # Classifier Head
        layers.Flatten(),
        layers.Dense(128),
        layers.BatchNormalization(), # BatchNorm is also effective in dense blocks
        layers.Activation('relu'),
        layers.Dropout(0.5), # Increased dropout for more regularization
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model