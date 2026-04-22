import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import KMeans

# --- EXISTING PREPROCESS_IMAGE FUNCTION ---
def preprocess_image(image: Image.Image):
    """Prepares image with smart padding and AUTOMATIC color inversion."""
    if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
        alpha = image.convert('RGBA').split()[-1]
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=alpha)
        image = bg
        
    img = image.convert('L')
    w, h = img.size
    max_dim = max(w, h)
    bg_color = img.getpixel((0, 0)) 
    
    square_img = Image.new('L', (max_dim, max_dim), bg_color)
    paste_x = (max_dim - w) // 2
    paste_y = (max_dim - h) // 2
    square_img.paste(img, (paste_x, paste_y))
    img = square_img
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    
    img_array_temp = np.array(img)
    corner_avg = (int(img_array_temp[0,0]) + int(img_array_temp[0,-1]) + 
                  int(img_array_temp[-1,0]) + int(img_array_temp[-1,-1])) / 4
    
    if corner_avg > 127:
        img = ImageOps.invert(img)
        
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array, img

# --- NEW HYBRID ML FEATURE: COLOR EXTRACTION ---
COLOR_MAP = {
    "Black": np.array([0, 0, 0]), "White": np.array([255, 255, 255]),
    "Gray": np.array([128, 128, 128]), "Red": np.array([200, 0, 0]),
    "Blue": np.array([0, 0, 200]), "Navy": np.array([0, 0, 100]),
    "Green": np.array([0, 128, 0]), "Yellow": np.array([255, 220, 0]),
    "Orange": np.array([255, 165, 0]), "Pink": np.array([255, 182, 193]),
    "Brown": np.array([139, 69, 19]), "Beige": np.array([245, 245, 220])
}

def get_dominant_color(image: Image.Image):
    """Uses K-Means clustering to extract the dominant color of the clothing item."""
    # 1. Convert to RGB
    img = image.convert('RGB')
    
    # 2. Crop to the center 50% to ignore the background
    w, h = img.size
    img = img.crop((w*0.25, h*0.25, w*0.75, h*0.75))
    
    # 3. Shrink to speed up processing
    img = img.resize((30, 30))
    pixels = np.array(img).reshape(-1, 3)
    
    # 4. Use Unsupervised ML to find the main color
    kmeans = KMeans(n_clusters=2, n_init='auto', random_state=42)
    kmeans.fit(pixels)
    counts = np.bincount(kmeans.labels_)
    dominant_rgb = kmeans.cluster_centers_[np.argmax(counts)]
    
    # 5. Map RGB to the closest human-readable color
    min_dist = float('inf')
    best_color = "Unknown"
    for name, rgb in COLOR_MAP.items():
        dist = np.linalg.norm(dominant_rgb - rgb)
        if dist < min_dist:
            min_dist = dist
            best_color = name
            
    return best_color