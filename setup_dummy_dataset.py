import os
import numpy as np
from PIL import Image

def create_dummy_images():
    base_dir = "dataset_kain/train"
    classes = ["polyester", "denim", "batik"]
    
    # Colors for each class to make them slightly distinguishable (though still random noise-ish)
    colors = {
        "polyester": (255, 0, 0), # Red tint
        "denim": (0, 0, 255),     # Blue tint
        "batik": (0, 255, 0)      # Green tint
    }

    print("Generating dummy images for testing...")
    
    for cls in classes:
        dir_path = os.path.join(base_dir, cls)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            
        print(f"Generating 20 images for {cls}...")
        for i in range(20):
            # Generate random noise image
            img_data = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            
            # Apply a tint
            tint = colors[cls]
            img_data[:, :, 0] = np.clip(img_data[:, :, 0] + tint[0] * 0.5, 0, 255) # R
            img_data[:, :, 1] = np.clip(img_data[:, :, 1] + tint[1] * 0.5, 0, 255) # G
            img_data[:, :, 2] = np.clip(img_data[:, :, 2] + tint[2] * 0.5, 0, 255) # B
            
            img = Image.fromarray(img_data)
            img.save(os.path.join(dir_path, f"dummy_{i}.jpg"))

    print("Dummy dataset created successfully.")

if __name__ == "__main__":
    create_dummy_images()
