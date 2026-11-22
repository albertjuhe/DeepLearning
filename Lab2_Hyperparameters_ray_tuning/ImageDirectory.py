import os
import kagglehub

def find_image_directory():
    path = kagglehub.dataset_download("gpreda/chinese-mnist")
    # Find the images directory
    images_dir = None
    for root, dirs, files in os.walk(path):
        if any(f.endswith(".jpg") for f in files):
            images_dir = root
            break

    return images_dir