import os
from PIL import Image
import torch.utils.data as data


class ChineseMNISTDataset(data.Dataset):
    def __init__(self, df, images_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform =transform

    def __len__(self):
        return len(self.df)

    # getItem se llama indirectament cada vez que necesitas una muerstra del dataset,
    # por ejemplo, cuando iteras sobre un DataLoader.
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_filename = f"input_{row['suite_id']}_{row['sample_id']}_{row['code']}.jpg"
        img_path = os.path.join(self.images_dir, img_filename)
        image = Image.open(img_path).convert("L")
        if self.transform:
            image = self.transform(image)
        label = int(row['code']) - 1

        return image, label
