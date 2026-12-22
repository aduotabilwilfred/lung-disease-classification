import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import config


def get_list_files(dir_name):
    return os.listdir(dir_name)


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ColorJitter(
            brightness=config.COLOR_JITTER_BRIGHTNESS, contrast=config.COLOR_JITTER_CONTRAST, 
            saturation=config.COLOR_JITTER_SATURATION, hue=config.COLOR_JITTER_HUE
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.NORM_MEAN, std=config.NORM_STD),
    ])

    test_transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.NORM_MEAN, std=config.NORM_STD),
    ])
    return train_transform, test_transform


def get_datasets(data_path=config.DATA_PATH):
    train_transform, test_transform = get_transforms()
    train_data = datasets.ImageFolder(
        os.path.join(data_path, "train"), transform=train_transform
    )
    test_data = datasets.ImageFolder(
        os.path.join(data_path, "test"), transform=test_transform
    )
    return train_data, test_data


def get_dataloaders(
    data_path=config.DATA_PATH,
    batch_size=config.BATCH_SIZE,
    num_workers=config.NUM_WORKERS,
):
    train_data, test_data = get_datasets(data_path)
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


def visualize_samples(data_path=config.DATA_PATH):
    normal_class, pneu_class = config.CLASS_NAMES[0], config.CLASS_NAMES[1]

    files_list_normal_train = get_list_files(os.path.join(data_path, "train", normal_class))
    files_list_pneu_train = get_list_files(os.path.join(data_path, "train", pneu_class))
    file_list_normal_test = get_list_files(os.path.join(data_path, "test", normal_class))
    file_list_pneu_test = get_list_files(os.path.join(data_path, "test", pneu_class))

    print("Normal Train", len(files_list_normal_train))
    print("Pneumonia Train", len(files_list_pneu_train))
    print("Normal Test", len(file_list_normal_test))
    print("Pneumonia Test", len(file_list_pneu_test))

    random_img_normal = np.random.randint(0, len(files_list_normal_train))
    img = os.path.join(
        data_path, "train", normal_class, files_list_normal_train[random_img_normal]
    )
    random_img_pneu = np.random.randint(0, len(files_list_pneu_train))
    img2 = os.path.join(
        data_path, "train", pneu_class, files_list_pneu_train[random_img_pneu]
    )

    image_bgr = cv2.imread(img)
    image_bgr2 = cv2.imread(img2)

    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image2 = cv2.cvtColor(image_bgr2, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(image)
    axes[0].set_title(normal_class)
    axes[0].axis("off")

    axes[1].imshow(image2)
    axes[1].set_title(pneu_class)
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_samples()
    train_loader, test_loader = get_dataloaders()
    print(len(train_loader))
    print(len(test_loader))
