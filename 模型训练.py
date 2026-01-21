# 导入模块
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.optim as optim
from EfficientNet import *
import torch.nn as nn
from tqdm import tqdm
import torch
import os
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


def train_cat_dog(data_dir, model, img_size=224, batch_size=16, num_epochs=20, lr=1e-4, patience_limit=5,
                  save_path="best.pth"):
    """
    训练猫狗分类模型
    :param data_dir: 数据集根目录，应包含 training_set 和 test_set 子文件夹
    :param model: 模型（输出2个类别的logits）
    :param img_size: 图像大小
    :param batch_size: 批大小
    :param num_epochs: 最大训练轮数
    :param lr: 初始学习率
    :param patience_limit: 早停耐心值
    :param save_path: 最佳模型保存路径
    """
    # 图像预处理
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载数据集
    train_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'training_set'),
        transform=train_transform
    )
    val_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'test_set'),
        transform=val_transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if device.type == 'cuda':
        print(f"当前GPU: {torch.cuda.get_device_name(0)}")

    model.to(device)

    # 损失函数与优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

    # 记录
    train_losses, val_losses = [], []
    patience_counter = 0
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # ---------- 训练 ----------
        model.train()
        train_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        # ---------- 验证 ----------
        model.eval()
        val_loss = 0.0
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        val_acc = correct / total

        print(f"训练损失: {train_loss:.6f}, 验证准确率: {val_acc:.4f}")

        # 学习率调度 & 早停
        scheduler.step(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"模型已保存。")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print("早停触发，训练终止。")
                break

    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', marker='o')
    plt.plot(val_losses, label='Valid Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('Loss.png')
    plt.close()


if __name__ == "__main__":
    train_cat_dog(
        data_dir="猫和狗数据集",
        model=efficientnet_b3(num_classes=2),
        img_size=300,
        batch_size=32,
        num_epochs=200,
        lr=1e-4,
        patience_limit=8,
        save_path="best.pt"
    )
