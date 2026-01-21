# 导入模块
from torchvision import transforms
from EfficientNet import *
from PIL import Image
from tqdm import tqdm
import torch
import csv
import os


def load_model(model, model_path, device):
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def predict_single_image(model, image_path, transform, device):
    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        pred_class = torch.argmax(output, dim=1).item()  # 获取预测类别 (0 或 1)
    return pred_class


def main(test_img_dir, model_name, img_size=224, model_path='best.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型
    model = model_name
    model = load_model(model, model_path, device)
    model.to(device)

    # 图像变换（与训练时验证阶段一致）
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 收集所有图像路径（递归或非递归）
    image_paths = []
    for root, _, files in os.walk(test_img_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_paths.append(os.path.join(root, file))

    # 预测
    predictions = []
    for img_path in tqdm(image_paths):
        pred_class = predict_single_image(model, img_path, transform, device)
        label = "dog" if pred_class == 1 else "cat"  # 将类别数字转为名称
        # 保留原始文件名（不含路径）
        filename = os.path.basename(img_path)
        predictions.append([filename, label])

    # 保存为 CSV
    with open('predictions.csv', mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['filename', 'prediction'])  # 表头
        writer.writerows(predictions)

    print(f"完成预测 {len(predictions)} 张图像。")


if __name__ == "__main__":
    main(
        test_img_dir="猫和狗数据集/test_set",
        model_name=efficientnet_b3(num_classes=2),
        img_size=300,
        model_path='best.pt'
    )
