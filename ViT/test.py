import os
import json
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from vit_model import vit_base_patch16_640 as create_model


def process_images_single(input_folder, output_dir, model, device, data_transform):
    # 获取所有图片路径
    image_exts = ['.jpg', '.jpeg', '.png']
    image_paths = [os.path.join(root, f)
                   for root, _, files in os.walk(input_folder)
                   for f in files if os.path.splitext(f)[1].lower() in image_exts]

    os.makedirs(output_dir, exist_ok=True)

    for img_path in tqdm(image_paths, desc="处理进度"):
        try:
            # === 单张图片处理 ===
            img = Image.open(img_path)
            img_tensor = data_transform(img).unsqueeze(0).to(device)

            # === 无梯度推理 ===
            with torch.no_grad():
                output = model(img_tensor)
                predict = torch.softmax(output, dim=1).squeeze(0).cpu()

            # === 结果写入文件 ===
            txt_path = os.path.join(output_dir,
                                    os.path.splitext(os.path.basename(img_path))[0] + '.txt')

            # 关键修改：仅保存三列分数
            with open(txt_path, 'w') as f:
                # 按类别顺序提取三个分数（0/1/2类）
                scores = [f"{predict[i].item():.6f}" for i in range(3)]
                # 写入单行三列数据（空格分隔）
                f.write(" ".join(scores))

            # === 显存释放 ===
            del img_tensor, output, predict
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"处理失败: {img_path} - 错误: {str(e)}")


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"运行设备: {device}")

    # 预处理管道
    data_transform = transforms.Compose([
        transforms.Resize(640),
        transforms.CenterCrop(640),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    # 初始化模型
    model = create_model(num_classes=3, has_logits=False).to(device)
    model.load_state_dict(torch.load("gray_img_3_best_model.pth", map_location=device))
    model.eval()
    print("模型加载完成")

    # 设置路径
    input_folder = r"E:\多模态数据融合\2025.7.12-2025.9.6工作\灰度图三分类实验\最终实验-1"
    output_folder = r"E:\多模态数据融合\2025.7.12-2025.9.6工作\灰度图三分类实验\分类结果"

    # 启动处理
    process_images_single(input_folder, output_folder, model, device, data_transform)
    print(f"处理完成！结果保存在: {output_folder}")


if __name__ == '__main__':
    main()