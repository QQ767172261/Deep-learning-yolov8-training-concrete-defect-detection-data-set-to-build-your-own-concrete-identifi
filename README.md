深度学习中 构建一个用于混凝土缺陷检测的 YOLOv8 系统，包括数据集准备、模型训练、评估以及 GUI 应用程序开发。
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ed5637cf1d734b0e80899d0a6e165046.png)

仅供参考学习，步骤和代码示例。
类别：exposed reinforcement，rust stain，Crack，Spalling，Efflorescence，delamination（外露钢筋，生锈，裂缝，剥落，风化，分层）；

最起码你得有数据集吧
### 1. 数据集准备

图像，同学，假设你的数据集包含 7353 张图片和对应的 XML 标注文件（Pascal VOC 格式）。需要将 XML 转换为 YOLOv8 的标注格式（txt 文件）。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1915f5a5339241719eb9d673517c63b7.png)


#### **XML 转 YOLO 格式**

YOLO 格式的标注是每行一个目标，格式如下：
```
<class_id> <x_center> <y_center> <width> <height>
```

以下是一个 Python 脚本，用于将 Pascal VOC 格式的 XML 文件转换为 YOLO 格式：

```python
import os
import xml.etree.ElementTree as ET

def convert_annotation(xml_file, output_dir, class_mapping):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    size = root.find('size')
    img_w = int(size.find('width').text)
    img_h = int(size.find('height').text)

    yolo_lines = []
    for obj in root.findall('object'):
        cls_name = obj.find('name').text
        if cls_name not in class_mapping:
            continue
        cls_id = class_mapping[cls_name]

        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)

        # Normalize coordinates
        x_center = (xmin + xmax) / 2.0 / img_w
        y_center = (ymin + ymax) / 2.0 / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h

        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    # Save to txt file
    filename = os.path.splitext(os.path.basename(xml_file))[0]
    with open(os.path.join(output_dir, f"{filename}.txt"), 'w') as f:
        f.write("\n".join(yolo_lines))

# Example usage
xml_dir = "path/to/xml"
output_dir = "path/to/yolo_labels"
class_mapping = {
    "exposed_reinforcement": 0,
    "rust_stain": 1,
    "Crack": 2,
    "Spalling": 3,
    "Efflorescence": 4,
    "delamination": 5
}

os.makedirs(output_dir, exist_ok=True)
for xml_file in os.listdir(xml_dir):
    if xml_file.endswith(".xml"):
        convert_annotation(os.path.join(xml_dir, xml_file), output_dir, class_mapping)
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/28ba86ba067342748f509726906ba523.png)

### 2. 数据集预处理

将数据集划分为训练集和验证集（例如 8:2），并创建 `train.txt` 和 `val.txt` 文件，列出图像路径。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/752193b37a444ac9a4e8ec9b242ce3ad.png)


```python
import os
import random

image_dir = "path/to/images"
output_dir = "path/to/split"

images = [f for f in os.listdir(image_dir) if f.endswith(".jpg")]
random.shuffle(images)

split_idx = int(len(images) * 0.8)
train_images = images[:split_idx]
val_images = images[split_idx:]

with open(os.path.join(output_dir, "train.txt"), "w") as f:
    f.write("\n".join([os.path.join(image_dir, img) for img in train_images]))

with open(os.path.join(output_dir, "val.txt"), "w") as f:
    f.write("\n".join([os.path.join(image_dir, img) for img in val_images]))
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b3cdaf406cc543c8bef5de103f7b14eb.png)

### 3. 安装依赖
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/544919e025ab43a29b98b2c876c5d31a.png)

安装 YOLOv8 和其他必要的库：

```bash
pip install ultralytics
pip install opencv-python
pip install PyQt5
```

### 4. 配置 YOLOv8

创建一个配置文件 `dataset.yaml`，定义数据集路径和类别：

```yaml
train: path/to/train.txt
val: path/to/val.txt

nc: 6  # number of classes
names: ['exposed_reinforcement', 'rust_stain', 'Crack', 'Spalling', 'Efflorescence', 'delamination']  # class names
```

### 5. 训练模型

使用 YOLOv8 进行训练：

```python
from ultralytics import YOLO

# Load a pretrained model
model = YOLO("yolov8n.pt")  # You can choose other models like yolov8s, yolov8m, etc.

# Train the model
model.train(data="path/to/dataset.yaml", epochs=50, imgsz=640, batch=16)
```

### 6. 评估模型

在验证集上评估模型性能：

```python
metrics = model.val()
print(metrics)
```

### 7. 构建 GUI 应用程序

使用 PyQt5 构建一个简单的 GUI 应用程序，读取图像、运行模型并显示结果。

```python
import sys
import cv2
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QFileDialog, QVBoxLayout, QWidget
from PyQt5.QtGui import QImage, QPixmap
from ultralytics import YOLO

class ConcreteDefectDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = YOLO("path/to/best.pt")  # Load your trained model

    def initUI(self):
        self.setWindowTitle("Concrete Defect Detection")

        self.label = QLabel(self)
        self.label.setText("Select an image to detect defects.")
        self.label.setScaledContents(True)

        self.btn_load = QPushButton("Load Image", self)
        self.btn_load.clicked.connect(self.load_image)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.btn_load)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def load_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Images (*.png *.jpg *.jpeg)", options=options)
        if file_path:
            self.detect_defects(file_path)

    def detect_defects(self, image_path):
        img = cv2.imread(image_path)
        results = self.model(img)

        for result in results:
            boxes = result.boxes.cpu().numpy()
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                label = self.model.names[cls_id]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Convert to QImage and display
        height, width, channel = img.shape
        bytes_per_line = 3 * width
        q_img = QImage(img.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        self.label.setPixmap(QPixmap.fromImage(q_img))
        self.label.adjustSize()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ConcreteDefectDetectionApp()
    window.show()
    sys.exit(app.exec_())
```

### 8. 运行应用程序

运行上述脚本，加载图像并查看检测结果。

```bash
python gui_app.py
```

---

以上是从数据集准备到构建 GUI 应用程序的完整流程。
仅供参考。
