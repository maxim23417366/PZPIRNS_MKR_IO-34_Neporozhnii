import os
import cv2
import albumentations as A
from ultralytics import YOLO

# 1. НАЛАШТУВАННЯ ШЛЯХІВ
TRAIN_IMAGES_DIR = "train/images"
TRAIN_LABELS_DIR = "train/labels"
DATA_YAML_PATH = "data.yaml"
SOURCE_VIDEO_PATH = "test_video.mp4"

# Скільки нових фото генерувати з одного оригінального
AUGMENTATIONS_PER_IMAGE = 3


# 2. АУГМЕНТАЦІЯ
transform = A.Compose([
    A.HorizontalFlip(p=0.5),  # 1. Віддзеркалення
    A.RandomBrightnessContrast(p=0.4),  # 2. Зміна яскравості/контрасту
    A.Rotate(limit=20, p=0.5),  # 3. Поворот
    A.Blur(blur_limit=3, p=0.3),  # 4. Розмиття
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),  # 5. Шум
    A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.3),  # 6. Зсув кольорів
    A.Perspective(scale=(0.05, 0.1), p=0.3)  # 7. Зміна перспективи
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))


def read_yolo_label(label_path):
    bboxes, class_labels = [], []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_labels.append(int(parts[0]))
                    bboxes.append([float(x) for x in parts[1:5]])
    return bboxes, class_labels


def save_yolo_label(label_path, bboxes, class_labels):
    if not bboxes: return
    with open(label_path, 'w') as f:
        for bbox, cls in zip(bboxes, class_labels):
            f.write(f"{cls} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")


def augment_dataset():
    print("=== ПОЧАТОК АУГМЕНТАЦІЇ ===")

    # Перевіряємо, чи існують папки
    if not os.path.exists(TRAIN_IMAGES_DIR):
        print(f"Помилка: Папку {TRAIN_IMAGES_DIR} не знайдено!")
        return

    # Якщо папки для розмітки немає (наприклад, тільки пусті фото), створюємо її
    os.makedirs(TRAIN_LABELS_DIR, exist_ok=True)

    image_files = [f for f in os.listdir(TRAIN_IMAGES_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]

    print(f"Знайдено оригінальних зображень: {len(image_files)}")

    for img_name in image_files:
        # Пропускаємо файли, які вже були згенеровані нами раніше
        if "_aug_" in img_name:
            continue

        img_path = os.path.join(TRAIN_IMAGES_DIR, img_name)
        label_path = os.path.join(TRAIN_LABELS_DIR, img_name.rsplit('.', 1)[0] + '.txt')

        image = cv2.imread(img_path)
        if image is None: continue

        bboxes, class_labels = read_yolo_label(label_path)

        for i in range(AUGMENTATIONS_PER_IMAGE):
            try:
                transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)

                base_name = img_name.rsplit('.', 1)[0]
                new_img_name = f"{base_name}_aug_{i}.jpg"
                new_lbl_name = f"{base_name}_aug_{i}.txt"

                cv2.imwrite(os.path.join(TRAIN_IMAGES_DIR, new_img_name), transformed['image'])
                save_yolo_label(os.path.join(TRAIN_LABELS_DIR, new_lbl_name), transformed['bboxes'],
                                transformed['class_labels'])

            except ValueError:
                pass  # Пропускаємо, якщо рамка некоректно обрізалась після трансформації

    print("=== АУГМЕНТАЦІЮ ЗАВЕРШЕНО ===")


# 3. НАВЧАННЯ МОДЕЛІ
def train_model():
    print("\n=== ПОЧАТОК НАВЧАННЯ МОДЕЛІ ===")
    model = YOLO('yolo11n.pt')

    results = model.train(
        data=DATA_YAML_PATH,
        epochs=30,
        imgsz=640,
        batch=8,
        project="runs",
        name="mkr_model_final_2",
        plots=True,
        device=0,
        workers=0,
        exist_ok=True
    )
    print("=== НАВЧАННЯ ЗАВЕРШЕНО ===")
    return "runs/mkr_model_final_2/weights/best.pt"


# 4. ОБРОБКА ВІДЕО
def process_video(weights_path):
    print("\n=== ПОЧАТОК ОБРОБКИ ВІДЕО ===")
    if not os.path.exists(SOURCE_VIDEO_PATH):
        print(f"Помилка: Відео {SOURCE_VIDEO_PATH} не знайдено! Покладіть його в папку зі скриптом.")
        return

    model = YOLO(weights_path)

    model.predict(
        source=SOURCE_VIDEO_PATH,
        save=True,
        conf=0.05,
        project="runs",
        name="video_result_3"
    )
    print("=== ОБРОБКУ ВІДЕО ЗАВЕРШЕНО ===")
    print("Готове відео знаходиться у папці: runs/video_result/")

if __name__ == "__main__":
    augment_dataset()
    best_weights = train_model()
    final_weights = "runs/detect/runs/mkr_model_final_2/weights/best.pt"
    process_video(final_weights)