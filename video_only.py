from ultralytics import YOLO
import os

# Точний шлях, куди YOLO зберегла вашу навчену модель (з логів)
weights_path = "runs/detect/runs/mkr_model_final_2/weights/best.pt"

print("=== ПОЧАТОК ОБРОБКИ ВІДЕО ===")

if not os.path.exists(weights_path):
    print(f"Помилка: Файл {weights_path} не знайдено. Перевірте папку 'runs' вручну і виправте шлях.")
else:
    model = YOLO(weights_path)
    model.predict(
        source="test_video.mp4", # Переконайтеся, що відео так називається
        save=True,
        conf=0.15,
        project="runs",
        name="video_result_3"
    )
    print("=== ОБРОБКУ ВІДЕО ЗАВЕРШЕНО ===")
    print("Шукайте готове відео у папці: runs/video_result/")