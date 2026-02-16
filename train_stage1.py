

from ultralytics import YOLO

def main():
    model = YOLO('yolov8n.pt')

    model.train(
        data='../datasets/stage1_surface/data.yaml',
        epochs=30,
        imgsz=320,
        batch=4,
        workers=2,
        name='stage1_surface',
        project='../runs/train_stage1',
        exist_ok=True,
        device='cuda' if model.device.type == 'cuda' else 'cpu',
        pretrained=True,
        save=True,
        save_period=5,
        verbose=True,
        val=True
    )

    print("Stage-1 training complete. Best weights saved in runs/train_stage1/stage1_surface/weights/best.pt")

if __name__ == '__main__':
    main()