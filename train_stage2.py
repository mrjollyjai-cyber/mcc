
from ultralytics import YOLO

def main():
    model = YOLO('yolov8n.pt')

    
    model.train(
        data='../datasets/stage2_micro/data.yaml',
        epochs=30,
        imgsz=320,
        batch=4,
        name='stage2_micro',
        project='../runs/train_stage2',
        exist_ok=True,
        workers=2,
        device='cuda' if model.device.type == 'cuda' else 'cpu',
        pretrained=True,
        save=True,
        save_period=5,
        verbose=True,
        val=True
    )

    print("Stage-2 training complete. Best weights saved in runs/train_stage2/stage2_micro/weights/best.pt")

if __name__ == '__main__':
    main()