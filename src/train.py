import os
from roboflow import Roboflow
from ultralytics import YOLO

def main():
    
    print("--- Starting Step 1: Data Acquisition ---")

    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        print("❌ ROBOFLOW_API_KEY not set. Run: export ROBOFLOW_API_KEY='your_key_here'")
        return

    try:
        rf = Roboflow(api_key=api_key)
        print("✅ Roboflow API key authenticated.")
    except Exception as e:
        print(f"❌ Error authenticating with Roboflow: {e}")
        return

    project = rf.workspace("mohamed-traore-2").project("pothole-dataset")
    dataset = project.version(2).download("yolov8")
    data_yaml_path = os.path.join(dataset.location, "data.yaml")
    print(f"✅ Dataset downloaded to: {dataset.location}")
    print(f"📄 Path to data.yaml: {data_yaml_path}")
    print("--- Step 1 Complete ---")

    print("\n--- Starting Step 2: Model Training ---")

    model = YOLO("yolov8n.pt")  
    checkpoint_path = "runs/detect/yolov8n_pothole_detector/weights/last.pt"
    resume_training = os.path.exists(checkpoint_path)

    results = model.train(
        data=data_yaml_path,
        epochs=10,
        imgsz=416,               
        batch=4,                 
        name="yolov8n_pothole_detector",
        device="mps",
        resume=checkpoint_path if resume_training else False
    )

    print("--- Training Complete ---")
    print(f"📂 Results saved in: runs/detect/yolov8n_pothole_detector")
    print("⭐ Best model saved as 'best.pt' inside the 'weights' folder.")

if __name__ == "__main__":
    main()
