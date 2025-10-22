import argparse
import os
from ultralytics import YOLO

def run_inference(model_path, source_path, output_dir):
    """
    Uses a trained YOLOv8 model to run inference on an image or video.

    Args:
        model_path (str): Path to the trained model weights file (.pt).
        source_path (str): Path to the input image or video.
        output_dir (str): Directory to save the results.
    """
    print(f"Loading model from: {model_path}")
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return
        
    model = YOLO(model_path)
    
    print(f"Running inference on: {source_path}")
    if not os.path.exists(source_path):
        print(f"Error: Source file not found at {source_path}")
        return

    results = model.predict(
        source=source_path,
        save=True,
        project=output_dir,
        name="inference_results",
        exist_ok=True 
    )
    
    
    if results and hasattr(results, 'save_dir'):
        print(f"Inference complete. Results saved to: {results.save_dir}")
    else:
        print(f"Inference complete. Check the '{os.path.join(output_dir, 'inference_results')}' directory for output.")


def main():
    parser = argparse.ArgumentParser(description="Pothole Detection Inference Script")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the trained YOLOv8 model file (e.g., runs/detect/train/weights/best.pt)."
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to the input image or video file for pothole detection."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory where the output with detections will be saved."
    )
    args = parser.parse_args()

    run_inference(args.model, args.source, args.output_dir)

if __name__ == '__main__':
    main()