import glob
import os
import pandas as pd
import cv2
from colorama import Fore, Style, init
from ultralytics import YOLO
from model import preprocess_frame, evaluate_predictions
# Initialize colorama for colored console output
init(autoreset=True)

class GaugeTester:
    def __init__(self, ground_truth_map, output_dir="test_results"):
        """
        ground_truth_map: Dictionary keyed by filename.
                          Format: "filename.png": (real_bar, real_min, real_max)
        """
        self.ground_truth = ground_truth_map
        self.output_dir = output_dir
        self.results = []
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def run_test(self, image_folder, model_primary, model_secondary=None):
        """
        Iterates through images, runs prediction, and compares with ground truth.
        """
        print(f"{Fore.CYAN}=== Starting Accuracy Test ==={Style.RESET_ALL}")
        
        image_paths = glob.glob(os.path.join(image_folder, "*.*"))
        
        for img_path in image_paths:
            filename = os.path.basename(img_path)
            
            # Skip images not in our ground truth list
            if filename not in self.ground_truth:
                continue
                
            real_bar, real_min, real_max = self.ground_truth[filename]
            
            # 1. Load and Process Image
            frame = cv2.imread(img_path)
            if frame is None:
                print(f"{Fore.RED}Could not load {filename}{Style.RESET_ALL}")
                continue
            
            # Preprocess
            clean_frame, enhanced_frame = preprocess_frame(frame)
            
            # 2. Run Inference (YOLO)
            results = model_primary(enhanced_frame, verbose=False)[0].boxes
            alt_results = model_secondary(enhanced_frame, verbose=False)[0].boxes if model_secondary else []
            
            # 3. Evaluate Logic (Uses your latest robust functions)
            # Note: We pass a copy of the frame to avoid drawing on the original input yet
            debug_frame = clean_frame.copy()
            pred_bar, pred_min, pred_max = evaluate_predictions(debug_frame, results, alt_results)
            
            # 4. Calculate Errors
            passed = True
            error_msg = []
            
            # Check Scale (Min/Max)
            # We allow 0 tolerance for scale ends (usually integers)
            if pred_min != real_min or pred_max != real_max:
                passed = False
                error_msg.append(f"Scale Mismatch (Exp: {real_min}-{real_max}, Got: {pred_min}-{pred_max})")
            
            # Check Pressure (Bar)
            # We allow a small tolerance (e.g. +/- 1.0 bar or 2% of scale)
            bar_error = abs(pred_bar - real_bar) if pred_bar is not None else 999
            if bar_error > 1.0: # Tolerance threshold
                passed = False
                error_msg.append(f"Pressure Error {bar_error:.2f} (Exp: {real_bar}, Got: {pred_bar})")

            # 5. Log Result
            status = f"{Fore.GREEN}PASS" if passed else f"{Fore.RED}FAIL"
            print(f"[{status}{Style.RESET_ALL}] {filename.ljust(20)} | "
                  f"Bar: {str(pred_bar).ljust(5)} (Real: {real_bar}) | "
                  f"Scale: {pred_min}-{pred_max} (Real: {real_min}-{real_max})")
            
            if not passed:
                print(f"    {Fore.YELLOW}Reason: {', '.join(error_msg)}{Style.RESET_ALL}")
                # Save visual debug image
                self.save_failure_image(debug_frame, filename, real_bar, real_min, real_max, pred_bar, pred_min, pred_max)

            # Store for Excel report
            self.results.append({
                "Filename": filename,
                "Status": "PASS" if passed else "FAIL",
                "Real Bar": real_bar,
                "Pred Bar": pred_bar,
                "Abs Error": bar_error if pred_bar else None,
                "Real Scale": f"{real_min}-{real_max}",
                "Pred Scale": f"{pred_min}-{pred_max}"
            })

        self.generate_report()

    def save_failure_image(self, frame, filename, r_bar, r_min, r_max, p_bar, p_min, p_max):
        """Draws expected vs actual values on the image and saves it."""
        h, w = frame.shape[:2]
        
        # Draw a red border
        cv2.rectangle(frame, (0,0), (w-1, h-1), (0,0,255), 10)
        
        # Text Overlay
        text = f"EXPECTED: {r_bar} ({r_min}-{r_max})"
        text2 = f"GOT: {p_bar} ({p_min}-{p_max})"
        
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, text2, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        
        save_path = os.path.join(self.output_dir, f"FAIL_{filename}")
        cv2.imwrite(save_path, frame)

    def generate_report(self):
        """Saves a summary Excel file."""
        if not self.results:
            print("No results to report.")
            return

        df = pd.DataFrame(self.results)
        
        # Calculate aggregate metrics
        total = len(df)
        passed = len(df[df['Status'] == 'PASS'])
        accuracy = (passed / total) * 100
        mean_error = df['Abs Error'].mean()
        
        print(f"\n{Fore.CYAN}=== Test Summary ==={Style.RESET_ALL}")
        print(f"Total Images: {total}")
        print(f"Passed:       {passed}")
        print(f"Accuracy:     {accuracy:.1f}%")
        print(f"Mean Error:   {mean_error:.3f}")
        
        report_path = os.path.join(self.output_dir, "accuracy_report.xlsx")
        df.to_excel(report_path, index=False)
        print(f"Detailed report saved to: {report_path}")

# 1. Define your Ground Truth (Real values for your test images)
# Format: "filename": (Pressure, Min, Max)
GROUND_TRUTH = {
    "image_a1e27a.png": (37.5, 0, 60),  # Replace with actual values looking at the image
    "image_a23911.png": (2.5, 0, 60),
    "image_ac3d1d.png": (0.25, 0, 2.5),
    # ... add all your images here
}

# 2. Load your Models (assuming YOLO is initialized)
# model = YOLO("weights/best.pt") 

# 3. Run the Test
script_dir = os.path.dirname(os.path.realpath(__file__))
tester = GaugeTester(GROUND_TRUTH)
tester.run_test(
    image_folder="resources/images/uploads/all",
    model_primary=YOLO(os.path.join(script_dir, "resources", "models", "best-kaggle-1.2k.pt")),
    model_secondary=YOLO(os.path.join(script_dir, "resources", "models", "best-kaggle-17k-v2.pt"))
)

        