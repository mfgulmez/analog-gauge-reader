import cv2
import numpy as np
import math
import easyocr
import logging

# Setup a logger for the model module
logger = logging.getLogger("GaugeModel")

reader = easyocr.Reader(['en'], gpu=True)

# --- UNIFIED COLOR MAP (BGR Format) ---
COLORS = {
    'plate': (192, 192, 192), # Gray
    'base':  (255, 0, 255),   # Magenta
    'tip':   (0, 0, 255),     # Red
    'min':   (255, 255, 0),   # Cyan
    'max':   (0, 255, 0),     # Green
    'ocr':   (0, 165, 255)    # Orange
}

def resize_frame(frame, target_size):
    height, width = frame.shape[:2]
    scale = min(target_size[0] / width, target_size[1] / height)
    new_width = int(width * scale)
    new_height = int(height * scale)
    resized_frame = cv2.resize(frame, (new_width, new_height))
    return resized_frame, new_width, new_height

def padding_frame(frame, target_size, new_width, new_height):
    pad_x = (target_size[0] - new_width) // 2
    pad_y = (target_size[1] - new_height) // 2
    padded = cv2.copyMakeBorder(
        frame,
        pad_y, pad_y, pad_x, pad_x,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )
    return padded

def dynamic_contrast(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return enhanced

def preprocess_frame(frame, target_size=(640, 640)):
    resized, new_width, new_height = resize_frame(frame, target_size)
    clean_padded = padding_frame(resized, target_size, new_width, new_height)
    enhanced_padded = dynamic_contrast(clean_padded)
    return clean_padded, enhanced_padded

def calculate_angle(point, base):
    angle_rad = np.arctan2(point[1] - base[1], point[0] - base[0])
    angle_rad -= np.pi / 2
    angle_deg = np.degrees(angle_rad)
    return (angle_deg + 360) % 360

def normalize_angle(angle, min_angle):
    diff = angle - min_angle
    if diff < 0:
        diff += 360
    return diff

def angle_to_pressure(angle, angleCover, ocrMin, ocrMax):
    pressure = (angle / angleCover) * (ocrMax - ocrMin) + ocrMin
    return pressure

def robust_linear_fit(x_points, y_points):
    n = len(x_points)
    if n < 2: return 0, 0

    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = x_points[j] - x_points[i]
            dy = y_points[j] - y_points[i]
            if abs(dx) > 5.0: 
                slopes.append(dy / dx)
    
    if not slopes: return np.polyfit(x_points, y_points, 1)

    median_slope = np.median(slopes)
    
    consistent_intercepts = []
    for x, y in zip(x_points, y_points):
        intercept = y - (median_slope * x)
        consistent_intercepts.append(intercept)
        
    median_intercept = np.median(consistent_intercepts)
    
    final_x = []
    final_y = []
    threshold = max(5.0, abs(median_slope) * 20)
    
    for x, y in zip(x_points, y_points):
        predicted_y = median_slope * x + median_intercept
        error = abs(y - predicted_y)
        if error < threshold:
            final_x.append(x)
            final_y.append(y)
    
    if len(final_x) < 2:
        return median_slope, median_intercept 
        
    return np.polyfit(final_x, final_y, 1)

def snap_to_standard_range(val, is_min=False, range_span=None):
    standard_mins = [-760, -100, -50, -30, -1.0, 0.0]
    standard_maxs = [0.6, 1.0, 1.6, 2.5, 3.0, 4.0, 6.0, 10, 16, 25, 40, 50, 60, 100, 160, 250, 300, 350, 400, 600, 700, 760, 800, 1000]

    if is_min and range_span and range_span > 90:
        if -1.0 in standard_mins: standard_mins.remove(-1.0)
        if -30 in standard_mins: standard_mins.remove(-30)

    target_list = standard_mins if is_min else standard_maxs
    
    closest = min(target_list, key=lambda x: abs(x - val))
    
    tolerance = 0.5
    if range_span:
        tolerance = max(0.5, 0.05 * range_span)
    elif not is_min:
         tolerance = val * 0.15 

    if abs(closest - val) < tolerance:
        return float(closest)
            
    return val

def midpoint_correction(min_marker_angle, max_marker_angle, number_angles, dominant_step):
    if not number_angles or len(number_angles) < 2:
        logger.warning("Correction: Insufficient OCR numbers (need >= 2) for regression.")
        min_val = number_angles[0][1] if number_angles else 0
        max_val = number_angles[-1][1] if number_angles else 0
        return (min_marker_angle, min_val), (max_marker_angle, max_val)

    temp_span = normalize_angle(max_marker_angle, min_marker_angle)
    temp_x_points = [normalize_angle(ang, min_marker_angle) for ang, val in number_angles]
    avg_angle = np.mean(temp_x_points)
    
    start_angle = min_marker_angle
    end_angle = max_marker_angle
    
    if avg_angle > temp_span:
        logger.info(f"Correction: Detected Reflex/CCW orientation. Swapping markers.")
        start_angle = max_marker_angle
        end_angle = min_marker_angle

    x_points = []
    y_points = []
    debug_regression_data = []

    for ang, val in number_angles:
        norm_ang = normalize_angle(ang, start_angle)
        if norm_ang > 355: continue 
        x_points.append(norm_ang)
        y_points.append(val)
        debug_regression_data.append(f"({norm_ang:.1f}°, {val})")

    logger.info(f"Correction: Regression Data (X=NormAngle, Y=Value): {debug_regression_data}")

    try:
        slope, intercept = robust_linear_fit(x_points, y_points)
        logger.info(f"Correction: Robust Fit -> Slope: {slope:.4f}, Intercept: {intercept:.2f}")
    except Exception as e:
        logger.error(f"Correction: Fit failed: {e}")
        return (start_angle, min(y_points)), (end_angle, max(y_points))

    predicted_start_val = intercept 
    final_span_angle = normalize_angle(end_angle, start_angle)
    predicted_end_val = slope * final_span_angle + intercept
    
    raw_range_span = abs(predicted_end_val - predicted_start_val)

    raw_min = min(predicted_start_val, predicted_end_val)
    raw_max = max(predicted_start_val, predicted_end_val)

    snapped_min = snap_to_standard_range(raw_min, is_min=True, range_span=raw_range_span)
    snapped_max = snap_to_standard_range(raw_max, is_min=False, range_span=raw_range_span)

    if predicted_start_val < predicted_end_val:
        final_start_val = snapped_min
        final_end_val = snapped_max
    else:
        final_start_val = snapped_max
        final_end_val = snapped_min

    logger.info(f"Correction: Extrapolated Range -> Start: {predicted_start_val:.2f} (Snapped: {final_start_val})")
    logger.info(f"Correction: Extrapolated Range -> End: {predicted_end_val:.2f} (Snapped: {final_end_val})")

    return (start_angle, final_start_val), (end_angle, final_end_val)

def draw_predictions(frame, visuals):
    for start, end, center, color, conf_text in visuals:
        cv2.rectangle(frame, start, end, color, 1)
        cv2.circle(frame, center, 1, color, -1)
        cv2.putText(frame, conf_text, (start[0], start[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)

def add_visual(start, end, center, color, confidence_text, visuals):
    visuals.append([start, end, center, color, confidence_text])

def extract_ocr(frame, x1, y1, x2, y2):
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0: return None
    
    scale_factor = 2
    roi = cv2.resize(roi, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
    
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    results = reader.readtext(binary, detail=0) 
    for text in results:
        text = text.replace(",", ".")
        trans_table = str.maketrans({ "~": "-", "\"": "-", "—": "-" })
        cleaned = text.translate(trans_table)
        cleaned = "".join([c for c in cleaned if c.isdigit() or c in ['.', '-']])
        try:
            val = float(cleaned)
            return val
        except ValueError:
            continue
    return None

def rectify_points(base_center, points_of_interest, ocr_centers):
    """
    Fits an ellipse to the OCR centers to estimate perspective distortion,
    then un-warps the 'points_of_interest' to a circular plane.
    """
    if len(ocr_centers) < 5:
        logger.info("Rectification: Skipping (insufficient OCR points for ellipse fit).")
        return points_of_interest

    try:
        pts_array = np.array(ocr_centers, dtype=np.float32)
        # Returns ((center_x, center_y), (width, height), angle)
        (ell_center, (w, h), angle) = cv2.fitEllipse(pts_array)
    except Exception as e:
        logger.warning(f"Rectification: Ellipse fit failed: {e}")
        return points_of_interest

    # Sanity Check 1: Center Alignment
    # If geometric center of text is far from needle pivot, the fit is bad.
    dist = np.linalg.norm(np.array(ell_center) - np.array(base_center))
    avg_radius = (w + h) / 4.0
    if avg_radius > 0 and (dist / avg_radius) > 0.25: # 10% tolerance
        logger.warning(f"Rectification: Aborted. Ellipse center {ell_center} too far from Base {base_center} (Dist/Rad={dist/avg_radius:.2f}).")
        return points_of_interest

    # Sanity Check 2: Aspect Ratio
    major_axis = max(w, h)
    minor_axis = min(w, h)
    if major_axis == 0: return points_of_interest
    
    aspect_ratio = minor_axis / major_axis
    
    # Lowered threshold to 0.75: Only correct if distortion is SEVERE.
    if aspect_ratio > 0.8: 
        logger.info(f"Rectification: Skipping (Gauge is mostly circular, AR={aspect_ratio:.2f}).")
        return points_of_interest

    logger.info(f"Rectification: Active. Correcting perspective (AR={aspect_ratio:.2f}, Angle={angle:.1f}).")

    theta = np.radians(angle)
    R = np.array([
        [np.cos(theta), np.sin(theta)],
        [-np.sin(theta), np.cos(theta)]
    ])
    
    scale_factor = major_axis / minor_axis
    S = np.array([
        [1.0, 0.0],
        [0.0, scale_factor] 
    ])
    
    corrected_points = []
    base_np = np.array(base_center, dtype=np.float32)

    for pt in points_of_interest:
        v = np.array(pt, dtype=np.float32) - base_np
        v_rot = R @ v
        v_scaled = S @ v_rot
        v_final = R.T @ v_scaled 
        pt_final = v_final + base_np
        corrected_points.append(tuple(pt_final))

    return corrected_points

def evaluate_predictions(frame, results, alt_results):
    detected_classes_main = [int(box.cls[0].item()) for box in results] if results else []
    detected_classes_alt = [int(box.cls[0].item()) for box in alt_results] if alt_results else []
    logger.info(f"DEBUG: Main Model Classes Found: {detected_classes_main}")
    logger.info(f"DEBUG: Alt Model Classes Found: {detected_classes_alt}")

    if not results and not alt_results:
        return (None, None, None)

    base_cands = []
    tip_cands = []
    min_cands = []
    max_cands = []
    
    plate_regions = []
    number_info = []
    visuals = []
    plate_bounds = None

    if results:
        for box in results:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            start, end = (x1, y1), (x2, y2)
            class_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            conf_text = f"{conf:.2f}"

            if class_id == 1: 
                plate_regions.append([start, end])
                add_visual(start, end, center, COLORS['plate'], conf_text, visuals)
            elif class_id == 5:
                tip_cands.append((conf, center))
                add_visual(start, end, center, COLORS['tip'], conf_text, visuals)
            elif class_id == 4:
                if conf > 0.4: 
                    val = extract_ocr(frame, x1, y1, x2, y2)
                    if val is not None:
                        number_info.append((center, val))
                        add_visual(start, end, center, COLORS['ocr'], str(val), visuals)

    if plate_regions:
        plate_bounds = plate_regions[0]

    if alt_results:
        for box in alt_results:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            start, end = (x1, y1), (x2, y2)
            class_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            conf_text = f"{conf:.2f}"

            if class_id == 0:
                if plate_bounds:
                    if (plate_bounds[0][0] <= center[0] <= plate_bounds[1][0] and 
                        plate_bounds[0][1] <= center[1] <= plate_bounds[1][1]):
                        base_cands.append((conf, center))
                        add_visual(start, end, center, COLORS['base'], conf_text, visuals)
                else:
                    base_cands.append((conf, center))
                    add_visual(start, end, center, COLORS['base'], conf_text, visuals)

            elif class_id == 1:
                max_cands.append((conf, center))
                add_visual(start, end, center, COLORS['max'], conf_text, visuals)
            
            elif class_id == 2:
                min_cands.append((conf, center))
                add_visual(start, end, center, COLORS['min'], conf_text, visuals)
            
            elif class_id == 3:
                if plate_bounds:
                     if (plate_bounds[0][0] <= center[0] <= plate_bounds[1][0] and 
                        plate_bounds[0][1] <= center[1] <= plate_bounds[1][1]):
                        tip_cands.append((conf, center))
                        add_visual(start, end, center, COLORS['tip'], conf_text, visuals)
                else:
                    tip_cands.append((conf, center))
                    add_visual(start, end, center, COLORS['tip'], conf_text, visuals)

    base = sorted(base_cands, key=lambda x: x[0], reverse=True)[0][1] if base_cands else None
    tip = sorted(tip_cands, key=lambda x: x[0], reverse=True)[0][1] if tip_cands else None

    if not base or not tip:
        draw_predictions(frame, visuals)
        return (None, None, None)
        
    if (not min_cands or not max_cands) and len(number_info) < 2:
        draw_predictions(frame, visuals)
        return (None, None, None)

    if min_cands:
        raw_min_center = sorted(min_cands, key=lambda x: x[0], reverse=True)[0][1]
    else:
        min_ocr = min(number_info, key=lambda x: x[1])
        raw_min_center = min_ocr[0]
        logger.info(f"Fallback: Used min number {min_ocr[1]} as start marker.")

    if max_cands:
        raw_max_center = sorted(max_cands, key=lambda x: x[0], reverse=True)[0][1]
    else:
        max_ocr = max(number_info, key=lambda x: x[1])
        raw_max_center = max_ocr[0]
        logger.info(f"Fallback: Used max number {max_ocr[1]} as end marker.")

    # --- RECTIFICATION ---
    ocr_centers = [pt for pt, val in number_info]
    points_to_fix = [raw_min_center, raw_max_center, tip] + ocr_centers
    
    corrected_points = rectify_points(base, points_to_fix, ocr_centers)
    
    corr_min_center = corrected_points[0]
    corr_max_center = corrected_points[1]
    corr_tip_center = corrected_points[2]
    
    corrected_ocr_points = corrected_points[3:]
    number_info_corrected = []
    for i, (old_pt, val) in enumerate(number_info):
        if i < len(corrected_ocr_points):
            number_info_corrected.append((corrected_ocr_points[i], val))
            
    # --- END RECTIFICATION ---

    angle_min = calculate_angle(corr_min_center, base)
    angle_max = calculate_angle(corr_max_center, base)
    angle_tip = calculate_angle(corr_tip_center, base)

    number_angles = [(calculate_angle(c, base), v) for c, v in number_info_corrected]
    number_angles.sort(key=lambda x: x[0])
    
    logger.info(f"Eval: OCR Sequence (Angle -> Value): {[f'({ang:.0f}°, {val})' for ang, val in number_angles]}")

    start_point, end_point = midpoint_correction(angle_min, angle_max, number_angles, None)
    
    corr_start_angle, corr_start_val = start_point
    corr_end_angle, corr_end_val = end_point

    angle_cover = normalize_angle(corr_end_angle, corr_start_angle)
    angle_tip_relative = normalize_angle(angle_tip, corr_start_angle)

    if angle_tip_relative > angle_cover:
        diff_to_start = (360 - angle_tip_relative)
        diff_to_end = (angle_tip_relative - angle_cover)
        if diff_to_start < diff_to_end:
             angle_tip_relative = -diff_to_start

    if corr_start_val is None or corr_end_val is None:
        bar_val = None
        logger.warning("Eval: Could not determine min/max values from OCR.")
    else:
        bar_val = angle_to_pressure(angle_tip_relative, angle_cover, corr_start_val, corr_end_val)
        logger.info(f"Eval: Calculated Bar: {bar_val:.2f}")

    if bar_val is not None:
        cv2.putText(frame, f"Bar: {bar_val:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Range: {corr_start_val:.0f}-{corr_end_val:.0f}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    draw_predictions(frame, visuals)
    return (bar_val, corr_start_val, corr_end_val)