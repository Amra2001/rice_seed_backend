# app_offline.py
import os
import cv2
import joblib
import json
import argparse
import numpy as np
from PIL import Image
import onnxruntime as ort
from ultralytics import YOLO

# -------------------------
# Settings and paths (update if you move files)
# -------------------------
ROOT = os.path.abspath(os.path.dirname(__file__))
MODELS_DIR = ROOT  # your .onnx files are in project root; change if different
SAVE_MASK_FOLDER = os.path.join(ROOT, "processed_masks")
UPLOAD_FOLDER = os.path.join(ROOT, "uploads")
CROP_FOLDER = os.path.join(ROOT, "crops")
LOW_CONF_FOLDER = os.path.join(ROOT, "low_conf_seeds")
RESULTS_FOLDER = os.path.join(ROOT, "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CROP_FOLDER, exist_ok=True)
os.makedirs(LOW_CONF_FOLDER, exist_ok=True)
os.makedirs(SAVE_MASK_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

CLASS_NAMES = ['ADT-51', 'ADT-52', 'ADT-53']
IMAGE_SIZE = (256, 256)
UNET_INPUT_SIZE = (320, 320)

# ONNX model filenames (you said these exist)
YOLO_ONNX = os.path.join(MODELS_DIR, "yolo.onnx")
YOLO_EXTRA_ONNX = os.path.join(MODELS_DIR, "yolo_extra.onnx") 
UNET_ONNX = os.path.join(MODELS_DIR, "unet.onnx")
EFFNET_ONNX = os.path.join(MODELS_DIR, "effnet_b0.onnx")
BINARY_ONNX = {
    "ADT-51": os.path.join(MODELS_DIR, "binary_ADT-51.onnx"),
    "ADT-52": os.path.join(MODELS_DIR, "binary_ADT-52.onnx"),
    "ADT-53": os.path.join(MODELS_DIR, "binary_ADT-53.onnx"),
}

# .pkl files (keep as-is)
MAIN_ENSEMBLE_PATH = os.path.join(ROOT, "ensemble_main_v2.pkl")
SCALER_PATH = os.path.join(ROOT, "scaler_main_v2.pkl")
PCA_PATH = os.path.join(ROOT, "pca_main_v2.pkl")
BINARY_PKLS = {
    cname: {
        "manual": os.path.join(ROOT, f"SAVE/binary_{cname}_manual_ensemble.pkl"),
        "scaler": os.path.join(ROOT, f"SAVE/binary_{cname}_scaler.pkl"),
        "pca": os.path.join(ROOT, f"SAVE/binary_{cname}_pca.pkl"),
    } for cname in CLASS_NAMES
}

# -------------------------
# In-memory low-conf storage (replaces low_conf_storage in server)
# -------------------------
low_conf_storage = {}

# -------------------------
# Load ONNX sessions
# -------------------------
print("Loading ONNX sessions...")
# YOLO: using ultralytics loader (it can accept onnx path); fallback might be required if unsupported
try:
    yolo = YOLO(YOLO_ONNX)
    yolo_extra = YOLO(YOLO_EXTRA_ONNX)
    print("✅ YOLO main and extra models loaded successfully via ultralytics.")
except Exception as e:
    print("⚠️ Failed to load YOLO models:", e)
    yolo = None
    yolo_extra = None
# U-Net, EffNet, Binary sessions via onnxruntime
unet_sess = ort.InferenceSession(UNET_ONNX, providers=["CPUExecutionProvider"])
effnet_sess = ort.InferenceSession(EFFNET_ONNX, providers=["CPUExecutionProvider"])
binary_sess = {c: ort.InferenceSession(BINARY_ONNX[c], providers=["CPUExecutionProvider"]) for c in BINARY_ONNX}

# -------------------------
# Load sklearn pkls
# -------------------------
ensemble_main = joblib.load(MAIN_ENSEMBLE_PATH)
scaler_main = joblib.load(SCALER_PATH)
pca_main = joblib.load(PCA_PATH)

binary_pkls = {}
for cname in CLASS_NAMES:
    manual_ens = joblib.load(BINARY_PKLS[cname]["manual"])
    scaler_m = joblib.load(BINARY_PKLS[cname]["scaler"])
    pca_m = joblib.load(BINARY_PKLS[cname]["pca"])
    binary_pkls[cname] = {"manual": manual_ens, "scaler": scaler_m, "pca": pca_m}

print("All models & pkls loaded.")

# -------------------------
# Helpers: softmax & prepare inputs for sessions
# -------------------------
def softmax(x):
    x = np.array(x, dtype=np.float32)
    e = np.exp(x - np.max(x))
    return e / e.sum(axis=-1, keepdims=True)

def prepare_input_for_session(img_rgb, input_meta):
    """
    img_rgb: H,W,3 uint8 or float [0,1]
    input_meta: onnx input meta from session.get_inputs()[0]
    returns: input array matching expected shape and dtype
    """
    shape = input_meta.shape  # may contain None or dynamic dims
    # normalize / scale if necessary outside this function
    # We'll assume caller has normalized to float32 and attempted ImageNet norm when needed.
    # Detect NCHW vs NHWC from shape length & second dimension
    if len(shape) == 4:
        # common patterns: [1,3,H,W] -> NCHW ; [1,H,W,3] -> NHWC
        if shape[1] == 3 or (isinstance(shape[1], str) and shape[1].lower() == 'c'):
            # NCHW expected
            arr = np.transpose(img_rgb, (2,0,1))[np.newaxis, :].astype(np.float32)
        else:
            # assume NHWC
            arr = img_rgb[np.newaxis, :].astype(np.float32)
    else:
        # fallback
        arr = img_rgb[np.newaxis, :].astype(np.float32)
    return arr

# -------------------------
# U-Net ONNX predict helper
# -------------------------
def unet_predict_onnx(img_rgb):
    """
    img_rgb: H,W,3 uint8 (0-255)
    returns: binary mask (H,W) uint8 (0/255)
    """
    inp = cv2.resize(img_rgb, UNET_INPUT_SIZE)
    inp_f = inp.astype(np.float32) / 255.0  # scale
    input_meta = unet_sess.get_inputs()[0]
    # prepare input respecting layout
    arr = prepare_input_for_session(inp_f, input_meta)
    outputs = unet_sess.run(None, {input_meta.name: arr})
    mask = np.squeeze(outputs[0])
    # If mask is multi-channel or logits, handle accordingly - assume single channel in [0,1]
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask_bin = (mask > 0.6).astype(np.uint8) * 255
    # resize back not necessary here; caller will resize to crop shape
    return mask_bin

# -------------------------
# EfficientNet feature extraction ONNX helper
# -------------------------
def extract_effnet_features_onnx(img_rgb):
    """
    img_rgb: H,W,3 uint8
    returns: 1D numpy feature vector
    """
    # resize + normalize (ImageNet mean/std)
    img = cv2.resize(img_rgb, (224,224)).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    input_meta = effnet_sess.get_inputs()[0]
    arr = prepare_input_for_session(img, input_meta)
    outputs = effnet_sess.run(None, {input_meta.name: arr})
    feat = outputs[0][0]
    return feat

# -------------------------
# Binary CNN ONNX predict helper
# -------------------------
def binary_predict_onnx(img_rgb, cname):
    """
    img_rgb: H,W,3 uint8
    returns: probability for positive class (float)
    """
    img = cv2.resize(img_rgb, (224,224)).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    sess = binary_sess[cname]
    input_meta = sess.get_inputs()[0]
    arr = prepare_input_for_session(img, input_meta)
    outputs = sess.run(None, {input_meta.name: arr})
    logits = outputs[0][0]
    probs = softmax(logits)
    # assume positive class is index 1
    return float(probs[1])

# -------------------------
# YOLO detect wrapper (uses ultralytics YOLO object if available)
# -------------------------
def yolo_detect(img_path, conf_threshold=0.2, min_box_area=10, draw_boxes=True, iou_thresh=0.3, augment=True):
    """
    Returns: cropped_seeds (list of HxWx3 numpy arrays in RGB), bboxes (list of x1,y1,x2,y2), output_img (BGR)
    """
    img_orig_bgr = cv2.imread(img_path)
    if img_orig_bgr is None:
        print("Image not found:", img_path)
        return [], [], None
    img_rgb = cv2.cvtColor(img_orig_bgr, cv2.COLOR_BGR2RGB)
    output_img = img_orig_bgr.copy()
    cropped_seeds = []
    bboxes = []

    if yolo is None:
        raise RuntimeError("YOLO is not loaded (ultralytics could not load ONNX). Please ensure YOLO is available.")
    results = yolo.predict(source=img_path, conf=conf_threshold, iou=iou_thresh, imgsz=640, max_det=500, augment=augment, verbose=False)
    if len(results) == 0 or len(results[0].boxes) == 0:
        return [], [], output_img

    boxes = results[0].boxes.xyxy.cpu().numpy()
    keep_boxes = []
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        if (x2-x1)*(y2-y1) < min_box_area:
            continue
        keep = True
        for kb in keep_boxes:
            # compute IoU
            xa = max(kb[0], x1)
            ya = max(kb[1], y1)
            xb = min(kb[2], x2)
            yb = min(kb[3], y2)
            inter = max(0, xb-xa) * max(0, yb-ya)
            areaA = (kb[2]-kb[0])*(kb[3]-kb[1])
            areaB = (x2-x1)*(y2-y1)
            denom = (areaA + areaB - inter + 1e-6)
            iouv = inter / denom
            if iouv > iou_thresh:
                keep = False
                break
        if keep:
            keep_boxes.append((x1,y1,x2,y2))
            crop = img_rgb[y1:y2, x1:x2]
            cropped_seeds.append(crop)
            bboxes.append((x1,y1,x2,y2))
            if draw_boxes:
                cv2.rectangle(output_img, (x1,y1), (x2,y2), (0,255,0), 2)

    return cropped_seeds, bboxes, output_img

# -------------------------
# Manual features (same as your code)
# -------------------------
def lbp_feature(gray):
    lbp = np.zeros_like(gray)
    h, w = gray.shape
    for i in range(1, h-1):
        for j in range(1, w-1):
            center = gray[i, j]
            binary = [
                1 if gray[i-1, j-1] >= center else 0,
                1 if gray[i-1, j] >= center else 0,
                1 if gray[i-1, j+1] >= center else 0,
                1 if gray[i, j+1] >= center else 0,
                1 if gray[i+1, j+1] >= center else 0,
                1 if gray[i+1, j] >= center else 0,
                1 if gray[i+1, j-1] >= center else 0,
                1 if gray[i, j-1] >= center else 0
            ]
            lbp[i, j] = sum([b << k for k, b in enumerate(binary)])
    return np.mean(lbp)

def extract_manual_features_from_array(img_rgb):
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    img_gray = cv2.resize(img_gray, IMAGE_SIZE)
    mean_intensity = np.mean(img_gray)
    std_intensity = np.std(img_gray)
    edges = cv2.Canny(img_gray, 100, 200)
    edge_density = np.sum(edges > 0) / (IMAGE_SIZE[0] * IMAGE_SIZE[1])
    _, thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest) / (IMAGE_SIZE[0]*IMAGE_SIZE[1])
        perimeter = cv2.arcLength(largest, True) / (2*IMAGE_SIZE[0]+2*IMAGE_SIZE[1])
        x, y, w, h = cv2.boundingRect(largest)
        aspect_ratio = w/h if h != 0 else 0
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area/(IMAGE_SIZE[0]*IMAGE_SIZE[1])) if hull_area != 0 else 0
    else:
        area = perimeter = aspect_ratio = solidity = 0
    texture_var = np.var(img_gray)
    lbp_mean = lbp_feature(img_gray)
    return [mean_intensity, std_intensity, edge_density, area, perimeter, aspect_ratio, solidity, texture_var, lbp_mean]

# -------------------------
# Core predict (local function, replaces /predict)
# -------------------------
def predict_local(image_path, save_final=True):
    """
    Run the full multi-seed pipeline on a single image file.
    - Saves crops to CROP_FOLDER
    - Saves low-conf crops to LOW_CONF_FOLDER
    - Saves final annotated image to RESULTS_FOLDER/multi_seed_result.jpg
    - Populates low_conf_storage[basename] for later extra-image fusion
    """
    fname = os.path.basename(image_path)
    cropped_seeds, bboxes, output_img = yolo_detect(image_path, conf_threshold=0.2, iou_thresh=0.2)
    if len(cropped_seeds) == 0:
        print("No seeds detected.")
        return None

    predictions = []
    low_conf = []

    for idx, crop_img in enumerate(cropped_seeds):
        # U-Net mask refinement
        mask_input = cv2.resize(crop_img, UNET_INPUT_SIZE)
        mask_bin = unet_predict_onnx(mask_input)  # binary mask 0/255 at UNET_INPUT_SIZE
        # resize mask back to crop shape
        mask_resized = cv2.resize(mask_bin, (crop_img.shape[1], crop_img.shape[0]), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.where(mask_resized > 0)
        if len(xs) > 0 and len(ys) > 0:
            x1c, x2c = xs.min(), xs.max()
            y1c, y2c = ys.min(), ys.max()
            crop_refined = crop_img[y1c:y2c, x1c:x2c]
            mask_refined = mask_resized[y1c:y2c, x1c:x2c]
        else:
            crop_refined = crop_img.copy()
            mask_refined = np.ones(crop_img.shape[:2], dtype=np.uint8) * 255

        # apply mask
        masked_img = cv2.bitwise_and(crop_refined, crop_refined, mask=mask_refined)

        # optional inside-crop YOLO (use yolo_extra if available)
        if yolo_extra is not None:
            try:
                yres = yolo_extra(masked_img)
                if len(yres[0].boxes) > 0:
                    boxes = yres[0].boxes.xyxy.cpu().numpy().astype(int)
                    h_c, w_c, _ = masked_img.shape
                    cx, cy = w_c/2, h_c/2
                    center_dist = [((x1+x2)/2 - cx)**2 + ((y1+y2)/2 - cy)**2 for x1,y1,x2,y2 in boxes]
                    best_idx = int(np.argmin(center_dist))
                    x1, y1, x2, y2 = boxes[best_idx]
                    masked_img = masked_img[y1:y2, x1:x2]
            except Exception:
                # ignore if ultralytics can't accept numpy image in this form
                pass

        # Main ensemble prediction
        cnn_feat = extract_effnet_features_onnx(masked_img)
        manual_feat = extract_manual_features_from_array(masked_img)
        fused_feat = np.hstack([cnn_feat, manual_feat])
        fused_scaled = scaler_main.transform([fused_feat])
        fused_pca = pca_main.transform(fused_scaled)
        main_proba = ensemble_main.predict_proba(fused_pca)[0]
        main_pred = int(np.argmax(main_proba))
        main_conf = float(main_proba[main_pred])
        low_confidence = main_conf < 0.55

        # Save crop
        crop_filename = f"{os.path.splitext(fname)[0]}_seed_{idx}.jpg"
        crop_path = os.path.join(CROP_FOLDER, crop_filename)
        cv2.imwrite(crop_path, cv2.cvtColor(masked_img, cv2.COLOR_RGB2BGR))

        # Save low-confidence crop for later extra-image upload
        seed_url = None
        if low_confidence:
            seed_path = os.path.join(LOW_CONF_FOLDER, crop_filename)
            cv2.imwrite(seed_path, cv2.cvtColor(masked_img, cv2.COLOR_RGB2BGR))
            low_conf.append({
                "seed_index": idx,
                "pred_class": CLASS_NAMES[main_pred],
                "confidence": main_conf,
                "bbox": bboxes[idx],
                "seed_image_path": seed_path
            })

        # Draw labels on output image
        x1, y1, x2, y2 = bboxes[idx]
        box_color = (0, 0, 255) if low_confidence else (0, 255, 0)
        label = f"{CLASS_NAMES[main_pred]} {main_conf:.2f}" + (" (Low)" if low_confidence else "")
        cv2.rectangle(output_img, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(output_img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

        predictions.append({
            "seed_index": idx,
            "pred_class": CLASS_NAMES[main_pred],
            "confidence": main_conf,
            "low_confidence": low_confidence,
            "crop_path": crop_path,
            "bbox": bboxes[idx]
        })

    # save final annotated image
    final_out = os.path.join(RESULTS_FOLDER, "multi_seed_result.jpg")
    cv2.imwrite(final_out, output_img)

    # store for later extra-image fusion
    low_conf_storage[fname] = {
        "predictions": predictions,
        "low_conf": low_conf,
        "image_path": image_path,
        "bboxes": bboxes
    }

    print("Prediction done. Results saved to:", final_out)
    return {"predictions": predictions, "low_conf": low_conf, "final_image": final_out}

# -------------------------
# Extra-image fusion (replaces /upload_extra_images)
# -------------------------
def upload_extra_images_local(main_image_filename, seed_index, extra_image_paths):
    """
    main_image_filename: basename used as key in low_conf_storage (extracted from predict_local)
    seed_index: integer index
    extra_image_paths: list of 3 local file paths for extra images
    """
    if main_image_filename not in low_conf_storage:
        raise ValueError("No low-confidence entry for image: " + main_image_filename)
    if len(extra_image_paths) != 3:
        raise ValueError("Exactly 3 extra images required.")

    extra_imgs = []
    for p in extra_image_paths:
        img = cv2.imread(p)
        if img is None:
            raise ValueError("Extra image not found: " + p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        extra_imgs.append(img)

    votes_probs = np.zeros(len(CLASS_NAMES))
    for cname_idx, cname in enumerate(CLASS_NAMES):
        pk = binary_pkls[cname]
        probs_cls = []
        for img in extra_imgs:
            # CNN prob via ONNX
            prob_cnn = binary_predict_onnx(img, cname)
            # manual features prob via sklearn pkls
            feat_manual = np.array(extract_manual_features_from_array(img)).reshape(1, -1)
            expected_len = pk["scaler"].n_features_in_
            if feat_manual.shape[1] < expected_len:
                feat_manual = np.pad(feat_manual, ((0,0),(0, expected_len - feat_manual.shape[1])), 'constant')
            elif feat_manual.shape[1] > expected_len:
                feat_manual = feat_manual[:, :expected_len]
            feat_scaled = pk["scaler"].transform(feat_manual)
            feat_pca = pk["pca"].transform(feat_scaled)
            prob_manual = pk["manual"].predict_proba(feat_pca)[0][1]
            probs_cls.append((prob_cnn + prob_manual) / 2.0)
        votes_probs[cname_idx] = np.mean(probs_cls)

    fused_pred = int(np.argmax(votes_probs))
    fused_conf = float(np.max(votes_probs))
    final_class = CLASS_NAMES[fused_pred]

    # update stored predictions
    orig = low_conf_storage[main_image_filename]["predictions"]
    bbox = orig[seed_index]["bbox"]
    orig[seed_index] = {"pred_class": final_class, "confidence": fused_conf, "bbox": bbox}

    # redraw final image labels
    orig_img_path = low_conf_storage[main_image_filename]["image_path"]
    img_orig_bgr = cv2.imread(orig_img_path)
    if img_orig_bgr is None:
        raise ValueError("Original image not found: " + orig_img_path)
    img_orig = cv2.cvtColor(img_orig_bgr, cv2.COLOR_BGR2RGB)

    for pred in orig:
        x1, y1, x2, y2 = pred["bbox"]
        label = f"{pred['pred_class']} {pred['confidence']:.2f}"
        cv2.putText(img_orig, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        cv2.rectangle(img_orig, (x1,y1),(x2,y2),(0,255,0), 2)

    final_out = os.path.join(RESULTS_FOLDER, "multi_seed_result.jpg")
    cv2.imwrite(final_out, cv2.cvtColor(img_orig, cv2.COLOR_RGB2BGR))
    print("Extra-image fusion complete. Updated image saved to:", final_out)
    return {"final_class": final_class, "final_confidence": fused_conf, "final_image": final_out}

# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Offline seed classifier (ONNX-backed).")
    sub = parser.add_subparsers(dest="cmd")

    p1 = sub.add_parser("predict", help="Run full pipeline on an image")
    p1.add_argument("--image", "-i", required=True, help="Path to input image")

    p2 = sub.add_parser("upload_extra", help="Run extra-image fusion for a low-confidence seed")
    p2.add_argument("--main_image", required=True, help="Basename of the main image file used in predict (e.g. img.jpg)")
    p2.add_argument("--seed_index", required=True, type=int, help="Index of seed to update")
    p2.add_argument("--files", nargs=3, required=True, help="Three extra image paths")

    args = parser.parse_args()
    if args.cmd == "predict":
        print("Running predict on:", args.image)
        res = predict_local(args.image)
        print(json.dumps(res, indent=2))
    elif args.cmd == "upload_extra":
        print("Running extra-image fusion for:", args.main_image)
        res = upload_extra_images_local(args.main_image, args.seed_index, args.files)
        print(json.dumps(res, indent=2))
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
