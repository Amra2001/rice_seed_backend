import os
import cv2
import joblib
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from typing import List
from PIL import Image
import torch
from torchvision import transforms, models
from torch import nn
from torch.nn import functional as F
import tensorflow as tf
from tensorflow.keras import backend as K
from ultralytics import YOLO
# Base URL: will be replaced with Ngrok URL when running
BASE_URL = "https://khadijah-diploic-nonfacetiously.ngrok-free.dev"
# default for local testing


# -------------------------
# Settings and paths
# -------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ['ADT-51', 'ADT-52', 'ADT-53']
IMAGE_SIZE = (256, 256)
UNET_INPUT_SIZE = (320, 320)
SAVE_MASK_FOLDER = "processed_masks"

os.makedirs("uploads", exist_ok=True)
os.makedirs("low_conf_seeds", exist_ok=True)
os.makedirs(SAVE_MASK_FOLDER, exist_ok=True)

YOLO_MODEL = r"runs/detect/fine_tune_overlapping_seeds/weights/best.pt"
YOLO_EXTRA_MODEL = r"yolov8n.pt"
UNET_MODEL = "unet_finetuned_test.h5"
MAIN_ENSEMBLE_PATH = "ensemble_main_v2.pkl"
SCALER_PATH = "scaler_main_v2.pkl"
PCA_PATH = "pca_main_v2.pkl"

# Binary model paths
BINARY_PATHS = {
    cname: {
        "cnn": f"SAVE/binary_{cname}_binary_cnn.pth",
        "manual": f"SAVE/binary_{cname}_manual_ensemble.pkl",
        "scaler": f"SAVE/binary_{cname}_scaler.pkl",
        "pca": f"SAVE/binary_{cname}_pca.pkl"
    } for cname in CLASS_NAMES
}

# -------------------------
# Load models
# -------------------------
yolo = YOLO(YOLO_MODEL)
yolo_extra = YOLO(YOLO_EXTRA_MODEL)

def dice_loss(y_true, y_pred, smooth=1):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

unet = tf.keras.models.load_model(UNET_MODEL, custom_objects={'dice_loss': dice_loss})
ensemble_main = joblib.load(MAIN_ENSEMBLE_PATH)
scaler = joblib.load(SCALER_PATH)
pca = joblib.load(PCA_PATH)

# -------------------------
# Binary CNN class

# -------------------------
class BinaryB1(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.IMAGENET1K_V1)
        in_features = self.base.classifier[1].in_features
        self.base.classifier[1] = nn.Linear(in_features, 2)

    def forward(self, x):
        return self.base(x)

# Load binary classifiers
binary_classifiers = {}
for cname in CLASS_NAMES:
    cnn_model = BinaryB1().to(DEVICE)
    cnn_model.load_state_dict(torch.load(BINARY_PATHS[cname]["cnn"], map_location=DEVICE))
    cnn_model.eval()
    manual_ens = joblib.load(BINARY_PATHS[cname]["manual"])
    scaler_m = joblib.load(BINARY_PATHS[cname]["scaler"])
    pca_m = joblib.load(BINARY_PATHS[cname]["pca"])
    binary_classifiers[cname] = (cnn_model, manual_ens, scaler_m, pca_m)

# -------------------------
# EfficientNet-B0 features
# -------------------------
def get_effnet_b0():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.eval()
    model.classifier = nn.Identity()
    return model.to(DEVICE)

effnet_model = get_effnet_b0()
val_transform_rgb = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def extract_effnet_features_from_array(img_rgb):
    img = Image.fromarray(img_rgb)
    img_tensor = val_transform_rgb(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feats = effnet_model.features(img_tensor)
        feats = F.adaptive_avg_pool2d(feats, 1).reshape(feats.size(0), -1)
    return feats.cpu().numpy()[0]

# -------------------------
# Manual features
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
# YOLO detection
# -------------------------
def yolo_detect(img_path, conf_threshold=0.2, min_box_area=10, draw_boxes=True, iou_thresh=0.3, augment=True):
    def iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB-xA) * max(0, yB-yA)
        boxAArea = max(0, boxA[2]-boxA[0]) * max(0, boxA[3]-boxA[1])
        boxBArea = max(0, boxB[2]-boxB[0]) * max(0, boxB[3]-boxB[1])
        return interArea / (boxAArea + boxBArea - interArea + 1e-6)

    img_orig = cv2.imread(img_path)
    if img_orig is None:
        print(f"⚠️ Image not found: {img_path}")
        return [], [], None
    img_rgb = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
    output_img = img_orig.copy()
    cropped_seeds, bboxes = [], []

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
            if iou(kb, (x1, y1, x2, y2)) > iou_thresh:
                keep = False
                break
        if keep:
            keep_boxes.append((x1, y1, x2, y2))
            crop = img_rgb[y1:y2, x1:x2]
            cropped_seeds.append(crop)
            bboxes.append((x1, y1, x2, y2))
            if draw_boxes:
                cv2.rectangle(output_img, (x1, y1), (x2, y2), (0,255,0), 2)

    return cropped_seeds, bboxes, output_img

# ===============================
# FastAPI App: Multi-shot Seed Prediction with Low-Confidence Handling
# ===============================
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from typing import List
import os
import cv2
import numpy as np
from PIL import Image
import torch

app = FastAPI(title="Rice Seed Multi-Shot Classification API")

SAVE_MASK_FOLDER = "results"
CROP_FOLDER = "crops"
UPLOAD_FOLDER = "uploads"
LOW_CONF_FOLDER = "low_conf_seeds"
os.makedirs(SAVE_MASK_FOLDER, exist_ok=True)
os.makedirs(CROP_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(LOW_CONF_FOLDER, exist_ok=True)

# -----------------------------
# Low-confidence storage
# -----------------------------
low_conf_storage = {}

# -----------------------------
# Health check
# -----------------------------
@app.get("/health")
async def health_check():
    return {"status": "ok"}

# -----------------------------
# Serve cropped seed images
# -----------------------------
@app.get("/get_crop_image")
async def get_crop_image(filename: str):
    path = os.path.join(CROP_FOLDER, filename)
    if os.path.exists(path):
        return FileResponse(path)
    return JSONResponse({"status": "error", "message": "Crop image not found."}, status_code=404)

# -----------------------------
# Serve low-confidence seed crop
# -----------------------------
@app.get("/get_low_conf_seed")
async def get_low_conf_seed(filename: str):
    path = os.path.join(LOW_CONF_FOLDER, filename)
    if os.path.exists(path):
        return FileResponse(path, media_type="image/jpeg")
    return JSONResponse({"error":"File not found"}, status_code=404)

# -----------------------------
# Serve final annotated image
# -----------------------------
@app.get("/get_final_image")
async def get_final_image():
    path = os.path.join(SAVE_MASK_FOLDER, "multi_seed_result.jpg")
    if os.path.exists(path):
        return FileResponse(path)
    return JSONResponse({"status": "error", "message": "Final image not found."}, status_code=404)

# ===============================
@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    img_path = os.path.join(UPLOAD_FOLDER, image.filename)
    with open(img_path, "wb") as f:
        f.write(await image.read())

    cropped_seeds, bboxes, output_img = yolo_detect(img_path, conf_threshold=0.2, iou_thresh=0.2)
    if len(cropped_seeds) == 0:
        return {"status": "error", "message": "No seeds detected."}

    predictions = []
    low_conf = []

    for idx, crop_img in enumerate(cropped_seeds):
        # --- U-Net Mask Refinement ---
        mask_input = cv2.resize(crop_img, UNET_INPUT_SIZE)
        mask_input = np.expand_dims(mask_input.astype(np.float32)/255.0, axis=0)
        mask_pred = unet.predict(mask_input)[0]
        mask_pred = np.squeeze(mask_pred)
        mask = (mask_pred > 0.6).astype(np.uint8) * 255

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            mask_clean = np.zeros_like(mask)
            cv2.drawContours(mask_clean, [largest], -1, 255, -1)
            mask_clean_resized = cv2.resize(mask_clean, (crop_img.shape[1], crop_img.shape[0]), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.where(mask_clean_resized > 0)
            if len(xs) > 0 and len(ys) > 0:
                x1_crop, x2_crop = xs.min(), xs.max()
                y1_crop, y2_crop = ys.min(), ys.max()
                crop_refined = crop_img[y1_crop:y2_crop, x1_crop:x2_crop]
                mask_refined = mask_clean_resized[y1_crop:y2_crop, x1_crop:x2_crop]
            else:
                crop_refined, mask_refined = crop_img.copy(), mask_clean_resized.copy()
        else:
            crop_refined, mask_refined = crop_img.copy(), np.ones(crop_img.shape[:2], dtype=np.uint8) * 255

        masked_img = cv2.bitwise_and(crop_refined, crop_refined, mask=mask_refined)

        # --- Optional secondary YOLO inside crop ---
        yolo_res = yolo_extra(masked_img)
        if len(yolo_res[0].boxes) > 0:
            boxes = yolo_res[0].boxes.xyxy.cpu().numpy().astype(int)
            h_c, w_c, _ = masked_img.shape
            cx, cy = w_c/2, h_c/2
            center_dist = [((x1+x2)/2 - cx)**2 + ((y1+y2)/2 - cy)**2 for x1,y1,x2,y2 in boxes]
            best_idx = int(np.argmin(center_dist))
            x1, y1, x2, y2 = boxes[best_idx]
            masked_img = masked_img[y1:y2, x1:x2]

        # --- Main Ensemble Prediction ---
        cnn_feat = extract_effnet_features_from_array(masked_img)
        manual_feat = extract_manual_features_from_array(masked_img)
        fused_feat = np.hstack([cnn_feat, manual_feat])
        fused_feat_scaled = scaler.transform([fused_feat])
        fused_feat_pca = pca.transform(fused_feat_scaled)
        main_pred_proba = ensemble_main.predict_proba(fused_feat_pca)[0]
        main_pred = int(np.argmax(main_pred_proba))
        main_conf = float(main_pred_proba[main_pred])
        low_confidence = main_conf < 0.55

        # --- Save crop ---
        crop_filename = f"{os.path.splitext(image.filename)[0]}_seed_{idx}.jpg"
        crop_path = os.path.join(CROP_FOLDER, crop_filename)
        cv2.imwrite(crop_path, cv2.cvtColor(masked_img, cv2.COLOR_RGB2BGR))

# --- Save low-confidence seed for extra images ---
        seed_url = None
        if low_confidence:
            seed_filename = f"{os.path.splitext(image.filename)[0]}_seed_{idx}.jpg"
            seed_path = os.path.join(LOW_CONF_FOLDER, seed_filename)
            cv2.imwrite(seed_path, cv2.cvtColor(masked_img, cv2.COLOR_RGB2BGR))
    
    # ✅ Properly assign the URL here
            seed_url = f"{BASE_URL}/get_low_conf_seed?filename={seed_filename}"

            low_conf.append({
                "seed_index": idx,
                "pred_class": CLASS_NAMES[main_pred],
                "confidence": main_conf,
                "bbox": bboxes[idx],
                "seed_image_url": seed_url
            })


        # --- Draw label for all seeds ---
        x1, y1, x2, y2 = bboxes[idx]
        box_color = (0, 0, 255) if low_confidence else (0, 255, 0)
        label_color = box_color
        label = f"{CLASS_NAMES[main_pred]} {main_conf:.2f}" + (" (Low)" if low_confidence else "")
        cv2.rectangle(output_img, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(output_img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2)

        predictions.append({
            "seed_index": idx,
            "pred_class": CLASS_NAMES[main_pred],
            "confidence": main_conf,
            "low_confidence": low_confidence,
            "message": (
                "Low confidence (<55%). Please upload extra images using /upload_extra_images."
                if low_confidence else "High confidence"
            ),
            "crop_image_url": f"{BASE_URL}/get_crop_image?filename={crop_filename}",
            "bbox": bboxes[idx]
        })

    # --- Save final annotated image ---
    final_path = os.path.join(SAVE_MASK_FOLDER, "multi_seed_result.jpg")
    cv2.imwrite(final_path, output_img)

    # --- Store low-confidence seeds for future fusion ---
    low_conf_storage[image.filename] = {
        "predictions": predictions,
        "low_conf": low_conf,
        "image_path": img_path,
        "bboxes": bboxes
    }

    return {
        "status": "success",
        "predictions": predictions,          # all seeds now included
        "low_confidence_seeds": low_conf,    # still separate for extra-image handling
        "updated_image_url": f"{BASE_URL}/get_final_image"
    }

# -------------------------
# Low-confidence seed retrieval
# -------------------------
@app.get("/get_low_conf_seed")
async def get_low_conf_seed(filename: str):
    path = os.path.join("low_conf_seeds", filename)
    if not os.path.exists(path):
        return JSONResponse({"error":"File not found"}, status_code=404)
    return FileResponse(path, media_type="image/jpeg")

# -------------------------
# Upload extra images
# -------------------------
@app.post("/upload_extra_images")
async def upload_extra_images(seed_index: int = Form(...), main_image: str = Form(...), files: List[UploadFile] = File(...)):
    if main_image not in low_conf_storage:
        return JSONResponse({"error": "No low-confidence seeds found for this image"}, status_code=400)
    if len(files) != 3:
        return JSONResponse({"error": "Please upload exactly 3 extra images"}, status_code=400)

    extra_imgs = []
    for f in files:
        path = os.path.join("uploads", f.filename)
        with open(path, "wb") as out:
            out.write(await f.read())
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        extra_imgs.append(img)

    votes_probs = np.zeros(len(CLASS_NAMES))
    for cname_idx, cname in enumerate(CLASS_NAMES):
        cnn_model_bin, manual_ens_bin, scaler_m_bin, pca_m_bin = binary_classifiers[cname]
        probs_cls = []
        for img in extra_imgs:
            im_tensor = val_transform_rgb(Image.fromarray(img)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                output = cnn_model_bin(im_tensor)
                prob_cnn = torch.softmax(output, dim=1)[0,1].item()
            feat_manual = np.array(extract_manual_features_from_array(img)).reshape(1,-1)
            expected_len_m = scaler_m_bin.n_features_in_
            if feat_manual.shape[1] < expected_len_m:
                feat_manual = np.pad(feat_manual, ((0,0),(0, expected_len_m - feat_manual.shape[1])), 'constant')
            elif feat_manual.shape[1] > expected_len_m:
                feat_manual = feat_manual[:, :expected_len_m]
            feat_manual_scaled = scaler_m_bin.transform(feat_manual)
            feat_manual_pca = pca_m_bin.transform(feat_manual_scaled)
            prob_manual = manual_ens_bin.predict_proba(feat_manual_pca)[0][1]
            probs_cls.append((prob_cnn + prob_manual)/2)
        votes_probs[cname_idx] = np.mean(probs_cls)

    fused_pred = int(np.argmax(votes_probs))
    fused_conf = float(np.max(votes_probs))
    final_class = CLASS_NAMES[fused_pred]

    orig_preds = low_conf_storage[main_image]["predictions"]
    bbox = orig_preds[seed_index]["bbox"]
    orig_preds[seed_index] = {"pred_class": final_class, "confidence": fused_conf, "bbox": bbox}

    img_orig = cv2.imread(low_conf_storage[main_image]["image_path"])
    img_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
    for pred in orig_preds:
        x1, y1, x2, y2 = pred["bbox"]
        label = f"{pred['pred_class']} {pred['confidence']:.2f}"
        cv2.putText(img_orig, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255),2)
        cv2.rectangle(img_orig, (x1,y1),(x2,y2),(0,255,0),2)

    final_path = os.path.join(SAVE_MASK_FOLDER, "multi_seed_result.jpg")
    cv2.imwrite(final_path, img_orig)

    return {
        "status": "updated",
        "seed_index": seed_index,
        "final_class": final_class,
        "final_confidence": fused_conf,
        "final_image_url": f"{BASE_URL}/get_final_image"
    }

# -------------------------
# Final annotated image
# -------------------------
@app.get("/get_final_image")
async def get_final_image():
    result_path = os.path.join(SAVE_MASK_FOLDER, "multi_seed_result.jpg")
    if not os.path.exists(result_path):
        return JSONResponse({"error": "No result image found"}, status_code=404)
    return FileResponse(result_path, media_type="image/jpeg")

# -------------------------
# Run app
# -------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)