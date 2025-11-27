from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from flask_cors import CORS
import os, cv2, numpy as np, tensorflow as tf, json, time

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
# Cloud par aksar folders temporary hote hain, isliye har bar check karna zaroori hai
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- Load class indices ----------------
# NOTE: Ensure 'models' folder is uploaded to GitHub/Cloud
CLASS_JSON = os.path.join("models", "class_indices.json")
if os.path.exists(CLASS_JSON):
    with open(CLASS_JSON, "r") as f:
        ci = json.load(f)
    class_names = [None]*(max(ci.values())+1)
    for k,v in ci.items():
        class_names[v] = k
else:
    class_names = ["Normal cases","Bengin cases","Malignant cases","Invalid Class"]

# Identify Normal & Invalid indices
NORMAL_IDX = next((i for i,n in enumerate(class_names) if "normal" in n.lower()), None)
INVALID_IDX = next((i for i,n in enumerate(class_names) if "invalid" in n.lower()), None)

# ---------------- Load TFLite models ----------------
clf_path = os.path.join("models", "classification_model.tflite")
clf_interpreter = tf.lite.Interpreter(model_path=clf_path)
clf_interpreter.allocate_tensors()
clf_input = clf_interpreter.get_input_details()
clf_output = clf_interpreter.get_output_details()
clf_h, clf_w = int(clf_input[0]['shape'][1]), int(clf_input[0]['shape'][2])

seg_path = os.path.join("models", "segmentation_model.tflite")
seg_interpreter = tf.lite.Interpreter(model_path=seg_path)
seg_interpreter.allocate_tensors()
seg_input = seg_interpreter.get_input_details()
seg_output = seg_interpreter.get_output_details()
seg_h, seg_w = int(seg_input[0]['shape'][1]), int(seg_input[0]['shape'][2])

def preprocess_image(img_bgr, size):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, size)
    img = img.astype(np.float32)/255.0
    return img

@app.route("/predict", methods=["POST"])
def predict():
    start_ts = time.time()
    if "image" not in request.files:
        return jsonify({"error":"No image uploaded"}),400

    file = request.files["image"]
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        return jsonify({"error":"Could not read image"}),400

    # ---------- Classification ----------
    img_clf = preprocess_image(img_bgr,(clf_w,clf_h))
    input_data = np.expand_dims(img_clf,0).astype(np.float32)
    clf_interpreter.set_tensor(clf_input[0]['index'], input_data)
    clf_interpreter.invoke()
    preds = clf_interpreter.get_tensor(clf_output[0]['index'])[0]

    if not np.isclose(np.sum(preds),1.0,atol=1e-3):
        preds = tf.nn.softmax(preds).numpy()

    pred_idx = int(np.argmax(preds))
    confidence = float(np.max(preds)*100.0)
    
    CONF_THRESH = 0.6
    if confidence/100.0 < CONF_THRESH and INVALID_IDX is not None:
        pred_idx = INVALID_IDX

    pred_class = class_names[pred_idx]

    # ---------- Segmentation ----------
    seg_url = None
    do_seg = pred_idx not in [NORMAL_IDX, INVALID_IDX]
    if do_seg:
        img_seg = preprocess_image(img_bgr,(seg_w,seg_h))
        seg_input_data = np.expand_dims(img_seg,0).astype(np.float32)
        seg_interpreter.set_tensor(seg_input[0]['index'],seg_input_data)
        seg_interpreter.invoke()
        mask_pred = seg_interpreter.get_tensor(seg_output[0]['index'])[0]
        mask = np.squeeze(mask_pred)
        mask_bin = (mask>0.5).astype(np.uint8)*255

        mask_resized = cv2.resize(mask_bin,(img_bgr.shape[1],img_bgr.shape[0]))
        overlay = img_bgr.copy()
        overlay[mask_resized==255] = [0,0,255] # red
        blended = cv2.addWeighted(img_bgr,0.7,overlay,0.3,0)

        seg_filename = "seg_"+filename
        seg_filepath = os.path.join(app.config["UPLOAD_FOLDER"],seg_filename)
        cv2.imwrite(seg_filepath,blended)
        
        # CHANGE FOR CLOUD: Use HTTPS and request.host
        # Scheme (http vs https) ko dynamic banaya hai
        scheme = request.scheme 
        # Render par aksar proxy ki wajah se http ata hai, force HTTPS for URL
        if "onrender" in request.host: 
            scheme = "https"
            
        seg_url = f"{scheme}://{request.host}/uploads/{seg_filename}"

    print(f"[{time.time()-start_ts:.2f}s] Predicted: {pred_class}, Confidence: {confidence:.2f}%")

    return jsonify({
        "prediction": pred_class,
        "confidence": round(confidence,2),
        "segmentation_url": seg_url
    })

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# CHANGE FOR CLOUD: Use Environment Port
if __name__=="__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)