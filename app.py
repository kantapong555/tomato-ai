from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "http://127.0.0.1:5500"}})
# 🔹 โหลดโมเดล
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_ai", "tomato_disease_model.h5")
model = load_model(MODEL_PATH)

# 🔹 สร้างโฟลเดอร์สำหรับอัปโหลด (ถ้ายังไม่มี)
UPLOAD_FOLDER = "upload"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 🔹 รายชื่อคลาสของโรค (ภาษาอังกฤษ)
class_name = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites Two-spotted_spider_mite",
    "Tomato_Target_Spot",
    "Tomato_Tomato_mosaic_virus",
    "Tomato_Tomato_Yellow_Leaf_Curl_Virus"
]

# 🔹 ชื่อโรคเป็นภาษาไทย
disease_th = {
    "Tomato_Bacterial_spot": "โรคใบจุด",
    "Tomato_Early_blight": "โรคใบไหม้ระยะแรก",
    "Tomato_healthy": "ใบปกติ",
    "Tomato_Late_blight": "โรคใบไหม้ระยะสุดท้าย",
    "Tomato_Leaf_Mold": "โรคราแป้ง",
    "Tomato_Septoria_leaf_spot": "โรคใบจุดเซปโทเรีย",
    "Tomato_Spider_mites Two-spotted_spider_mite": "ไรแดง",
    "Tomato_Target_Spot": "โรคใบจุดวงกลม",
    "Tomato_Tomato_mosaic_virus": "ไวรัสใบด่างมะเขือเทศ",
    "Tomato_Tomato_Yellow_Leaf_Curl_Virus": "ไวรัสใบม้วนเหลือง"
}

# 🔹 ทดสอบการเชื่อมต่อ
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "✅ Tomato Disease Detection API is running!"})

@app.route("/predict", methods=["POST"])
def predict():
    
    if "image" not in request.files:
        return jsonify({"error": "No image file found"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No filename found"}), 400

    # 🔹 บันทึกไฟล์ลงโฟลเดอร์ upload
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # 🔹 แปลงภาพให้เข้ากับโมเดล
    img = Image.open(file_path).convert("RGB").resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # 🔹 ทำนายผล
    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)
    disease_en = class_name[predicted_class]
    disease_name = disease_th.get(disease_en, "Unknown")

    # 🔹 ลบไฟล์หลังทำนายเสร็จ
    os.remove(file_path)

    # 🔹 ส่งผลลัพธ์กลับไป
    return jsonify({
        "prediction": disease_en,
        "disease_th": disease_name,
        "confidence": f"{np.max(prediction) * 100:.2f}%"
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
