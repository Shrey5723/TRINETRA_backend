import os
import shutil
import json
import time
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import google.generativeai as genai
from dotenv import load_dotenv
import cv2

# --- CONFIGURATION ---
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError("❌ CRITICAL ERROR: GOOGLE_API_KEY is missing!")

print("--- TruthLens Backend (Cloud-Only Lite) ---")
genai.configure(api_key=API_KEY)

# --- MODEL SETUP ---
model_name = "gemini-2.0-flash"
print(f"Loading Model: {model_name}...")

tools_config = [{"google_search": {}}]

try:
    model = genai.GenerativeModel(model_name, tools=tools_config)
    print(f"SUCCESS: Model '{model_name}' initialized with Grounding.")
except Exception as e:
    print(f"WARNING: Grounding failed: {e}, trying basic mode...")
    try:
        model = genai.GenerativeModel(model_name)
        print(f"SUCCESS: Model '{model_name}' initialized (Basic Mode).")
    except Exception as e2:
        print(f"CRITICAL ERROR: {e2}")
        model = None

# --- APP SETUP ---
app = FastAPI()

# Create generated folder
os.makedirs("generated", exist_ok=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for deployment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/generated", StaticFiles(directory="generated"), name="generated")

@app.get("/")
def home():
    return {"status": "TruthLens Backend Running (Cloud-Only Lite)", "model": model_name}

@app.get("/health")
def health():
    return {"status": "healthy"}

# --- HELPER: HD FRAME EXTRACTION ---
def extract_hd_frames(video_path, output_folder, count=5):
    """Extracts 5 HD frames at 10%, 30%, 50%, 70%, 90% intervals."""
    os.makedirs(output_folder, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error opening video file.")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    intervals = [0.1, 0.3, 0.5, 0.7, 0.9]
    extracted_paths = []

    for i, ratio in enumerate(intervals):
        target_frame = int(total_frames * ratio)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        
        if ret:
            frame_name = f"frame_{i}_{int(target_frame)}.jpg"
            frame_path = os.path.join(output_folder, frame_name)
            cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            extracted_paths.append(frame_path)
    
    cap.release()
    print(f"Extracted {len(extracted_paths)} frames.")
    return extracted_paths

# --- MAIN ANALYZE ENDPOINT ---
@app.post("/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    mode: str = Form("cloud")
):
    temp_filename = f"temp_{int(time.time())}_{file.filename}"
    frame_folder = f"frames_{int(time.time())}"
    
    try:
        print(f"[INFO] Receiving video: {file.filename}")
        
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Only cloud mode available in lite version
        if mode in ["local", "gradcam"]:
            return {
                "confidence_score": 0,
                "deepfake_score": 0,
                "verdict_title": "MODE NOT AVAILABLE",
                "visual_evidence": ["Local/GradCAM modes require GPU. Use 'cloud' mode."],
                "audio_evidence": [],
                "fact_check_analysis": "Please use cloud mode for analysis."
            }

        # CLOUD MODE (Gemini)
        return await analyze_gemini(temp_filename, file.filename, frame_folder)

    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            "confidence_score": 0,
            "deepfake_score": 0,
            "verdict_title": "SYSTEM ERROR",
            "visual_evidence": [str(e)],
            "audio_evidence": [],
            "fact_check_analysis": "System failed to process video."
        }
    
    finally:
        if os.path.exists(temp_filename):
            try: os.remove(temp_filename)
            except: pass
        if os.path.exists(frame_folder):
            try: shutil.rmtree(frame_folder)
            except: pass

# --- GEMINI ANALYSIS ---
async def analyze_gemini(temp_filename, original_filename, frame_folder):
    print(f"[INFO] Uploading Video to Gemini...")
    extracted_frames = extract_hd_frames(temp_filename, frame_folder, count=5)
    
    try:
        video_file = genai.upload_file(path=temp_filename, display_name=original_filename)
        
        # Upload Frames
        uploaded_images = []
        for frame_path in extracted_frames:
            img_file = genai.upload_file(path=frame_path, display_name=os.path.basename(frame_path))
            uploaded_images.append(img_file)

        # Wait for processing
        print("Waiting for video processing...")
        while video_file.state.name == "PROCESSING":
            time.sleep(2)
            video_file = genai.get_file(video_file.name)
            
        if video_file.state.name == "FAILED":
            raise ValueError("Video processing failed on Google server.")
            
        print(f"Video ready: {video_file.uri}")

        prompt = """
🚨 FORENSIC ANALYSIS MODE (Protocol: ZERO-TRUST) 🚨
ROLE: You are 'TruthLens', a Digital Media Forensic Examiner.
OBJECTIVE: Analyze the VIDEO and 5 HD KEYFRAMES to detect AI manipulation.

ANALYSIS CHECKLIST:
1. **Physics Check:** Impact momentum, fluid dynamics, gravity consistency
2. **Biological Signals:** Skin texture (wax vs real), eye reflections, dental morphology
3. **Temporal Consistency:** Object permanence, lip-sync accuracy
4. **Artifact Detection:** Blurring, morphing, unnatural lighting

OUTPUT FORMAT (JSON ONLY):
{
    "confidence_score": integer (0-100),
    "deepfake_score": integer (0-100),
    "verdict_title": "Technical Verdict",
    "visual_evidence": ["Evidence 1", "Evidence 2"],
    "audio_evidence": ["Audio observation"],
    "fact_check_analysis": "Summary of findings"
}
"""

        input_content = [prompt, video_file] + uploaded_images

        response = model.generate_content(
            input_content,
            generation_config={"response_mime_type": "application/json"}
        )
        
        print("Analysis Complete!")
        
        try:
            data = json.loads(response.text)
            if "deepfake_score" not in data:
                data["deepfake_score"] = data.get("confidence_score", 0)
            return data
        except json.JSONDecodeError:
            return {
                "confidence_score": 0,
                "deepfake_score": 0,
                "verdict_title": "FORMAT ERROR",
                "visual_evidence": ["Model returned invalid JSON."],
                "audio_evidence": [],
                "fact_check_analysis": response.text
            }

    finally:
        if os.path.exists(frame_folder):
            try: shutil.rmtree(frame_folder)
            except: pass

# --- ENSEMBLE (Cloud-only version) ---
@app.post("/analyze_ensemble")
async def analyze_ensemble(file: UploadFile = File(...)):
    """Ensemble mode - falls back to cloud-only in lite version"""
    print("--- ENSEMBLE MODE (Cloud-Only Lite) ---")
    temp_filename = f"ensemble_{int(time.time())}_{file.filename}"
    frame_folder = f"frames_ensemble_{int(time.time())}"
    
    try:
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        cloud_res = await analyze_gemini(temp_filename, file.filename, frame_folder)
        score = cloud_res.get("deepfake_score", 50.0)

        return {
            "final_verdict": score,
            "breakdown": {
                "api": score,
                "heatmap": 0,
                "neural": 0
            },
            "video_url": None,
            "verdict_title": cloud_res.get("verdict_title", "ANALYSIS COMPLETE"),
            "visual_evidence": cloud_res.get("visual_evidence", []),
            "audio_evidence": cloud_res.get("audio_evidence", []),
            "fact_check_analysis": cloud_res.get("fact_check_analysis", "")
        }

    finally:
        if os.path.exists(temp_filename):
            try: os.remove(temp_filename)
            except: pass

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 5001))
    print(f"--- SERVER LISTENING ON PORT {port} ---")
    uvicorn.run(app, host="0.0.0.0", port=port)
