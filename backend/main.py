from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import speech_recognition as sr
import io
from backend.utils.inference import NLPAnalyzer

app = FastAPI(title="Telugu Dialect-Aware Multi-Task NLP Analyzer")

# Allowing CORS for frontend interaction
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Analyzer model globally
analyzer = NLPAnalyzer()

class TextRequest(BaseModel):
    text: str

class TranslateRequest(BaseModel):
    text: str
    target_dialect: str

@app.get("/")
def read_root():
    return {"message": "Welcome to the Telugu NLP Analyzer API!"}

@app.post("/analyze")
def analyze_text(request: TextRequest):
    if not request.text or request.text.strip() == "":
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    
    try:
        result = analyzer.analyze(request.text)
        if "error" in result:
             raise HTTPException(status_code=400, detail=result["error"])
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/translate")
def translate_text(request: TranslateRequest):
    if not request.text or request.text.strip() == "":
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        translated = analyzer.translate_dialect(request.text, request.target_dialect)
        return {"translated_text": translated}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    if not file.filename.endswith((".wav", ".aiff", ".flac")):
         raise HTTPException(status_code=400, detail="Only .wav, .flac, or .aiff files are currently supported for backend transcription.")
    
    recognizer = sr.Recognizer()
    try:
        content = await file.read()
        audio_file = io.BytesIO(content)
        
        with sr.AudioFile(audio_file) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data, language="te-IN")
            return {"transcription": text}
    except sr.UnknownValueError:
         raise HTTPException(status_code=400, detail="Speech was not clearly understood.")
    except sr.RequestError as e:
        raise HTTPException(status_code=500, detail=f"Google Speech API error: {e}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail="Invalid audio file format. Ensure it's a valid WAV format.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing audio: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
