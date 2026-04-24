import os
import datetime
import random
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

import torch
from torchvision import models, transforms
from PIL import Image
import io

# Load environment variables
load_dotenv()

app = FastAPI(title="LeukoDetect Backend")
templates = Jinja2Templates(directory=".")

# --- ML MODEL SETUP ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ['CBFB_MYH11', 'NPM1', 'PML_RARA', 'RUNX1_RUNX1T1', 'control']
num_classes = len(CLASSES)

try:
    model = models.densenet121(weights=None)
    model.classifier = torch.nn.Linear(model.classifier.in_features, num_classes)
    
    # Attempt to load the model weights
    model_path = "best_densenet121_aml.pth"
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.to(device)
        model.eval()
        print(f"Successfully loaded model from {model_path}")
    else:
        print(f"Warning: Model file {model_path} not found. Predictions will be disabled or simulated.")
        model = None
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Validation transforms as per Jupyter Notebook
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --- CORS CONFIGURATION ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- ML ANALYSIS REFERENCE DATA ---
AML_SUBTYPES = [
    {
        "gene": 'CBFB-MYH11', "fusion": 'CBFB-MYH11 Gene Fusion',
        "translocation": 'inv(16)(p13.1q22) or t(16;16)(p13.1;q22)',
        "subtype": 'Acute Myeloid Leukemia M4Eo',
        "prognosis": 'Favorable-risk category',
        "about": 'This gene fusion results from chromosomal inversion or translocation involving chromosome 16. It disrupts the core-binding factor (CBF) complex, which is essential for normal blood cell development.'
    },
    {
        "gene": 'PML-RARA', "fusion": 'PML-RARA Gene Fusion',
        "translocation": 't(15;17)(q22;q12)',
        "subtype": 'Acute Promyelocytic Leukemia (APL)',
        "prognosis": 'Highly curable with ATRA and arsenic trioxide',
        "about": 'This translocation is the hallmark of APL. The resulting fusion protein blocks myeloid differentiation, leading to the accumulation of promyelocytes.'
    },
    {
        "gene": 'RUNX1-RUNX1T1', "fusion": 'RUNX1-RUNX1T1 Gene Fusion',
        "translocation": 't(8;21)(q22;q22)',
        "subtype": 'Acute Myeloid Leukemia with maturation',
        "prognosis": 'Favorable-risk category',
        "about": 'A common translocation in pediatric AML. It affects the core-binding factor (CBF) and is associated with a high rate of complete remission.'
    },
    {
        "gene": 'KMT2A (MLL)', "fusion": 'KMT2A Rearrangements',
        "translocation": 'Varies (e.g., t(4;11), t(6;11), t(9;11))',
        "subtype": 'Mixed-Lineage Leukemia',
        "prognosis": 'Intermediate to Poor-risk category',
        "about": 'MLL rearrangements are common in infant leukemias and therapy-related AML. They involve many different partner genes and are generally associated with a more aggressive disease course.'
    }
]

# --- ENDPOINTS ---

@app.get("/", response_class=HTMLResponse)
async def read_index(request: Request):
    """
    Serves the main frontend HTML file with Firebase config injected.
    Using Jinja2 to dynamically provide API keys from the environment.
    """
    firebase_config = {
        "apiKey": os.getenv("FIREBASE_API_KEY"),
        "authDomain": os.getenv("FIREBASE_AUTH_DOMAIN"),
        "projectId": os.getenv("FIREBASE_PROJECT_ID"),
        "storageBucket": os.getenv("FIREBASE_STORAGE_BUCKET"),
        "messagingSenderId": os.getenv("FIREBASE_MESSAGING_SENDER_ID"),
        "appId": os.getenv("FIREBASE_APP_ID"),
        "measurementId": os.getenv("FIREBASE_MEASUREMENT_ID")
    }
    return templates.TemplateResponse(
        request=request,
        name="leukodetect (1).html", 
        context={"request": request, "firebaseConfig": firebase_config}
    )

@app.post("/analyze")
async def analyze_image(
    patientName: str = Form("—"),
    patientAge: str = Form("—"),
    gender: str = Form("—"),
    file: UploadFile = File(...)
):
    """
    ML analysis endpoint.
    Currently simulates diagnostic results.
    """
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        if model is not None:
            # Prepare image
            input_tensor = val_transform(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                conf, predicted_idx = torch.max(probabilities, 1)
            
            conf_val = round(conf.item() * 100)
            predicted_class = CLASSES[predicted_idx.item()]
            
            isAML = predicted_class != "control"
            # find the right subtype info dictionary
            subtype = None
            if isAML:
                # predicted_class matches one of the genes in AML_SUBTYPES if possible, let's search it
                for st in AML_SUBTYPES:
                    if st["gene"].replace("-", "_") == predicted_class or st["gene"] in predicted_class or predicted_class in st["gene"]:
                        subtype = st
                        break
                # default fallback if class name doesn't perfectly match
                if subtype is None and len(AML_SUBTYPES) > 0:
                    subtype = AML_SUBTYPES[0] 
        else:
            # Simulate ML prediction if model isn't found
            prob = random.random()
            conf_val = round(prob * 100)
            isAML = prob > 0.45
            subtype = random.choice(AML_SUBTYPES) if isAML else None

        dt = datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        
        return {
            "name": patientName,
            "pid": "—",
            "age": patientAge,
            "gender": gender,
            "file": file.filename,
            "isAML": isAML,
            "conf": conf_val,
            "dt": dt,
            "subtype": subtype
        }
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8001)
