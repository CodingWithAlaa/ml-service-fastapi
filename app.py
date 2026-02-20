import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# تحميل الملفات مرة واحدة
model = joblib.load("best_xgb_model.joblib")
scaler = joblib.load("scaler.joblib")
le = joblib.load("label_encoder.joblib")

# ⚠️ حطي هنا أسماء الأعمدة بالترتيب زي X_train.columns
FEATURE_COLUMNS = [
    "WBC","LYMp","MIDp","NEUTp","LYMn","MIDn","NEUTn",
    "RBC","HGB","HCT","MCV","MCH","MCHC",
    "RDWSD","RDWCV","PLT","MPV"
]

class InputData(BaseModel):
    WBC: float
    LYMp: float
    MIDp: float
    NEUTp: float
    LYMn: float
    MIDn: float
    NEUTn: float
    RBC: float
    HGB: float
    HCT: float
    MCV: float
    MCH: float
    MCHC: float
    RDWSD: float
    RDWCV: float
    PLT: float
    MPV: float

@app.post("/predict")
def predict(data: InputData):

    df = pd.DataFrame([data.model_dump()])
    df = df[FEATURE_COLUMNS]

    scaled = scaler.transform(df)
    prediction_number = model.predict(scaled)

    prediction_label = le.inverse_transform(prediction_number)

    return {
        "prediction": prediction_label[0]
    }
