from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, HttpUrl, root_validator
from typing import Literal
import boto3
import threading
import json
import uvicorn
import uuid
import os
import time
from dotenv import load_dotenv

# Load .env file variables into environment
load_dotenv()

AWS_REGION = os.getenv('AWS_REGION', 'eu-north-1')
AWS_ACCESS_ID = os.getenv('AWS_ACCESS_ID')
SECRET_ACCESS_KEY = os.getenv('SECRET_ACCESS_KEY')
TRAIN_QUEUE_URL = os.getenv('TRAIN_QUEUE_URL') 
INFERENCE_QUEUE_URL = os.getenv('INFERENCE_QUEUE_URL')
MIXING_QUEUE_URL = os.getenv('MIXING_QUEUE_URL')

# https://sqs.eu-north-1.amazonaws.com/265584593347/auri_vc_train_callback_queue
# https://sqs.eu-north-1.amazonaws.com/265584593347/auri_vc_inference_callback_queue
# https://sqs.eu-north-1.amazonaws.com/265584593347/auri_vc_mixing_callback_queue


sqs_client = boto3.client('sqs', aws_access_key_id=AWS_ACCESS_ID, aws_secret_access_key=SECRET_ACCESS_KEY, region_name=AWS_REGION)

# --- Validation schemas ---

class CallbackDestination(BaseModel):
    type: Literal["SQS"]
    url: HttpUrl

class TrainingJobRequest(BaseModel):
    train_request_id: str = Field(..., example="train-job-abcdef-123456")
    s3_input_path: str = Field(..., example="s3://aurivoice-dev/training-audio/user_123/project_alpha/")
    gender: str = Field(..., example="male or female")
    callback_destination: CallbackDestination

class InferenceJobRequest(BaseModel):
    inference_request_id: str = Field(..., example="infer-job-ghijkl-789012")
    voice_model_path: str = Field(..., example="s3://auribus/user_123/model.pth")
    voice_model_index_path: str = Field(..., example="s3://auribus/user_123/model.index")
    s3_input_audio_path: str = Field(..., example="s3://auribus-source-songs/acapella_source.wav")
    s3_output_location: str = Field(..., example="s3://auribus-voice-output/generated/user_123/final_song.wav")
    gender: str = Field(..., example="male or female")
    callback_destination: CallbackDestination

class MixingJobRequest(BaseModel):
    mixing_request_id: str = Field(..., example="mixing-job-ghijkl-789012")
    s3_input_voice_path: str = Field(..., example="s3://auribus-source-songs/acapella_source.wav")
    s3_input_instrument_path: str = Field(..., example="s3://auribus-source-songs/piano_source.wav")
    s3_output_location: str = Field(..., example="s3://auribus-voice-output/generated/user_123/mixed_song.wav")
    callback_destination: CallbackDestination

# --- Helper functions ---

def send_to_sqs(queue_url: str, message_body: dict):
    def _send():
        sqs_client.send_message(
            QueueUrl=queue_url,
            MessageBody=json.dumps(message_body)
        )

    # Run SQS send in a new thread to not block FastAPI
    t = threading.Thread(target=_send)
    t.start()

# --- API Endpoints ---

app = FastAPI()

@app.get("/")
async def home():
    return {"message": "Hello World"}

@app.post("/train-voice-model")
async def train_voice_model(job: TrainingJobRequest):
    try:
        send_to_sqs(
            TRAIN_QUEUE_URL,
            {
                "train_request_id": job.train_request_id,
                "s3_input_path": job.s3_input_path,
                "gender": job.gender,
                "callback_destination": job.callback_destination.dict(),
            }
        )
        return {"status": "queued", "train_request_id": job.train_request_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/inference")
async def inference(job: InferenceJobRequest):
    try:
        #
        send_to_sqs(
            INFERENCE_QUEUE_URL,
            {
                "inference_request_id": job.inference_request_id,
                "voice_model_path": job.voice_model_path,
                "voice_model_index_path": job.voice_model_index_path,
                "s3_input_audio_path": job.s3_input_audio_path,
                "s3_output_location": job.s3_output_location,
                "gender": job.gender,
                "callback_destination": job.callback_destination.dict(),
            }
        )
        return {"status": "queued", "inference_request_id": job.inference_request_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/mixing")
async def mixing(job: MixingJobRequest):
    try:
        #
        send_to_sqs(
            MIXING_QUEUE_URL,
            {
                "mixing_request_id": job.mixing_request_id,
                "s3_input_voice_path": job.s3_input_voice_path,
                "s3_input_instrument_path": job.s3_input_instrument_path,
                "s3_output_location": job.s3_output_location,                
                "callback_destination": job.callback_destination.dict(),
            }
        )
        return {"status": "queued", "mixing_request_id": job.mixing_request_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)