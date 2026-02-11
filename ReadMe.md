# Voice Change Service

This project provides a service for singing voice change.

The code is confirmed to run on Python 3.9, torch-gpu 2.7.1, Linux 24.04 environment with Nvidia GPU.

The service is based on [RVC (Retrieval-based Voice Conversion)](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI).

## 1. Installation

- Create a Python 3.9 environment using conda  
Example:  
conda create -n py39 python=3.9
conda activate py39

- Clone the service project from GitHub and copy required models from [Huggingface RVC Models](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/main/)  
Required files include:  
- `hubert_base.pt`  
- `./pretrained`  
- `./pretrained_v2`  
- `./uvr5_weights`

- Install ffmpeg via:  
sudo apt install ffmpeg


- Install torch with GPU support (example):  
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118


- Install other dependencies:  
pip install -r requirements.txt

- Edit AWS resources in `.env` file:  
AWS_REGION=your-region
AWS_ACCESS_ID=your-access-id
SECRET_ACCESS_KEY=your-secret-access-key
TRAIN_QUEUE_NAME=your-train-queue-name
INFERENCE_QUEUE_NAME=your-inference-queue-name
MIXING_QUEUE_NAME=your-mixing-queue-name
TRAIN_QUEUE_URL=your-train-queue-url
INFERENCE_QUEUE_URL=your-inference-queue-url
MIXING_QUEUE_URL=your-mixing-queue-url
MODEL_BUCKET_NAME=your-s3-bucket-name

- Run the service:  
python service.py

- Run the backend client to test the service:  
python app.py

- Access Swagger API docs at:  
http://localhost/docs

Use the API to test training, inference, and mixing.

---

## Test Method

- Prepare target speaker voice data (1~10 minutes)  
- Train the model and receive S3 URLs of trained models via callback queue  
- Prepare singing audio and separate vocal and instrumental parts using AI tools (e.g., UVR5)  
- Perform inference on the trained model with the singing vocal WAV, get S3 URL of converted voice  
- Mix the converted vocal with instrumental audio to produce singing audio with changed voice

---

## Utilities

- `utils.py`: Functions for AWS and file management  
- `s3_download.py`: Download files from S3 URLs  
- `s3_upload.py`: Upload files to S3 URLs  
- `sqs_monitor.py`: Monitor callback SQS queue URLs

---

Thank you for using the Voice Change Service!