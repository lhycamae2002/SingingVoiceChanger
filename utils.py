import boto3
import threading
import json
import uuid
import os
import time
import requests
from dotenv import load_dotenv
from botocore.exceptions import ClientError
import shutil
from pydub import AudioSegment

# Load .env file variables into environment
load_dotenv()

AWS_REGION = os.getenv('AWS_REGION', 'eu-north-1')
AWS_ACCESS_ID = os.getenv('AWS_ACCESS_ID')
SECRET_ACCESS_KEY = os.getenv('SECRET_ACCESS_KEY')
TRAIN_QUEUE_NAME = os.getenv('TRAIN_QUEUE_NAME')
INFERENCE_QUEUE_NAME = os.getenv('INFERENCE_QUEUE_NAME')
MODEL_BUCKET_NAME = os.getenv('MODEL_BUCKET_NAME')
TRAIN_QUEUE_URL = os.getenv('TRAIN_QUEUE_URL')
INFERENCE_QUEUE_URL = os.getenv('INFERENCE_QUEUE_URL')
MIXING_QUEUE_URL = os.getenv('MIXING_QUEUE_URL')

sqs_client = boto3.client('sqs', aws_access_key_id=AWS_ACCESS_ID, aws_secret_access_key=SECRET_ACCESS_KEY, region_name=AWS_REGION)
s3_client = boto3.client('s3', aws_access_key_id=AWS_ACCESS_ID, aws_secret_access_key=SECRET_ACCESS_KEY, region_name=AWS_REGION)

RVC_dir = os.getcwd()+"/RVC"

def get_or_create_queue(queue_name):
    try:
        # Try to get the queue URL using its name (if exists)
        response = sqs_client.get_queue_url(QueueName=queue_name)
        queue_url = response['QueueUrl']
        print(f"Queue '{queue_name}' already exists. URL: {queue_url}")
    except ClientError as error:
        error_code = error.response['Error']['Code']
        if error_code == 'AWS.SimpleQueueService.NonExistentQueue':
            # Queue does not exist, create it
            tags = {
                "Owner": "ryanli"
            }
            response = sqs_client.create_queue(QueueName=queue_name, tags=tags)
            queue_url = response['QueueUrl']
            print(f"Queue '{queue_name}' created successfully. URL: {queue_url}")
        else:
            # Other error
            raise
    return queue_url

def check_or_create_bucket(bucket_name, region_name='eu-north-1'):
    try:
        # Check if bucket exists by calling head_bucket
        s3_client.head_bucket(Bucket=bucket_name)
        print(f"Bucket '{bucket_name}' already exists.")
    except ClientError as e:
        error_code = int(e.response['Error']['Code'])
        if error_code == 404:
            # Bucket does not exist, create it
            if region_name == 'us-east-1':
                s3_client.create_bucket(Bucket=bucket_name)
            else:
                s3_client.create_bucket(
                    Bucket=bucket_name,
                    CreateBucketConfiguration={'LocationConstraint': region_name},
                    # Tagging={
                    #     'TagSet': [
                    #         {'Key': 'Owner', 'Value': 'ryanli'},
                    #     ]
                    # }
                )
            print(f"Bucket '{bucket_name}' created.")
        else:
            # Other errors (like access denied)
            print(f"Error checking bucket: {e}")
            raise

def split_s3_path_with_user_id(s3_path):
    """
    Split an S3 path into bucket name, key prefix (folder), and extract user ID from path.

    Args:
        s3_path (str): S3 path, e.g. 's3://bucket-name/folder1/user_id/folder2/'

    Returns:
        tuple: (bucket_name, s3_folder, user_id)
    """
    if not s3_path.startswith("s3://"):
        raise ValueError("Invalid S3 path. It should start with 's3://'")

    path_without_scheme = s3_path[len("s3://"):]  # Remove 's3://' prefix
    parts = path_without_scheme.split("/", 1)  # Split once: bucket and the rest

    bucket_name = parts[0]
    s3_folder = parts[1] if len(parts) > 1 else ""

    # Extract user_id as the first folder matching pattern "user_*" in the path
    path_parts = s3_folder.split("/")
    user_id = None
    for part in path_parts:
        if part.startswith("user_"):
            user_id = part
            break

    return bucket_name, s3_folder, user_id

def download_s3_file_client(bucket_name, s3_key, local_file_path):
    """
    Download a file from S3 bucket to local path.

    Args:
        bucket_name (str): Name of the S3 bucket.
        s3_key (str): Key (path) of the file in the S3 bucket.
        local_file_path (str): Local file path where the downloaded file will be saved.
    """
    try:
        s3_client.download_file(bucket_name, s3_key, local_file_path)
        print(f"File downloaded from s3://{bucket_name}/{s3_key} to {local_file_path}")
    except Exception as e:
        print(f"Error downloading file: {e}")

def download_s3_folder_client(bucket_name, s3_folder, local_dir=None):
    """
    Download contents of an S3 folder using boto3 client.

    Args:
        bucket_name (str): S3 bucket name.
        s3_folder (str): S3 prefix (folder path).
        local_dir (str): Local directory to save files. Defaults to current directory.
    """

    paginator = s3_client.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=bucket_name, Prefix=s3_folder)

    for page in pages:
        if 'Contents' not in page:
            continue
        for obj in page['Contents']:
            key = obj['Key']
            # Skip folders (keys that end with '/')
            if key.endswith('/'):
                continue

            # Compute local path
            if local_dir:
                target = os.path.join(local_dir, os.path.relpath(key, s3_folder))
            else:
                target = key

            # Create local directory if needed
            os.makedirs(os.path.dirname(target), exist_ok=True)

            # Download the file
            s3_client.download_file(bucket_name, key, target)
            print(f"Downloaded {key} to {target}")

def upload_file_to_s3(local_file_path, bucket_name, s3_key):
    """
    Upload a local file to an S3 bucket at a specified key (path).

    Args:
        local_file_path (str): Path to the local file to upload.
        bucket_name (str): Name of the target S3 bucket.
        s3_key (str): Key (including folder prefix) for the uploaded file in S3.
    """
    try:
        s3_client.upload_file(local_file_path, bucket_name, s3_key)
        print(f"Uploaded {local_file_path} to s3://{bucket_name}/{s3_key}")
    except Exception as e:
        print(f"Error uploading file: {e}")

def upload_folder_to_s3(local_folder, bucket_name, s3_folder_prefix):
    """
    Upload all files from a local folder to an S3 bucket folder.

    Args:
        local_folder (str): Path to the local folder containing files to upload.
        bucket_name (str): Name of the target S3 bucket.
        s3_folder_prefix (str): S3 prefix (folder path) where files will be uploaded.

    Returns:
        list: List of successfully uploaded S3 object keys.
        list: List of errors occurred during uploads.
    """
    uploaded_files = []
    errors = []

    for root, dirs, files in os.walk(local_folder):
        for file_name in files:
            local_path = os.path.join(root, file_name)

            # Compute relative path to maintain folder structure in S3
            relative_path = os.path.relpath(local_path, local_folder)
            s3_key = os.path.join(s3_folder_prefix, relative_path).replace("\\", "/")  # Replace Windows '\' with '/'

            try:
                s3_client.upload_file(local_path, bucket_name, s3_key)
                uploaded_files.append(s3_key)
                print(f"Uploaded {local_path} to s3://{bucket_name}/{s3_key}")
            except ClientError as e:
                errors.append((local_path, str(e)))
                print(f"Failed to upload {local_path}: {e}")

    return uploaded_files, errors        

def remove_weights_with_id(folder_path, id):
    # Iterate over all items in the folder
    for filename in os.listdir(folder_path):
        if filename.startswith(f"{id}"):
            file_path = os.path.join(folder_path, filename)
            try:
                os.remove(file_path)                
            except Exception as e:
                print(f'Failed to delete {file_path}. Reason: {e}')

def send_to_sqs(queue_url: str, message_body: dict):
    def _send():
        sqs_client.send_message(
            QueueUrl=queue_url,
            MessageBody=json.dumps(message_body)
        )

    # Run SQS send in a new thread to not block FastAPI
    t = threading.Thread(target=_send)
    t.start()

def send_callback(callback_url, data):
    try:
        headers = {'Content-Type': 'application/json'}
        response = requests.post(callback_url, json=data, headers=headers)
        print(f"Callback sent. Status code: {response.status_code}")
        print("Response content:", response.text)
    except Exception as e:
        print(f"Failed to send callback: {e}")

def find_added_ivf_index_files(folder_path):
    """
    Find files with names matching the pattern "added_IVF *.index" in folder and subfolders.

    Args:
        folder_path (str): Path to the folder to search in.

    Returns:
        list: List of full file paths that match the pattern.
    """
    
    for filename in os.listdir(folder_path):    
        if filename.startswith("added_IVF"):
            full_path = os.path.join(folder_path, filename)
            return full_path

    return ""

def load_and_convert_to_mono(wav_file):
    audio = AudioSegment.from_wav(wav_file)
    if audio.channels > 1:
        audio = audio.set_channels(1)
    return audio

def mix_to_stereo(wav_file1, wav_file2, output_file):
    # Load wav files and convert to mono if stereo
    audio1 = load_and_convert_to_mono(wav_file1)
    audio2 = load_and_convert_to_mono(wav_file2)

    # Normalize lengths by padding the shorter with silence
    duration = max(len(audio1), len(audio2))
    if len(audio1) < duration:
        audio1 += AudioSegment.silent(duration - len(audio1))
    if len(audio2) < duration:
        audio2 += AudioSegment.silent(duration - len(audio2))

    print("len = %d" % duration)
    audio1 = audio1[:duration]
    audio2 = audio2[:duration]
    # Mix the two mono tracks by overlaying them
    mixed = audio1.overlay(audio2)

    # Ensure the output is mono
    mixed = mixed.set_channels(1)

    mixed.export(output_file, format="wav")
    print(f"Mono mixed audio saved to {output_file}")
