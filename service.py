import boto3
import threading
import json
import uuid
import os
import time
import requests
from RVC.infer_web import train1key, cli_infer
import shutil
from utils import *

# Define the base directory for the RVC project
RVC_dir = os.getcwd() + "/RVC"

def process_training_job(message_body):
    """
    Process a training job message.
    Downloads training data from S3, runs the training, uploads results back to S3,
    and sends a callback message to notify completion or failure.
    """
    print(f"Training job received: {message_body}")
    request_id = message_body["train_request_id"]
    s3_input_path = message_body["s3_input_path"]
    gender = message_body["gender"]
    callback_url = message_body["callback_destination"]["url"]

    # Prepare dataset directory for training data
    dataset_dir = os.path.join(RVC_dir, f"datasets/{request_id}")
    os.makedirs(dataset_dir, exist_ok=True)

    # Parse S3 path and download training data
    bucket_name, s3_folder, user_id = split_s3_path_with_user_id(s3_input_path)
    download_s3_folder_client(bucket_name, s3_folder, dataset_dir)

    payload = {
        "train_request_id": f"{request_id}",
        "status": "completed",
        "voice_model_path": "",
        "voice_model_index_path": ""
    }

    data_n = len(os.listdir(dataset_dir))
    if data_n == 0:
        # No data found, clean up and notify failure
        shutil.rmtree(dataset_dir)
        print(f"No found train data in {s3_input_path}")
        payload["status"] = "failed"
        send_to_sqs(callback_url, payload)
        return

    print(f"Found {data_n} files in {s3_input_path}")

    # Start training with specified parameters
    train1key(request_id, "48k", True, dataset_dir, 0, 8, "rmvpe", 20, 20, 8, True, "", "", "0", False, True, "v2", 128)

    # Check if trained model files exist
    pth_path = os.path.join(RVC_dir, f"weights/{request_id}.pth")
    idx_path = find_added_ivf_index_files(os.path.join(RVC_dir, f"logs/{request_id}/"))

    if not os.path.exists(pth_path) or idx_path == "":
        # Training failed, clean up and notify failure
        print(f"No find train results:\n{pth_path}\n{idx_path}")
        payload["status"] = "failed"
        shutil.rmtree(dataset_dir)
        shutil.rmtree(os.path.join(RVC_dir, f"logs/{request_id}"))
        send_to_sqs(callback_url, payload)
        return

    # Upload trained model and index to S3
    upload_file_to_s3(pth_path, MODEL_BUCKET_NAME, f"models/{user_id}/model_{gender}.pth")
    upload_file_to_s3(idx_path, MODEL_BUCKET_NAME, f"models/{user_id}/model_{gender}.index")

    # Update payload with S3 paths
    payload["voice_model_path"] = f"s3://{MODEL_BUCKET_NAME}/{user_id}/model_{gender}.pth"
    payload["voice_model_index_path"] = f"s3://{MODEL_BUCKET_NAME}/{user_id}/model_{gender}.index"

    # Clean up local files
    shutil.rmtree(dataset_dir)
    shutil.rmtree(os.path.join(RVC_dir, f"logs/{request_id}"))
    remove_weights_with_id(os.path.join(RVC_dir, f"weights"), request_id)

    # Send callback to SQS with training result
    send_to_sqs(callback_url, payload)
    print("Training job completed.")

def poll_sqs_and_train():
    """
    Poll the training SQS queue continuously.
    When a new training message is received, process it.
    """
    print("Polling SQS queue for training jobs...")
    while True:
        time.sleep(1)
        response = sqs_client.receive_message(
            QueueUrl=TRAIN_QUEUE_URL,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=20  # long polling for efficiency
        )
        messages = response.get('Messages', [])
        if not messages:
            continue
        for msg in messages:
            receipt_handle = msg['ReceiptHandle']
            body = json.loads(msg['Body'])
            try:
                process_training_job(body)
                sqs_client.delete_message(QueueUrl=TRAIN_QUEUE_URL, ReceiptHandle=receipt_handle)
                print("Message deleted from queue.")
            except Exception as e:
                print(f"Error processing message: {e}")
                # Consider dead-letter queue or logging for failed messages

def process_inferencing_job(message_body):
    """
    Handle an inferencing job:
    Download required model files and input audio from S3,
    perform voice conversion inference,
    upload output audio to S3,
    send callback with status and output URL.
    """
    print(f"Inferencing job received: {message_body}")

    request_id = message_body["inference_request_id"]
    voice_model_path = message_body["voice_model_path"]
    voice_model_index_path = message_body["voice_model_index_path"]
    s3_input_audio_path = message_body["s3_input_audio_path"]
    s3_output_location = message_body["s3_output_location"]
    gender = message_body["gender"]
    callback_url = message_body["callback_destination"]["url"]

    payload = {
        "inference_request_id": f"{request_id}",
        "status": "completed",
        "output_url": f"{s3_output_location}"
    }

    pth_path = os.path.join(RVC_dir, f"weights/{request_id}.pth")
    idx_path = os.path.join(RVC_dir, f"weights/{request_id}.index")

    # Download model files
    bucket_name, s3_path, _ = split_s3_path_with_user_id(voice_model_path)
    target_gender = "male"
    if s3_path.endswith("_female.pth"):
        target_gender = "female"
    download_s3_file_client(bucket_name, s3_path, pth_path)

    bucket_name, s3_path, _ = split_s3_path_with_user_id(voice_model_index_path)
    download_s3_file_client(bucket_name, s3_path, idx_path)

    # Download input audio file
    input_audio_path = os.path.join(RVC_dir, f"audios/{request_id}.wav")
    output_audio_path = f"{request_id}.wav"
    bucket_name, s3_path, _ = split_s3_path_with_user_id(s3_input_audio_path)
    download_s3_file_client(bucket_name, s3_path, input_audio_path)

    # Determine pitch shift based on source and target gender
    pitch_shift = 0
    if gender == "male" and target_gender == "female":
        pitch_shift = 12
    if gender == "female" and target_gender == "male":
        pitch_shift = -12

    print(f"target_gender={target_gender}, source_gender={gender}")
    print(f"cli_infer {request_id}.pth {input_audio_path} {output_audio_path} {idx_path} 0 {pitch_shift} rmvpe 160 3 0 0.25 0.75 0.33 0.45 False 8.0 1.2")

    # Run inference
    cli_infer(f"{request_id}.pth {input_audio_path} {output_audio_path} {idx_path} 0 {pitch_shift} rmvpe 160 3 0 0.25 0.75 0.33 0.45 False 8.0 1.2")

    # Upload output audio to S3
    bucket_name, s3_path, _ = split_s3_path_with_user_id(s3_output_location)
    output_audio_path = f"{RVC_dir}/audio-outputs/{request_id}.wav"

    if os.path.exists(output_audio_path):
        upload_file_to_s3(output_audio_path, bucket_name, s3_path)
        os.remove(output_audio_path)
    else:
        payload["status"] = "failed"

    # Clean up local temporary files
    os.remove(input_audio_path)
    os.remove(pth_path)
    os.remove(idx_path)

    # Send callback with inference result
    send_to_sqs(callback_url, payload)
    print("Inferencing job completed.")

def poll_sqs_and_inference():
    """
    Poll the inference SQS queue continuously.
    Upon receiving inference jobs, process them.
    """
    print("Polling SQS queue for inferencing jobs...")
    while True:
        time.sleep(1)
        response = sqs_client.receive_message(
            QueueUrl=INFERENCE_QUEUE_URL,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=20  # long polling
        )
        messages = response.get('Messages', [])
        if not messages:
            continue
        for msg in messages:
            receipt_handle = msg['ReceiptHandle']
            body = json.loads(msg['Body'])
            try:
                process_inferencing_job(body)
                sqs_client.delete_message(QueueUrl=INFERENCE_QUEUE_URL, ReceiptHandle=receipt_handle)
                print("Message deleted from queue.")
            except Exception as e:
                print(f"Error processing message: {e}")
                # Consider dead-letter queue or logging

def process_mixing_job(message_body):
    """
    Process mixing job:
    Download voice and instrumental audio from S3,
    mix them to stereo output,
    upload final mixed file to S3,
    send callback with status and output URL.
    """
    print(f"Mixing job received: {message_body}")

    request_id = message_body["mixing_request_id"]
    s3_input_voice_path = message_body["s3_input_voice_path"]
    s3_input_instrument_path = message_body["s3_input_instrument_path"]
    s3_output_location = message_body["s3_output_location"]
    callback_url = message_body["callback_destination"]["url"]

    payload = {
        "mixing_request_id": f"{request_id}",
        "status": "completed",
        "output_url": f"{s3_output_location}"
    }

    # Download input audio files
    input_voice_path = os.path.join(RVC_dir, f"audios/{request_id}_mixing_voice.wav")
    input_instrument_path = os.path.join(RVC_dir, f"audios/{request_id}_mixing_instrument.wav")
    output_audio_path = os.path.join(RVC_dir, f"audio-outputs/{request_id}_mixing_output.wav")

    bucket_name, s3_path, user_id = split_s3_path_with_user_id(s3_input_voice_path)
    download_s3_file_client(bucket_name, s3_path, input_voice_path)

    bucket_name, s3_path, user_id = split_s3_path_with_user_id(s3_input_instrument_path)
    download_s3_file_client(bucket_name, s3_path, input_instrument_path)

    # Mix voice and instrumental audio to stereo output
    mix_to_stereo(input_voice_path, input_instrument_path, output_audio_path)

    # Upload the mixed audio back to S3
    bucket_name, s3_path, user_id = split_s3_path_with_user_id(s3_output_location)

    if os.path.exists(output_audio_path):
        upload_file_to_s3(output_audio_path, bucket_name, s3_path)
    else:
        payload["status"] = "failed"

    # Clean up temporary local files
    os.remove(input_voice_path)
    os.remove(input_instrument_path)
    os.remove(output_audio_path)

    # Send callback notification with mixing status
    send_to_sqs(callback_url, payload)

def poll_sqs_and_mixing():
    """
    Poll the mixing SQS queue continuously.
    Process mixing jobs as they arrive.
    """
    print("Polling SQS queue for mixing jobs...")
    while True:
        time.sleep(1)
        response = sqs_client.receive_message(
            QueueUrl=MIXING_QUEUE_URL,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=20  # long polling
        )
        messages = response.get('Messages', [])
        if not messages:
            continue
        for msg in messages:
            receipt_handle = msg['ReceiptHandle']
            body = json.loads(msg['Body'])
            try:
                process_mixing_job(body)
                sqs_client.delete_message(QueueUrl=MIXING_QUEUE_URL, ReceiptHandle=receipt_handle)
                print("Message deleted from queue.")
            except Exception as e:
                print(f"Error processing message: {e}")
                # Consider dead-letter queue or logging

if __name__ == "__main__":
    """
    Main entry point: start three daemon threads to poll training,
    inference, and mixing SQS queues respectively.
    Threads run continuously to process incoming jobs asynchronously.
    """
    train_thread = threading.Thread(target=poll_sqs_and_train, daemon=True)
    train_thread.start()

    inference_thread = threading.Thread(target=poll_sqs_and_inference, daemon=True)
    inference_thread.start()

    mixing_thread = threading.Thread(target=poll_sqs_and_mixing, daemon=True)
    mixing_thread.start()

    # Join threads to keep main process alive
    train_thread.join()
    inference_thread.join()
    mixing_thread.join()
