import os
import argparse
import threading
import json
import time
from utils import sqs_client

def poll_sqs_and_removing(sqs_url):
    print(f"Monitoring SQS queue: {sqs_url}...")
    while True:
        time.sleep(1)
        response = sqs_client.receive_message(
            QueueUrl=sqs_url,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=20  # long polling
        )
        messages = response.get('Messages', [])
        if not messages:
            # print("No messages in mixing queue, polling again...")
            continue
        for msg in messages:
            receipt_handle = msg['ReceiptHandle']
            body = json.loads(msg['Body'])
            try:
                print("Received message:")
                print(body)
                sqs_client.delete_message(QueueUrl=sqs_url, ReceiptHandle=receipt_handle)
                print("Message deleted from queue.")
            except Exception as e:
                print(f"Error processing message: {e}")
                # optionally handle failure, e.g. dead-letter queue

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitor of SQS queue")
    parser.add_argument("sqs_url", type=str, help="SQS queue url")

    args = parser.parse_args()
    monitor_thread = threading.Thread(target=poll_sqs_and_removing, args=(args.sqs_url,), daemon=True)
    monitor_thread.start()
    
    monitor_thread.join()