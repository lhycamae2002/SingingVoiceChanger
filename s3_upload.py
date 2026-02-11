import os
import argparse
from utils import upload_folder_to_s3, upload_file_to_s3, split_s3_path_with_user_id

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload file or folder to AWS S3")
    parser.add_argument("local_path", type=str, help="Local file or folder path to upload")
    parser.add_argument("s3_url", type=str, help="Target S3 URL (e.g. s3://bucket-name/key-prefix)")
    parser.add_argument("--is_folder", action="store_true", help="Set this flag if uploading a folder")

    args = parser.parse_args()
    bucket_name, s3_path, _ = split_s3_path_with_user_id(args.s3_url)
    if args.is_folder:
        upload_folder_to_s3(args.local_path, bucket_name, s3_path)
    else:
        upload_file_to_s3(args.local_path, bucket_name, s3_path)
