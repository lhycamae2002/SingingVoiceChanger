import os
import argparse
from utils import download_s3_folder_client, download_s3_file_client, split_s3_path_with_user_id

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download file or folder from AWS S3")
    parser.add_argument("local_path", type=str, help="Local file or folder path to download")
    parser.add_argument("s3_url", type=str, help="Target S3 URL (e.g. s3://bucket-name/key-prefix)")
    parser.add_argument("--is_folder", action="store_true", help="Set this flag if uploading a folder")

    args = parser.parse_args()
    bucket_name, s3_path, _ = split_s3_path_with_user_id(args.s3_url)
    if args.is_folder:
        download_s3_folder_client(bucket_name, s3_path, args.local_path)
    else:
        download_s3_file_client(bucket_name, s3_path, args.local_path)