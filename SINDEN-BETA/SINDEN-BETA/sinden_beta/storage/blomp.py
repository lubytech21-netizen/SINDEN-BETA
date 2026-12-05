import os
from pathlib import Path

import boto3
from botocore.config import Config


class BlompStorage:
    def __init__(self):
        self.endpoint = os.getenv(
            "BLOMP_ENDPOINT",
            "https://storage.blomp.com"
        )
        self.bucket = os.getenv("BLOMP_BUCKET")

        access_key = os.getenv("BLOMP_ACCESS_KEY")
        secret_key = os.getenv("BLOMP_SECRET_KEY")

        if not all([self.bucket, access_key, secret_key]):
            raise RuntimeError("Blomp credentials or bucket missing")

        self.client = boto3.client(
            "s3",
            endpoint_url=self.endpoint,
            region_name=os.getenv("BLOMP_REGION", "us-east-1"),
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(
                signature_version="s3v4",
                connect_timeout=15,
                read_timeout=60,
                retries={"max_attempts": 3}
            )
        )

    def upload(self, file_path: str, object_key: str):
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(file_path)

        self.client.upload_file(
            str(path),
            self.bucket,
            object_key
        )
        return {"uploaded": True, "key": object_key}

    def download(self, object_key: str, destination: str):
        Path(destination).parent.mkdir(
            parents=True, exist_ok=True
        )
        self.client.download_file(
            self.bucket,
            object_key,
            destination
        )
        return {"downloaded": True, "path": destination}

    def delete(self, object_key: str):
        self.client.delete_object(
            Bucket=self.bucket,
            Key=object_key
        )
        return {"deleted": True, "key": object_key}

    def list_objects(self, prefix: str = ""):
        response = self.client.list_objects_v2(
            Bucket=self.bucket,
            Prefix=prefix
        )
        return [
            {
                "key": item["Key"],
                "size": item["Size"]
            }
            for item in response.get("Contents", [])
        ]
