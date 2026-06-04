
import os

from google.cloud import storage
from google.oauth2 import service_account

BUCKET_NAME = "accounting-reports-ahnaf"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = os.path.join(BASE_DIR, "reports")
LOCAL_KEYS_DIR = os.path.join(BASE_DIR, "gcp-keys")


def resolve_credentials_path() -> str:
    credentials_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")

    if credentials_path:
        if os.path.isdir(credentials_path):
            json_files = [
                entry
                for entry in os.listdir(credentials_path)
                if entry.lower().endswith(".json")
            ]

            if len(json_files) == 1:
                return os.path.join(credentials_path, json_files[0])

        if os.path.isfile(credentials_path):
            return credentials_path

    if os.path.isdir(LOCAL_KEYS_DIR):
        json_files = [
            entry
            for entry in os.listdir(LOCAL_KEYS_DIR)
            if entry.lower().endswith(".json")
        ]

        if len(json_files) == 1:
            return os.path.join(LOCAL_KEYS_DIR, json_files[0])

    raise SystemExit(
        "Could not find a service account JSON file. Set GOOGLE_APPLICATION_CREDENTIALS "
        "to the JSON file path, or place exactly one .json file in the repo's gcp-keys folder."
    )


def create_storage_client() -> storage.Client:
    credentials_path = resolve_credentials_path()

    if not os.path.isfile(credentials_path):
        raise SystemExit(f"Could not read service account JSON: {credentials_path}")

    credentials = service_account.Credentials.from_service_account_file(credentials_path)
    return storage.Client(credentials=credentials, project=credentials.project_id)


client = create_storage_client()
bucket = client.bucket(BUCKET_NAME)


for file in os.listdir(folder):
    if file.endswith(".pdf"):
        local_path = os.path.join(folder, file)
        blob = bucket.blob(f"annual_reports/{file}")

        blob.upload_from_filename(local_path)

        print("Uploaded:", file)