"""
r2_manager.py
Cloudflare R2 image upload/delete via boto3 (S3-compatible API).
Config loaded from Key/r2_config.json (gitignored).
"""

import os
import json
import uuid
import boto3
from botocore.exceptions import ClientError

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(BASE_DIR, 'Key', 'r2_config.json')

_config = None
_client = None


def _load_config():
    global _config
    if _config is None:
        with open(CONFIG_PATH, 'r') as f:
            _config = json.load(f)
    return _config


def _get_client():
    global _client
    if _client is None:
        cfg = _load_config()
        _client = boto3.client(
            's3',
            endpoint_url=f"https://{cfg['account_id']}.r2.cloudflarestorage.com",
            aws_access_key_id=cfg['access_key_id'],
            aws_secret_access_key=cfg['secret_access_key'],
            region_name='auto',
        )
    return _client


_CT = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png',
       '.gif': 'image/gif', '.webp': 'image/webp'}


def upload_image(file_obj, original_filename: str, prefix: str = 'listings') -> tuple[str, str]:
    """
    Upload a file-like object to R2.
    Returns (r2_key, public_url).
    r2_key is stored in DB for later deletion. Default prefix 'listings'
    keeps the existing Market layout; chat uploads pass prefix='chat'.
    """
    cfg    = _load_config()
    ext    = os.path.splitext(original_filename)[1].lower()
    r2_key = f"{prefix}/{uuid.uuid4().hex}/{uuid.uuid4().hex}{ext}"

    content_type = _CT.get(ext, 'application/octet-stream')

    _get_client().upload_fileobj(
        file_obj,
        cfg['bucket_name'],
        r2_key,
        ExtraArgs={'ContentType': content_type},
    )

    public_url = f"{cfg['public_url'].rstrip('/')}/{r2_key}"
    return r2_key, public_url


def upload_avatar(file_obj, username: str, original_filename: str) -> tuple[str, str]:
    """
    Upload a user avatar to R2.
    Key: avatars/<username>.<ext>  (overwrites previous avatar automatically)
    Returns (r2_key, public_url).
    """
    cfg = _load_config()
    ext = os.path.splitext(original_filename)[1].lower()
    r2_key = f"avatars/{username}{ext}"
    content_type = 'image/jpeg' if ext in ('.jpg', '.jpeg') else 'image/png'
    _get_client().upload_fileobj(
        file_obj,
        cfg['bucket_name'],
        r2_key,
        ExtraArgs={'ContentType': content_type},
    )
    public_url = f"{cfg['public_url'].rstrip('/')}/{r2_key}"
    return r2_key, public_url


def delete_image(r2_key: str) -> bool:
    """Delete an object from R2 by its key. Returns True on success."""
    try:
        cfg = _load_config()
        _get_client().delete_object(Bucket=cfg['bucket_name'], Key=r2_key)
        return True
    except ClientError:
        return False


ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
MAX_IMAGE_SIZE = 5 * 1024 * 1024


def check_image(file):
    """Return (code, message, params) describing why `file` is unusable, or
    None when it is fine. The code is what a bilingual client translates;
    the message is the English text that has always been returned."""
    import os
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return 'IMAGE_TYPE', f"'{file.filename}' is not a JPEG or PNG.", {'name': file.filename}
    file.seek(0, 2)
    size = file.tell()
    file.seek(0)
    if size > MAX_IMAGE_SIZE:
        return 'IMAGE_TOO_LARGE', f"'{file.filename}' exceeds 5 MB limit.", {'name': file.filename, 'max': 5}
    return None


def validate_image(file):
    """Return error string or None if file is valid."""
    problem = check_image(file)
    return problem[1] if problem else None
