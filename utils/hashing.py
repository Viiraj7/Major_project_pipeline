import hashlib


def get_file_hash(file_bytes: bytes) -> str:
    if not isinstance(file_bytes, (bytes, bytearray)):
        raise TypeError("file_bytes must be bytes-like.")
    return hashlib.sha256(file_bytes).hexdigest()
