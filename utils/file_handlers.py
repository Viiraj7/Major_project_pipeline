from typing import Any


def read_uploaded_file_bytes(file: Any) -> bytes:
    if file is None:
        raise ValueError("No file provided.")

    if hasattr(file, "getvalue"):
        return bytes(file.getvalue())

    if hasattr(file, "read"):
        if hasattr(file, "seek"):
            file.seek(0)
        data = file.read()
        if hasattr(file, "seek"):
            file.seek(0)
        return bytes(data)

    raise TypeError("Unsupported file object type.")
