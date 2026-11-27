"""Download/check the fixed official RTMW research model; never upload videos."""
import hashlib
from pathlib import Path
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[1]
URL='https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip'
ZIP_SHA='a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd'
MODEL_SHA='bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054'


def main():
    models=ROOT/'models';models.mkdir(exist_ok=True)
    archive=models/'rtmw-x-384.zip';destination=models/'rtmw-x-384.onnx'
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    if destination.exists() and digest(destination)==MODEL_SHA:
        print('Pinned RTMW model verified');return
    if not archive.exists():
        temp=models/'rtmw-x-384.download'
        with urllib.request.urlopen(URL,timeout=45) as response,temp.open('wb') as out:
            while chunk:=response.read(1024*1024):out.write(chunk)
        if digest(temp)!=ZIP_SHA:raise ValueError('Downloaded archive hash mismatch')
        temp.replace(archive)
    if digest(archive)!=ZIP_SHA:raise ValueError('Archive hash mismatch')
    with zipfile.ZipFile(archive) as z:
        payload=z.read('end2end.onnx')
    if hashlib.sha256(payload).hexdigest()!=MODEL_SHA:raise ValueError('Model hash mismatch')
    destination.write_bytes(payload);print('Pinned RTMW model ready')


if __name__=='__main__':main()
