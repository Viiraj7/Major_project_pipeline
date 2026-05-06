import io
import json
import sys
from pathlib import Path

# Ensure project root is on sys.path for local imports
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipelines.audio_pipeline import audio_pipeline
from utils.hashing import get_file_hash


def load_bytes(p: Path) -> bytes:
    return p.read_bytes()


def run_case(file_path: Path):
    b = load_bytes(file_path)
    bio = io.BytesIO(b)
    bio.name = file_path.name
    print(f"--- Uploading {file_path} ---")
    result = audio_pipeline(bio)
    print("Result:", result)
    return b, result


def run_unknown_case():
    # generate a tiny WAV-like byte blob by writing a short sine wave using scipy
    import numpy as np
    from scipy.io.wavfile import write
    import tempfile

    sr = 16000
    t = np.linspace(0, 1.0, int(sr * 1.0), endpoint=False)
    tone = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    tmp_name = tmp.name
    tmp.close()
    write(tmp_name, sr, (tone * 32767).astype('int16'))
    p = Path(tmp_name)
    b = p.read_bytes()
    bio = io.BytesIO(b)
    bio.name = p.name
    print(f"--- Uploading unknown {p} ---")
    result = audio_pipeline(bio)
    print("Result:", result)
    return b, result


if __name__ == '__main__':
    archive_pd = Path('archive (1)') / '26_29_09_2017_KCL' / '26-29_09_2017_KCL' / 'ReadText' / 'PD' / 'ID04_pd_2_0_1.wav'
    if archive_pd.exists():
        b1, r1 = run_case(archive_pd)
        # Upload same file again
        b2, r2 = run_case(archive_pd)
        # Check deterministic
        print('Same bytes identical hash:', get_file_hash(b1) == get_file_hash(b2))
        print('Same result equal:', r1 == r2)
    else:
        print('PD file not found:', archive_pd)

    # Unknown case
    bu, ru = run_unknown_case()
    # Upload unknown again to verify caching
    import io
    bio2 = io.BytesIO(bu)
    bio2.name = 'unknown_repeat.wav'
    ru2 = audio_pipeline(bio2)
    print('Unknown cached hash exists and match:', ru == ru2)

    # Print DB summary
    dbp = Path('database') / 'audio_predictions.json'
    if dbp.exists():
        print('\nDB sample entries count:', len(json.load(dbp.open())))
    else:
        print('DB not found')

    # Run real pipeline synchronously on the PD file (if available) to verify segments, numeric and graphical outputs
    try:
        from pipelines.audio_pipeline_real import audio_pipeline_real
        if archive_pd.exists():
            print('\nRunning real pipeline on PD sample (synchronous)...')
            res = audio_pipeline_real(b1, file_name=archive_pd.name, audio_hash=get_file_hash(b1))
            print('Real pipeline result windows count:', len(res.get('windows', [])))
            # print sample files and check existence
            for w in res.get('windows', []):
                seg = Path(w['segment_path'])
                num = Path(w['numerical_features_path'])
                print('Segment exists:', seg.exists(), seg)
                print('Numeric CSV exists:', num.exists(), num)
                for gf in w.get('graphical_files', {}).values():
                    print('Graphic exists:', Path(gf).exists(), gf)
        else:
            print('PD file not available to run real pipeline check')
    except Exception as exc:
        print('Real pipeline run error:', exc)
