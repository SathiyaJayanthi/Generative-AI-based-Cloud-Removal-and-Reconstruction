from pathlib import Path
import subprocess

def process_folder(input_dir, output_dir="artifacts/batch_out"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for p in Path(input_dir).glob("*"):
        out = Path(output_dir) / p.name
        subprocess.run([
            "python", "inference/predict.py",
            "--input", str(p),
            "--output", str(out)
        ], check=True)

if __name__ == "__main__":
    process_folder("data/liss4_cloudy")
