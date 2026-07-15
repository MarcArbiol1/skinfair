import os
import json
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- Why this uses raw REST instead of the redivis client -----------------
# The redivis Python client (0.20.x) reads the file index through Apache Arrow,
# which crashes on this machine's pyarrow 25 + Python 3.14 combo. The Redivis
# REST API returns the same data as plain JSON, so we go straight to it.

TOKEN = os.environ.get("REDIVIS_API_TOKEN")
if not TOKEN:
    raise SystemExit(
        'REDIVIS_API_TOKEN is not set. Run:\n'
        '  export REDIVIS_API_TOKEN="your_token_here"\n'
        'then re-run this script.'
    )

DATASET_REF = "aimi.mra_midas_multimodal_image_dataset_for_ai_based_skin_cancer:dpx2:v1_0"
TABLE_REF = f"{DATASET_REF}.data"          # the file-index table
API = "https://redivis.com/api/v1"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}

download_folder = os.path.join(os.path.dirname(__file__), 'data', 'mra_midas')
os.makedirs(download_folder, exist_ok=True)

# --- 1. List every file (file_id + file_name) as JSON ---------------------
print("Fetching file list...")
resp = requests.get(
    f"{API}/tables/{TABLE_REF}/rows",
    headers=HEADERS,
    params={"maxResults": 5000, "selectedVariables": "file_id,file_name"},
    timeout=60,
)
resp.raise_for_status()
rows = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
print(f"Found {len(rows)} files.")


# --- 2. Download one file (follows the signed-URL redirect) ----------------
def download_file(row):
    fid = row["file_id"]
    name = row["file_name"]
    save_path = os.path.join(download_folder, name)

    if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
        return "skipped"

    for attempt in range(3):
        try:
            # requests follows the 302 to Google Cloud Storage and drops the
            # Authorization header across hosts automatically (the GCS URL is
            # pre-signed, so it needs no auth).
            r = requests.get(f"{API}/rawFiles/{fid}", headers=HEADERS, timeout=120)
            if r.status_code == 200 and r.content:
                with open(save_path, "wb") as f:
                    f.write(r.content)
                return "ok"
        except Exception:
            pass
    return "failed"


# --- 3. Run in parallel with a progress readout ---------------------------
ok = skipped = failed = 0
failed_rows = []

with ThreadPoolExecutor(max_workers=20) as executor:
    futures = {executor.submit(download_file, row): row for row in rows}
    for i, future in enumerate(as_completed(futures)):
        result = future.result()
        if result == "ok":
            ok += 1
        elif result == "skipped":
            skipped += 1
        else:
            failed += 1
            failed_rows.append(futures[future])
        if (i + 1) % 200 == 0:
            print(f"Progress: {i + 1}/{len(rows)} — {ok} downloaded, "
                  f"{skipped} already present, {failed} failed")

print(f"\nDone. {ok} downloaded, {skipped} already present, {failed} failed.")
print("Files are in", download_folder)

if failed_rows:
    print("\nFailed files (re-run the script to retry just these):")
    for row in failed_rows[:20]:
        print("  -", row["file_name"])
    if len(failed_rows) > 20:
        print(f"  ...and {len(failed_rows) - 20} more")
