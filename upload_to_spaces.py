"""
Run this script once to create the HF Space and upload all app files.
Usage: python upload_to_spaces.py
"""

from huggingface_hub import HfApi, create_repo, login

# ── Config ────────────────────────────────────────────────────────────────────
HF_USERNAME  = "debojitbasak"
SPACE_NAME   = "gemma3-personal-assistant-comparison"
SPACE_ID     = f"{HF_USERNAME}/{SPACE_NAME}"
LOCAL_FOLDER = "./"   # run from inside the app/ folder

# ── Login ─────────────────────────────────────────────────────────────────────
# Paste your HF write token when prompted
login()

# ── Create Space ──────────────────────────────────────────────────────────────
api = HfApi()

print(f"[INFO] Creating Space: {SPACE_ID}")
create_repo(
    repo_id=SPACE_ID,
    repo_type="space",
    space_sdk="gradio",
    exist_ok=True,
)
print(f"[INFO] Space created: https://huggingface.co/spaces/{SPACE_ID}")

# ── Upload files ──────────────────────────────────────────────────────────────
print("[INFO] Uploading app files...")
api.upload_folder(
    folder_path=LOCAL_FOLDER,
    repo_id=SPACE_ID,
    repo_type="space",
    ignore_patterns=["*.py~", "__pycache__", "upload_to_spaces.py"],
    commit_message="Deploy Gemma 3 comparison app",
)

print(f"""
{'='*60}
  Space deployed!
{'='*60}
  URL : https://huggingface.co/spaces/{SPACE_ID}
  
  Note: The Space will take 3-5 min to build on first visit.
  Both models (~540 MB each) download at boot time.
{'='*60}
""")
