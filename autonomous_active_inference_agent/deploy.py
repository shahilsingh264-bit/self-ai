"""deploy.py

One-click automated deployment script for the
10-Path Unrestricted Active Inference Entity.
Reads credentials from .env, pushes secrets to Modal, deploys the container,
and connects the Telegram webhook automatically.
"""

import os
import subprocess
import sys
import json
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).parent
ENV_FILE = BASE_DIR / ".env"

def load_env_dict():
    env = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env

def main():
    env = load_env_dict()
    print("🚀 [1/3] Uploading secrets to Modal...")

    python_bin = sys.executable
    secret_cmd = [
        python_bin, "-m", "modal", "secret", "create", "active-inference-secrets",
        f"GITHUB_TOKEN={env.get('GITHUB_TOKEN', '')}",
        f"GITHUB_REPO={env.get('GITHUB_REPO', '')}",
        f"GITHUB_BRANCH={env.get('GITHUB_BRANCH', 'main')}",
        f"TELEGRAM_BOT_TOKEN={env.get('TELEGRAM_BOT_TOKEN', '')}",
        f"OPENAI_API_KEY={env.get('OPENAI_API_KEY', '')}",
        f"GEMINI_API_KEY={env.get('GEMINI_API_KEY', '')}",
        f"DECODER_MODEL={env.get('DECODER_MODEL', 'gemini-3.8-flash')}",
        "--force",
    ]
    res = subprocess.run(secret_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"❌ Secret creation failed: {res.stderr}")
        return 1
    print("✅ Secrets configured successfully on Modal.")

    print("\n📦 [2/3] Deploying Unrestricted Entity to Modal Cloud...")
    deploy_cmd = [python_bin, "-m", "modal", "deploy", str(BASE_DIR / "main.py")]
    deploy_proc = subprocess.run(deploy_cmd, capture_output=True, text=True)
    print(deploy_proc.stdout)
    if deploy_proc.returncode != 0:
        print(f"❌ Deployment failed: {deploy_proc.stderr}")
        return 1

    print("\n🔗 [3/3] Configuring Telegram Webhook...")
    # Find webhook URL in output
    webhook_url = None
    for line in deploy_proc.stdout.splitlines():
        if "telegram_webhook" in line and "https://" in line:
            for part in line.split():
                if part.startswith("https://"):
                    webhook_url = part.strip()
                    break

    bot_token = env.get("TELEGRAM_BOT_TOKEN")
    if webhook_url and bot_token:
        set_url = f"https://api.telegram.org/bot{bot_token}/setWebhook?url={webhook_url}"
        try:
            req = urllib.request.urlopen(set_url)
            resp = json.loads(req.read())
            if resp.get("ok"):
                print(f"✅ Webhook successfully connected to Telegram: {webhook_url}")
            else:
                print(f"⚠️ Telegram setWebhook response: {resp}")
        except Exception as e:
            print(f"⚠️ Could not set webhook automatically: {e}")
    else:
        print("Note: You can manually set the webhook URL printed above.")

    print("\n🎉 Deployment Complete! Your entity is alive on Modal and Telegram (@Selft0o7_ai_bot).")
    return 0

if __name__ == "__main__":
    sys.exit(main())
