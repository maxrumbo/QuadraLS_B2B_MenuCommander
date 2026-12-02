"""Seed a running B2B POS API instance with the Indonesian Cafe POS demo dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = PROJECT_ROOT / "data" / "samples" / "pos_cafe.json"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


def resolve_env_value(key: str, default: str, env_path: Optional[Path] = None) -> str:
    """Resolve config value from process env, then .env file, then default."""
    from_os = os.getenv(key)
    if from_os:
        return from_os

    target_env = env_path if env_path is not None else DEFAULT_ENV_PATH
    if target_env.exists():
        for raw_line in target_env.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return default


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed demo POS tenant and train model.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="API base URL")
    parser.add_argument(
        "--admin-secret",
        default=resolve_env_value("ADMIN_SECRET", "change-this-admin-secret"),
        help="X-Admin-Secret header value (auto-loaded from .env if present)",
    )
    parser.add_argument("--tenant-id", default="kopi_nusantara", help="Tenant ID to create")
    args = parser.parse_args()

    sample = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    with httpx.Client(base_url=args.base_url, timeout=30.0) as client:
        resp = client.post(
            "/v1/admin/tenants",
            headers={"X-Admin-Secret": args.admin_secret},
            json={"tenant_id": args.tenant_id, "name": sample["tenant_name"], "plan": "growth"},
        )
        if resp.status_code == 409:
            key_resp = client.post(
                f"/v1/admin/tenants/{args.tenant_id}/keys",
                headers={"X-Admin-Secret": args.admin_secret},
                json={"label": "seed-demo"},
            )
            key_resp.raise_for_status()
            api_key = key_resp.json()["api_key"]
        else:
            resp.raise_for_status()
            api_key = resp.json()["api_key"]

        headers = {"X-API-Key": api_key}
        client.post("/v1/items/upsert", headers=headers, json={"items": sample["items"]}).raise_for_status()
        client.post("/v1/users/upsert", headers=headers, json={"users": sample["users"]}).raise_for_status()
        client.post(
            "/v1/interactions", headers=headers, json={"interactions": sample["interactions"]}
        ).raise_for_status()
        train_resp = client.post("/v1/model/train", headers=headers)
        train_resp.raise_for_status()

        print("=== POS Demo Seeded Successfully ===")
        print(f"Tenant ID  : {args.tenant_id}")
        print(f"X-API-Key  : {api_key}")
        print(f"Train Run  : {train_resp.json()['run_id']}")
        print(f"Sandbox UI : {args.base_url}/sandbox")
        print(f"OpenAPI UI : {args.base_url}/docs")
        print("\nExample curl (walk-in POS cart cross-sell):")
        print(
            f'curl -X POST "{args.base_url}/v1/recommend" '
            f'-H "Content-Type: application/json" '
            f'-H "X-API-Key: {api_key}" '
            f'-d \'{{"cart_item_ids": ["M01"], "meal_slot": "morning", "top_n": 3}}\''
        )


if __name__ == "__main__":
    main()
