"""
Unit tests for Dubbot Web Studio API and Flask endpoints.
"""

import json
import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dubbot.web import create_app


def main():
    print("1. Creating Flask web application test instance...")
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    print("2. Testing GET / (Studio HTML page)...")
    res = client.get("/")
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    assert b"Dubbot" in res.data, "Dubbot brand missing in HTML!"
    assert b"Yerel Video Dublaj" in res.data, "Subtitle missing in HTML!"
    print("   -> GET / OK (status 200)")

    print("3. Testing GET /api/languages...")
    res = client.get("/api/languages")
    assert res.status_code == 200
    languages = json.loads(res.data)
    assert len(languages) >= 17, f"Expected at least 17 languages, got {len(languages)}"
    codes = [l["code"] for l in languages]
    assert "tr" in codes and "ja" in codes and "zh-cn" in codes and "en" in codes
    print(f"   -> GET /api/languages OK ({len(languages)} languages loaded)")

    print("4. Testing GET /api/samples...")
    res = client.get("/api/samples")
    assert res.status_code == 200
    samples = json.loads(res.data)
    print(f"   -> GET /api/samples OK ({len(samples)} samples found in repo)")

    print("5. Testing GET /api/task/non_existent_id...")
    res = client.get("/api/task/invalid_id_12345")
    assert res.status_code == 404
    print("   -> GET /api/task/invalid returned 404 as expected")

    print("6. Testing POST /api/dub with empty payload...")
    res = client.post("/api/dub", data={})
    assert res.status_code == 400
    data = json.loads(res.data)
    assert "error" in data
    print("   -> POST /api/dub validation error OK (status 400)")

    print("\nALL WEB STUDIO TESTS PASSED SUCCESSFULLY! (100% OK)")


if __name__ == "__main__":
    main()
