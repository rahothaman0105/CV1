"""Exercise the real UI through the gateway. Run separately from unit tests."""

from pathlib import Path
import json
import os
from playwright.sync_api import sync_playwright, expect


def check(page):
    page.set_default_timeout(60000)
    page.goto("http://127.0.0.1:8080/")
    run = page.locator("button")
    expect(run).to_be_enabled(timeout=60000)
    print(page.locator("#health").inner_text())

    def upload(path):
        page.locator("#file").set_input_files(path)
        with page.expect_response(lambda r: "/detect" in r.url) as response:
            run.click()
        return response.value

    sample = Path("examples/distant.jpg")
    assert upload(sample).ok
    page.wait_for_function("document.querySelector('img')?.naturalWidth > 0")
    first = json.loads(page.locator("pre").text_content())
    direct = page.request.post(
        "http://127.0.0.1:8080/detect",
        multipart={
            "file": dict(
                name=sample.name, mimeType="image/jpeg", buffer=sample.read_bytes()
            )
        },
    )
    assert direct.json() == first["boxes"]
    with page.expect_download() as download:
        page.locator("#download").click()
    assert download.value.path().read_bytes().startswith(b"\xff\xd8")
    with page.expect_download() as download:
        page.locator("#json").click()
    assert json.loads(download.value.path().read_text()) == first
    page.locator("#conf").press("End")
    high = upload(sample)
    assert "conf=0.99" in high.url
    assert all(b["score"] >= 0.99 for b in high.json()["boxes"])
    page.locator("#conf").press("Home")
    assert upload("examples/clip.mp4").ok
    page.wait_for_function("document.querySelector('video')?.readyState >= 2")
    assert len(json.loads(page.locator("pre").text_content())["frames"]) == 12
    expect(page.locator("#status")).to_contain_text("of 12 frames with detections")
    with page.expect_download() as download:
        page.locator("#download").click()
    assert download.value.path().read_bytes()[4:8] == b"ftyp"
    assert (
        upload(dict(name="invalid.jpg", mimeType="image/jpeg", buffer=b"bad")).status
        == 400
    )
    expect(page.locator("#status")).to_contain_text("Cannot decode")
    print(
        "Passed image, API parity, slider, clip playback, downloads and invalid file checks"
    )


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH"), headless=True
        )
        check(browser.new_page())
        browser.close()
