"""Launch a temporary Wokwi simulation using the local firmware and public topic."""

import argparse
import time
from pathlib import Path

import psycopg
from dotenv import dotenv_values
from playwright.sync_api import sync_playwright

PROJECT = "https://wokwi.com/projects/483238742351632385"
FIRMWARE = Path(__file__).resolve().parents[1] / "iot" / "wokwi"


def launch(page):
    page.goto(PROJECT, wait_until="domcontentloaded", timeout=45000)
    start = page.get_by_role("button", name="Start the simulation").first
    start.wait_for(timeout=30000)
    page.wait_for_function("window.monaco && monaco.editor.getModels().length")
    for filename in ("sketch.ino", "config.h", "controller.h"):
        source = (FIRMWARE / filename).read_text(encoding="utf-8")
        page.get_by_text(filename, exact=True).first.click(timeout=10000)
        # Wokwi switches the Monaco editor model asynchronously when changing tabs.
        page.wait_for_timeout(1000)
        page.evaluate(
            """source => {
                const editor = monaco.editor.getEditors().find(e => e.getDomNode().offsetWidth);
                editor.getModel().setValue(source);
            }""",
            source,
        )
        page.wait_for_timeout(500)
    start.click()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-browser", action="store_true", help="Requires full Chromium.")
    parser.add_argument("--seconds", type=int, help="Stop automatically after this many seconds.")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    settings = dotenv_values(FIRMWARE.parents[1] / ".env")
    with (
        psycopg.connect(
            host="127.0.0.1",
            port=settings.get("POSTGRES_HOST_PORT", "5433"),
            dbname=settings["POSTGRES_DB"],
            user=settings["POSTGRES_USER"],
            password=settings["POSTGRES_PASSWORD"],
            autocommit=True,
        ) as db,
        sync_playwright() as playwright,
        playwright.chromium.launch(headless=not args.show_browser) as browser,
    ):
        page = browser.new_page(viewport={"width": 1450, "height": 950})
        launch(page)
        print("Waiting for Wokwi readings in TimescaleDB. Press Ctrl+C to stop.", flush=True)
        start = time.monotonic()
        cursor = db.execute("SELECT clock_timestamp()").fetchone()[0]
        received = 0
        try:
            while not page.is_closed() and (
                not args.seconds or time.monotonic() - start < args.seconds
            ):
                page.wait_for_timeout(2000)
                rows = db.execute(
                    """
                    SELECT ingested_at, time, seq, level_pct, pump_on
                    FROM measurements
                    WHERE source = 'wokwi' AND device_id = 'tank-01' AND ingested_at > %s
                    ORDER BY ingested_at, time
                    """,
                    (cursor,),
                ).fetchall()
                for cursor, stamp, seq, level, pump in rows:
                    reading = f"{level:.1f}%" if level is not None else "sensor invalid"
                    print(
                        f"{stamp.isoformat()}  seq {seq}  level {reading}  "
                        f"pump {'ON' if pump else 'OFF'}",
                        flush=True,
                    )
                    received += 1
        except KeyboardInterrupt:
            return
        if not received:
            raise SystemExit("No Wokwi readings reached TimescaleDB during this run.")


if __name__ == "__main__":
    main()
