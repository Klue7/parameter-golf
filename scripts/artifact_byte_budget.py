#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def load_rows(path: Path) -> list[dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "runs" in data:
        return list(data["runs"])
    if isinstance(data, list):
        return data
    return [data]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    rows = load_rows(Path(args.summary))
    latest_by_format: dict[str, dict[str, object]] = {}
    for row in rows:
        fmt = str(row["serializer_format"])
        if fmt not in latest_by_format or int(row.get("repeat_idx", 0)) >= int(latest_by_format[fmt].get("repeat_idx", 0)):
            latest_by_format[fmt] = row

    for fmt in sorted(latest_by_format):
        row = latest_by_format[fmt]
        payload = int(row["payload_bytes"])
        quantized = int(row["quantized_bytes"])
        scales = int(row["scales_bytes"])
        passthrough = int(row["passthrough_bytes"])
        raw_container = int(row["raw_container_bytes"])
        header = int(row["header_bytes"])
        overhead = raw_container - payload
        print(
            f"{fmt}: artifact_bytes={row['artifact_bytes']} payload_bytes={payload} "
            f"quantized_bytes={quantized} scales_bytes={scales} passthrough_bytes={passthrough} "
            f"header_bytes={header} serializer_overhead_bytes={overhead}"
        )


if __name__ == "__main__":
    main()
