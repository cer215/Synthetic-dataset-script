import csv
import sys

PHISHING_FILE = "phishing_synthetic.csv"
HAM_FILE = "ham_synthetic.csv"
OUTPUT_FILE = "last_batch_compiled.csv"
FIELDNAMES = ["header", "body", "classifier", "url", "sender", "receiver", "source_dataset"]


def read_csv(path):
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        print(f"[warning] {path} not found — skipping")
        return []


def main():
    phishing_rows = read_csv(PHISHING_FILE)
    ham_rows = read_csv(HAM_FILE)

    all_rows = phishing_rows + ham_rows

    if not all_rows:
        print("No rows found in either input file. Nothing to merge.")
        sys.exit(1)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=FIELDNAMES, quoting=csv.QUOTE_ALL, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(all_rows)

    phishing_count = sum(1 for r in all_rows if r.get("classifier") == "1")
    ham_count = sum(1 for r in all_rows if r.get("classifier") == "0")

    print(f"Merged {len(all_rows)} rows into {OUTPUT_FILE}")
    print(f"  Phishing : {phishing_count}")
    print(f"  Ham      : {ham_count}")


if __name__ == "__main__":
    main()
