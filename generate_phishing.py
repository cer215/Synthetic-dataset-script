import csv
import os
import random

from generation_config import (
    BATCH_SIZE,
    RANDOM_SEED,
    SOURCE_DATASET,
    RECEIVER,
    REAL_PHISHING_EXAMPLES,
    REAL_HAM_EXAMPLES,
    PHISHING_SCENARIOS,
    format_example,
    generate_batch,
    heuristic_filter,
    self_reflection_filter,
)

OUTPUT_FILE = "last_batch_compiled.csv"
TARGET_COUNT = 200
NUM_BATCHES = TARGET_COUNT // BATCH_SIZE  # 10
FIELDNAMES = ["header", "body", "classifier", "url", "sender", "receiver", "source_dataset"]


def build_phishing_prompt(scenario, ex1, ex2, contrast):
    return f"""You are a cybersecurity researcher studying phishing attack patterns for academic purposes.
Your task is to generate {BATCH_SIZE} realistic synthetic phishing emails based on the scenario below.

--- SCENARIO ATTRIBUTES ---
Language        : English only — all emails must be written entirely in English
Strategy        : {scenario['strategy']}
Sender type     : {scenario['sender_type']}
Urgency         : {scenario['urgency']}
Target          : {scenario['target']}
URL style       : {scenario['url_hint']}
Linguistic cues : {scenario['linguistic_cues']}
Sophistication  : {scenario['sophistication']}
Personalization : {scenario['personalization']}
Locale          : {scenario['locale']} (use locale only to inform brand names, place names, and currency — not the language)
Length          : {scenario['length_hint']} — brief = 2–4 sentences; moderate = 5–10 sentences; detailed = 10+ sentences

--- REFERENCE EXAMPLES (do NOT copy — use as style anchors only) ---
Example 1:
{format_example(ex1)}

Example 2:
{format_example(ex2)}

--- CONTRAST EXAMPLE (your output must NOT resemble this class of email) ---
{format_example(contrast)}

--- INSTRUCTIONS ---
Generate exactly {BATCH_SIZE} phishing emails that closely match the scenario attributes above.
Rules:
1. Each email must be entirely distinct — vary sender domain, subject line, body structure, and wording.
2. Do NOT copy or paraphrase the reference examples; they are style anchors only.
3. Every email MUST include a plausible-looking malicious URL in the body text and in the url field.
4. Adapt brand names, currency, place names, and language register to match the locale: {scenario['locale']}.
5. Apply the sophistication level strictly: polished = no errors; average = minor imperfections; low-quality = noticeable issues.
6. Apply the personalization level: generic = Dear Customer; semi-targeted = partial info such as order/case number; named = full recipient name used.

--- OUTPUT FORMAT ---
Return a raw JSON array only. No markdown, no code fences, no explanation before or after.
[
  {{
    "header": "Email subject line",
    "sender": "sender@domain.com",
    "receiver": "user@example.com",
    "url": "https://malicious-domain.com/path",
    "body": "Full email body text..."
  }}
]"""


def count_existing_rows():
    """Return the number of data rows already written to the output file."""
    try:
        with open(OUTPUT_FILE, newline="", encoding="utf-8") as f:
            return sum(1 for _ in csv.DictReader(f))
    except FileNotFoundError:
        return 0


def main():
    random.seed(RANDOM_SEED)

    existing = count_existing_rows()
    total_written = 0

    write_header = not os.path.exists(OUTPUT_FILE) or os.path.getsize(OUTPUT_FILE) == 0

    print(f"Existing rows: {existing} — generating {NUM_BATCHES} new batches and appending")

    with open(OUTPUT_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, quoting=csv.QUOTE_ALL)
        if write_header:
            writer.writeheader()

        for batch_num in range(NUM_BATCHES):
            scenario = PHISHING_SCENARIOS[batch_num % len(PHISHING_SCENARIOS)]

            p_idx = batch_num % len(REAL_PHISHING_EXAMPLES)
            h_idx = batch_num % len(REAL_HAM_EXAMPLES)

            ex1 = REAL_PHISHING_EXAMPLES[p_idx]
            ex2 = REAL_PHISHING_EXAMPLES[(p_idx + 1) % len(REAL_PHISHING_EXAMPLES)]
            contrast = REAL_HAM_EXAMPLES[h_idx]

            print(f"\n[Batch {batch_num + 1}/{NUM_BATCHES}] Scenario: {scenario['strategy']}")

            try:
                emails = generate_batch(build_phishing_prompt(scenario, ex1, ex2, contrast))
            except Exception as exc:
                print(f"  [error] batch failed: {exc} — skipping")
                continue

            print(f"  Received    : {len(emails)}")

            emails = heuristic_filter(emails)
            print(f"  After heuristic filter : {len(emails)}")

            scenario_desc = (
                f"Phishing | {scenario['strategy']} | "
                f"Sophistication: {scenario['sophistication']} | "
                f"Locale: {scenario['locale']}"
            )
            emails = self_reflection_filter(emails, scenario_desc, "phishing")
            print(f"  After self-reflection  : {len(emails)}")

            for email in emails:
                writer.writerow(
                    {
                        "header": email.get("header", ""),
                        "body": email.get("body", ""),
                        "classifier": "1",
                        "url": email.get("url", ""),
                        "sender": email.get("sender", ""),
                        "receiver": RECEIVER,
                        "source_dataset": SOURCE_DATASET,
                    }
                )

            total_written += len(emails)
            print(f"  Running total          : {total_written}")

    print(f"\nDone. {total_written} phishing emails written to {OUTPUT_FILE}.")


if __name__ == "__main__":
    main()
